"""Rule-based vs LLM ablation for the M7 two-agent deliberation.

Runs the same **real** anomaly records through both agent back-ends and writes one
row per (case, mode) so the paper can compare:

    rule : RuleBasedAnalyst + RuleBasedValidator (deterministic, offline)
    llm  : the configured LLM agents (Ollama), falling back per call if unreachable

Each record carries the same evidence the M8 pipeline gives the agents: the
``rules`` detector score and the calibrated LightGBM type/origin probabilities
(trained on the training split only). Each row is scored against the injected label
with the policy's correctness rule (action acceptable for the true origin, origin
right). Rows are written to ``results/agents/m7_ablation.json`` with a per-mode summary
(and printed as a table). Every deliberation message is also written to a fresh
hash-chained audit log, and the event count per case is recorded.

    python scripts/m7_ablation.py --modes rule                 # offline rows
    python scripts/m7_ablation.py --modes rule llm --endpoint https://<ollama>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energymind import evaluate, io, pipeline  # noqa: E402
from energymind.agent_pipeline import _build_record, run_case  # noqa: E402
from energymind.agents import (  # noqa: E402
    RuleBasedAnalyst,
    RuleBasedValidator,
    create_analyst_agent,
    create_validator_agent,
)
from energymind.agents.llm_agent import OllamaBackend, OpenAICompatibleBackend  # noqa: E402
from energymind.config import load_settings  # noqa: E402
from energymind.policy import decision_correct  # noqa: E402
from energymind.retrieval import InMemoryRetriever  # noqa: E402
from energymind.store import AuditLog, MemoryStore  # noqa: E402


def _agents(mode: str, args, settings):
    if mode == "rule":
        return RuleBasedAnalyst(), RuleBasedValidator()
    if mode != "llm":
        raise ValueError(f"unknown mode: {mode}")
    if args.backend == "ollama":
        backend = OllamaBackend(host=args.endpoint)
    else:
        import os

        backend = OpenAICompatibleBackend(
            base_url=args.endpoint or settings.agents.openai_compatible.base_url,
            api_key=os.environ.get(settings.agents.openai_compatible.api_key_env, ""),
        )
    analyst = create_analyst_agent(settings=settings, backend=backend, model=args.analyst_model)
    validator = create_validator_agent(
        settings=settings, backend=backend, model=args.validator_model
    )
    if args.timeout is not None:
        analyst.timeout_s = float(args.timeout)
        validator.timeout_s = float(args.timeout)
    return analyst, validator


def main() -> int:
    parser = argparse.ArgumentParser(description="M7 rule-based vs LLM ablation.")
    parser.add_argument("--modes", nargs="+", default=["rule"], choices=["rule", "llm"])
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--r-max", type=int, default=3)
    parser.add_argument("--backend", choices=["ollama", "openai_compatible"], default="ollama")
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--timeout", type=float, default=None, help="per-call timeout override (s)")
    parser.add_argument("--analyst-model", default="qwen2.5:3b")
    parser.add_argument("--validator-model", default="granite4.2:8b")
    parser.add_argument("--feature-file", default="data/features/features.parquet")
    parser.add_argument("--label-file", default="data/injected/labels.parquet")
    parser.add_argument("--output-json", default="results/agents/m7_ablation.json")
    args = parser.parse_args()

    io.load_env()
    settings = load_settings()
    frame = pd.read_parquet(io.resolve(args.feature_file))
    labels = pd.read_parquet(io.resolve(args.label_file))
    events = evaluate.expand_events(labels)

    t = settings.data.splits.temporal
    off = settings.data.time.assume_utc_offset_h
    test_start = pd.Timestamp(t.test.start).tz_localize("UTC") - pd.Timedelta(hours=off)
    test_ids = events.loc[events["t_start"] >= test_start, "anomaly_id"].unique()[: args.cases]

    # same evidence as the M8 pipeline: detector fitted on train, classifier on train
    prepared = pipeline.prepare_windows(settings, frame, events, case_source="events")
    detector_scores = prepared["scores"]
    score_map = {"rules": detector_scores}
    classifier = pipeline.fit_classifier(settings, frame, prepared["train_windows"], score_map)
    chosen = events[events["anomaly_id"].isin(test_ids)]
    proba = pipeline._classify_windows(frame, chosen, score_map, classifier)
    records = {
        cid: _build_record(frame, events, cid, detector_scores, classification=proba.get(cid))
        for cid in test_ids
    }
    truth = events.drop_duplicates("anomaly_id").set_index("anomaly_id")

    rows: list[dict] = []
    print(
        f"\n{'case':<14} | {'mode':<5} | {'conv':<5} | {'rnd':<3} | {'fallback':<8} | "
        f"{'analyst':<24} | {'validator':<24} | {'audit':<5} | latency"
    )
    print("-" * 130)
    for mode in args.modes:
        analyst, validator = _agents(mode, args, settings)
        for cid in test_ids:
            # Empty memory: isolate the agents from the "seen before" path.
            store = MemoryStore(InMemoryRetriever(), AuditLog(sqlite_path=":memory:"))
            t0 = time.perf_counter()
            outcome = run_case(
                records[cid],
                store,
                settings=settings,
                r_max=args.r_max,
                analyst=analyst,
                validator=validator,
            )
            latency = round(time.perf_counter() - t0, 2)
            d = outcome.decision
            result = outcome.deliberation
            fallback = bool(result and (result.analyst_fallback or result.validator_fallback))
            true_origin = str(truth.loc[cid, "origin"])
            row = {
                "case_id": str(cid),
                "true_type": str(truth.loc[cid, "type"]),
                "true_origin": true_origin,
                "predicted_origin": records[cid]["origin_pred"],
                "mode": mode,
                "path": outcome.path,
                "converged": d["converged"],
                "rounds_used": result.rounds_used if result else None,
                "agreed_action": d["action"],
                "agreed_origin": d["origin"],
                "analyst_action": d["analyst"].get("action"),
                "analyst_origin": d["analyst"].get("origin"),
                "validator_action": d["validator"].get("action"),
                "validator_origin": d["validator"].get("origin"),
                "fallback_used": fallback,
                "audit_events": len(store.audit.events()),
                "audit_valid": store.audit.verify_chain()["valid"],
                "latency_s": latency,
                "correct": decision_correct(
                    outcome.proposal_action, outcome.proposal_origin, true_origin, settings.policy
                ),
            }
            rows.append(row)
            print(
                f"{str(cid)[:12]:<14} | {mode:<5} | {str(d['converged']):<5} | "
                f"{str(row['rounds_used']):<3} | {str(fallback):<8} | "
                f"{str(row['analyst_action']):<24} | {str(row['validator_action']):<24} | "
                f"{row['audit_events']:<5} | {latency}s"
            )

    by_mode = {}
    for mode in args.modes:
        group = [r for r in rows if r["mode"] == mode]
        by_mode[mode] = {
            "n": len(group),
            "accuracy": round(sum(r["correct"] for r in group) / len(group), 4),
            "convergence_rate": round(sum(bool(r["converged"]) for r in group) / len(group), 4),
            "mean_rounds": round(sum(r["rounds_used"] or 0 for r in group) / len(group), 3),
            "fallback_rate": round(sum(r["fallback_used"] for r in group) / len(group), 4),
            "mean_latency_s": round(sum(r["latency_s"] for r in group) / len(group), 3),
        }
        print(f"{mode}: {by_mode[mode]}")
    summary = {
        "timestamp": datetime.now(UTC).isoformat(),
        "modes": args.modes,
        "cases": len(test_ids),
        "r_max": args.r_max,
        "summary_by_mode": by_mode,
        "rows": rows,
        "note": "M7 rule-based vs LLM ablation (LLM rows fall back if the endpoint is unreachable)",
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {out}  ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
