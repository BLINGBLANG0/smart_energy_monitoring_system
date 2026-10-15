"""M8 - end-to-end decision pipeline (blueprint Step 12).

    detector alerts -> case -> "seen before?" -> (agents | reuse) -> confidence f
                    -> tier -> human review -> audit log

The pipeline connects the M6 memory, the M7 two-agent deliberation, the M8
confidence model and the tiered router, and writes every step to the append-only
audit log. It also produces the calibration report, the risk-coverage curve (with
bootstrap CIs) and the simulated-operator table (blueprint Section 13).

**Where the cases come from** (``case_source``):

* ``alerts`` (default, deployable) -- the detector (fitted on train, thresholded on
  validation at the false-alarm budget) raises alerts; each contiguous alert run in
  one household is one case. False alarms, split and partially-covered events reach
  the agents exactly as they would in deployment. The ground truth (the overlapping
  injected event, or ``no_anomaly``) is attached for scoring only.
* ``events`` (oracle segmentation) -- one case per injected event window. This is
  an upper bound for the decision layer, kept for comparison.

**Correctness** (the target of ``f``) is the blueprint's: the proposed *action* is
acceptable for the true outcome (``configs/policy.yaml: acceptable_actions``) and,
for a real anomaly, the proposed origin matches.

    python -m energymind.pipeline --demo
    python -m energymind.pipeline --case-source events --output-json results/decision/m8_custom.json
"""

from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd

from energymind import evaluate, io, policy, simulate_hil
from energymind.agent_pipeline import _build_record, leakage_violations, run_case
from energymind.agents import RuleBasedAnalyst, RuleBasedValidator
from energymind.alerts import NO_ANOMALY, alert_segments, match_segments
from energymind.confidence import (
    HISTORY_PRIOR,
    ConfidenceModel,
    Signal,
    expected_calibration_error,
    reliability_curve,
    risk_coverage_bootstrap,
    risk_coverage_summary,
    variance_inflation_factors,
)
from energymind.config import Settings, load_settings
from energymind.detect.rules import Rules
from energymind.policy import RoutingCase, action_risk, choose_thresholds, decision_correct
from energymind.retrieval import Case, InMemoryRetriever
from energymind.review import (
    ORIGIN_NAMES,
    allowed_action_names,
    apply_custom_decision,
    apply_human_decision,
    coerce_approval,
    coerce_custom,
    prompt_human,
    review_card,
)
from energymind.splits import assign_temporal
from energymind.store import AuditLog, MemoryStore

logger = logging.getLogger(__name__)

#: Map from the true outcome to its canonical action (reporting only; correctness
#: uses the full ``acceptable_actions`` table).
TRUE_ACTION = {
    "data_quality": "flag_data_suspect",
    "physical_event": "coordinate_with_grid_operator",
    "adversarial": "investigate_tampering",
    NO_ANOMALY: "no_action",
}
CASE_SOURCES = ("alerts", "events")


def _model_conf(record: dict) -> float:
    cls = record.get("classification") or {}
    probs = cls.get("origin_probs") or cls.get("type_probs") or {}
    if probs:
        return float(max(probs.values()))
    det = record.get("detection") or {}
    return float(det.get("p_anomaly", 0.5))


def _proposal_prob(record: dict, origin: str | None) -> float | None:
    """Classifier probability of the *proposed origin* (for the A feature)."""
    probs = (record.get("classification") or {}).get("origin_probs") or {}
    if origin and origin in probs:
        return float(probs[origin])
    return None


def _signal(record: dict, outcome, r_max: int) -> Signal:
    result = outcome.deliberation
    skipped = outcome.path == "seen_before"
    return Signal(
        model_conf=_model_conf(record),
        # On the reuse path deliberation did not run: convergence is 0, and D=1 (below)
        # already accounts for it -- so L_eff is 0 rather than an artificial 1.
        converged=bool(result.converged) if result else False,
        rounds_used=result.rounds_used if result else 0,
        r_max=r_max,
        proposed_origin=outcome.proposal_origin,
        histories=outcome.history,
        checks=record.get("evidence") or [],
        completeness=float(record.get("completeness", 1.0)),
        deliberation_skipped=skipped,
        proposal_prob=_proposal_prob(record, outcome.proposal_origin),
    )


def _correct(outcome, true_origin: str, policy_cfg=None) -> bool:
    """Is the proposed decision right for the true outcome (action + origin)?"""
    if policy_cfg is None:
        return outcome.proposal_origin is not None and outcome.proposal_origin == true_origin
    return decision_correct(
        outcome.proposal_action, outcome.proposal_origin, true_origin, policy_cfg
    )


# --------------------------------------------------------------------------- #
# Case windows: detector alerts (deployable) or injected events (oracle)
# --------------------------------------------------------------------------- #


def _split_edges(settings: Settings) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    t = settings.data.splits.temporal
    off = settings.data.time.assume_utc_offset_h
    edges = {}
    for name in ("train", "val", "test"):
        spec = getattr(t, name)
        edges[name] = (
            pd.Timestamp(spec.start).tz_localize("UTC") - pd.Timedelta(hours=off),
            pd.Timestamp(spec.end).tz_localize("UTC") - pd.Timedelta(hours=off),
        )
    return edges


def _make_detector(name: str, settings: Settings):
    if name == "rules":
        return Rules()
    from energymind.benchmark import DETECTOR_FACTORIES

    if name not in DETECTOR_FACTORIES:
        raise ValueError(f"unknown detector {name!r}; choose from {sorted(DETECTOR_FACTORIES)}")
    return DETECTOR_FACTORIES[name](settings)


def prepare_windows(
    settings: Settings,
    frame: pd.DataFrame,
    events: pd.DataFrame,
    *,
    case_source: str = "alerts",
    detector: str = "rules",
) -> dict:
    """Fit the detector on train, threshold it on val, and build the case windows.

    Returns ``scores`` (per row), ``threshold``, ``windows`` (every case window with
    its ground truth for scoring) and ``train_windows`` (labelled windows the origin
    classifier learns from; in ``alerts`` mode they include the training false alarms
    as ``no_anomaly`` so the classifier can learn to dismiss them).
    """
    if case_source not in CASE_SOURCES:
        raise ValueError(f"case_source must be one of {CASE_SOURCES}")
    split = assign_temporal(frame, settings.data)
    model = _make_detector(detector, settings).fit(frame[split == "train"])
    scores = model.score(frame)
    budget = settings.models.evaluation.false_alarm_budget_per_household_week
    tol = settings.models.evaluation.tolerance_intervals
    val_rows = frame[split == "val"]
    threshold = float(
        evaluate.select_threshold(val_rows, scores.loc[val_rows.index], events, budget, tol)
    )

    if case_source == "events":
        windows = events.copy()
        train_windows = events
    else:
        windows = match_segments(alert_segments(frame, scores, threshold), events, tol)
        # per-household injected windows (unique ids) + the matched training alerts
        per_household = events.assign(
            anomaly_id=events["anomaly_id"].astype(str) + ":" + events["household_id"].astype(str)
        )
        train_windows = pd.concat([per_household, windows], ignore_index=True)
    return {
        "detector": detector,
        "scores": scores,
        "threshold": threshold,
        "windows": windows,
        "train_windows": train_windows,
    }


def fit_classifier(
    settings: Settings, frame: pd.DataFrame, train_windows: pd.DataFrame, scores: dict
):
    """Calibrated type/origin classifier on the training-split windows (or ``None``)."""
    from energymind.classify import EventClassifier, assign_event_split, build_event_dataset

    x, meta = build_event_dataset(frame, train_windows, scores)
    train = (assign_event_split(meta, settings, frame) == "train").to_numpy()
    if train.sum() <= 20:
        logger.warning("only %d training windows; the classifier is skipped", train.sum())
        return None
    return EventClassifier.fit(
        x[train], meta.loc[train, "type"], meta.loc[train, "origin"], "lightgbm"
    )


def _classify_windows(
    frame: pd.DataFrame, windows: pd.DataFrame, scores: dict, classifier
) -> dict[str, dict]:
    if classifier is None or windows.empty:
        return {}
    from energymind.classify import build_event_dataset

    x, meta = build_event_dataset(frame, windows, scores)
    pred = classifier.predict(x)
    out = {}
    for i, anomaly_id in enumerate(meta["anomaly_id"]):
        out[anomaly_id] = {
            "type_probs": {
                classifier.classes_type[j]: float(pred["type_proba"][i][j])
                for j in range(len(classifier.classes_type))
            },
            "origin_probs": {
                classifier.classes_origin[j]: float(pred["origin_proba"][i][j])
                for j in range(len(classifier.classes_origin))
            },
        }
    return out


# --------------------------------------------------------------------------- #
# Case assembly
# --------------------------------------------------------------------------- #


def build_cases(
    settings: Settings,
    store: MemoryStore,
    *,
    n_val: int | None,
    n_test: int | None,
    r_max: int,
    classifier=None,
    detector_scores=None,
    frame=None,
    events=None,
    windows=None,
    detector_name: str = "rules",
    analyst=None,
    validator=None,
) -> tuple[list[dict], int]:
    """Run the pipeline over the val/test case windows (chronologically).

    ``windows`` are the case windows (default: the injected events). Val cases start
    in ``[val_start, test_start)`` and test cases in ``[test_start, test_end)``;
    ``n_val`` / ``n_test`` cap each (``None`` = all). ``analyst`` / ``validator``
    override the two agents (default: rule-based).

    Returns ``(cases, leakage_violations)``; the latter counts retrieved precedents
    that are not strictly earlier than their query (must be 0).
    """
    frame = (
        frame
        if frame is not None
        else pd.read_parquet(io.resolve("data/features/features.parquet"))
    )
    events = (
        events
        if events is not None
        else evaluate.expand_events(pd.read_parquet(io.resolve("data/injected/labels.parquet")))
    )
    windows = events if windows is None else windows
    detector_scores = (
        detector_scores if detector_scores is not None else Rules().fit(frame).score(frame)
    )
    score_map = {detector_name: detector_scores}
    edges = _split_edges(settings)
    lag = pd.Timedelta(hours=settings.store.retrieval.verification_lag_h)

    selected: dict[str, list[str]] = {}
    for split_name, n in (("val", n_val), ("test", n_test)):
        start, end = edges[split_name]
        subset = windows[(windows["t_start"] >= start) & (windows["t_start"] < end)]
        # chronological order: later cases may learn from earlier ones (causal memory)
        ids = subset.sort_values("t_start")["anomaly_id"].drop_duplicates().tolist()
        selected[split_name] = ids if n is None else ids[:n]
    chosen = windows[windows["anomaly_id"].isin(selected["val"] + selected["test"])]
    proba = _classify_windows(frame, chosen, score_map, classifier)

    cases: list[dict] = []
    total_leakage = 0
    for split_name in ("val", "test"):
        for anomaly_id in selected[split_name]:
            # Predictions come from the classifier (never the labels); the label is
            # kept only for scoring, outside the record.
            record = _build_record(
                frame,
                windows,
                anomaly_id,
                detector_scores,
                classification=proba.get(anomaly_id),
                detector_name=detector_name,
            )
            row = windows.loc[windows.anomaly_id == anomaly_id].iloc[0]
            true_origin = str(row["origin"])
            true_type = str(row["type"])
            outcome = run_case(
                record,
                store,
                settings=settings,
                r_max=r_max,
                analyst=analyst or RuleBasedAnalyst(),
                validator=validator or RuleBasedValidator(),
            )
            correct = _correct(outcome, true_origin, settings.policy)
            total_leakage += leakage_violations(outcome.history, record.get("t_start"))

            # Write the decided case back so later cases can reuse it (causal memory).
            # Its outcome is confirmed only `verification_lag_h` after the case ends,
            # so it becomes a reusable verified precedent from then on, never at once.
            if outcome.proposal_origin and record.get("signature"):
                t_end = pd.Timestamp(record["t_end"])
                store.remember_case(
                    Case(
                        anomaly_id=str(anomaly_id),
                        signature=[float(x) for x in record["signature"]],
                        type_pred=record.get("type_pred") or "unknown",
                        origin_pred=outcome.proposal_origin,
                        status="verified" if correct else "rejected",
                        severity=record.get("severity"),
                        decision_action=outcome.proposal_action,
                        t_start=record.get("t_start"),
                        t_end=record.get("t_end"),
                        source="decision",
                        verified_at=(t_end + lag).isoformat(),
                    ),
                    event_type="decision_writeback",
                )

            signal = _signal(record, outcome, r_max)
            cases.append(
                {
                    "anomaly_id": str(anomaly_id),
                    "split": split_name,
                    "true_origin": true_origin,
                    "true_type": true_type,
                    "true_action": TRUE_ACTION.get(true_origin),
                    "false_alarm": true_origin == NO_ANOMALY,
                    "record": record,
                    "outcome": outcome,
                    "signal": signal,
                    "model_conf": _model_conf(record),
                    "correct": correct,
                    # origin accuracy is defined for real anomalies only
                    "correct_origin": None
                    if true_origin == NO_ANOMALY
                    else outcome.proposal_origin == true_origin,
                    "action": outcome.proposal_action,
                    "origin": outcome.proposal_origin,
                    "proposal_source": outcome.proposal_source,
                    "converged": bool(outcome.deliberation.converged)
                    if outcome.deliberation
                    else True,
                }
            )
    return cases, total_leakage


# --------------------------------------------------------------------------- #
# End-to-end run
# --------------------------------------------------------------------------- #


def _audit_log(settings) -> AuditLog:
    """Audit backend honoring ``configs/store.yaml`` (persistent SQLite by default).

    Set ``audit.backend: postgres`` plus ``PG_DSN`` to persist the trail in the
    Docker Postgres instead, or ``sqlite_path: ":memory:"`` for a throwaway log.
    """
    cfg = settings.store.audit
    if cfg.backend == "postgres":
        import os

        io.load_env()
        dsn = os.environ.get(cfg.dsn_env) or cfg.dsn_default
        return AuditLog(backend="postgres", dsn=dsn)
    if cfg.backend == "sqlite" and cfg.sqlite_path == ":memory:":
        return AuditLog(sqlite_path=":memory:")
    return AuditLog(backend="sqlite", sqlite_path=cfg.sqlite_path)


def _last_seq(audit: AuditLog) -> int:
    events = audit.events()
    return int(events[-1]["seq"]) if events else 0


def _rate(values: list[bool]) -> float | None:
    return round(float(np.mean(values)), 4) if values else None


def run(
    settings: Settings | None = None,
    *,
    n_val: int | None = None,
    n_test: int | None = None,
    r_max: int | None = None,
    case_source: str = "alerts",
    detector: str = "rules",
    qdrant: bool = False,
    reset: bool = False,
    reuse_verified: bool = False,
    analyst=None,
    validator=None,
    audit_log: AuditLog | None = None,
    human_decisions: dict[str, object] | None = None,
    human_default: str | None = None,
    human_action_default: dict | None = None,
    interactive: bool = False,
    human_prompt=None,
    simulate_operators: bool = True,
) -> dict:
    """Fit f on validation, route the test cases, and log every decision.

    ``case_source`` picks the case windows (``alerts`` from the ``detector``, or the
    oracle ``events``); ``n_val`` / ``n_test`` cap the number of cases (``None`` =
    all). ``analyst`` / ``validator`` override the two agents (default: rule-based);
    to use the cloud/LLM agents, pass the objects built from ``configs/agents.yaml``
    (see ``energymind.agents.llm_agent``). ``audit_log`` overrides the configured log;
    the report's ``audit_events`` always holds **this run's** events only, while
    ``audit`` verifies the whole persistent chain.

    Tier 2 (uncertain) is answered with ``approve`` / ``reject``; tier 3 (high-risk) is
    answered with the human's own action and origin. For an escalated case the answer is
    resolved in this order:

    1. ``human_decisions[anomaly_id]`` -- explicit programmatic answer (tier 2: a string;
       tier 3: a ``{"action", "origin"}`` mapping or ``(action, origin)`` pair);
    2. if ``interactive`` -- prompt the real terminal (``human_prompt`` overrides the
       reader, e.g. for tests);
    3. ``human_default`` (tier 2) / ``human_action_default`` (tier 3) -- a batch answer;
    4. otherwise the case stays ``pending_human`` (never silently approved/rejected).
    """
    from energymind.store import ingest_events

    settings = settings or load_settings()
    r_max = r_max or settings.agents.r_max

    retriever = None
    if qdrant:
        from energymind.retrieval import LocalQdrantRetriever

        retriever = LocalQdrantRetriever(settings.store.qdrant)
        if retriever.count() > 0 and not (reset or reuse_verified):
            raise RuntimeError(
                "the Qdrant collection is not empty; pass --reset to avoid reusing a "
                "collection that may hold labels from another run, or --reuse-verified "
                "to deliberately retrieve against its verified cases"
            )
        if reset:
            retriever.delete_collection()
        retriever.ensure_collection()
    else:
        retriever = InMemoryRetriever(settings.store.retrieval.tau_sim)
    audit = audit_log or _audit_log(settings)
    run_start_seq = _last_seq(audit)
    store = MemoryStore(retriever, audit)
    if retriever.count() == 0:
        ingest_events(settings, store)  # train-only, time-causal history

    frame = pd.read_parquet(io.resolve("data/features/features.parquet"))
    events = evaluate.expand_events(pd.read_parquet(io.resolve("data/injected/labels.parquet")))
    prepared = prepare_windows(settings, frame, events, case_source=case_source, detector=detector)
    detector_scores = prepared["scores"]
    score_map = {detector: detector_scores}
    # a real classifier over the training windows (used for A and the classifier
    # evidence); lightgbm is optional, but a failure is logged, never silent.
    try:
        classifier = fit_classifier(settings, frame, prepared["train_windows"], score_map)
    except ImportError as exc:
        logger.warning("classifier unavailable (%s); agents run without it", exc)
        classifier = None

    cases, leakage_count = build_cases(
        settings,
        store,
        n_val=n_val,
        n_test=n_test,
        r_max=r_max,
        classifier=classifier,
        detector_scores=detector_scores,
        frame=frame,
        events=events,
        windows=prepared["windows"],
        detector_name=detector,
        analyst=analyst,
        validator=validator,
    )
    val = [c for c in cases if c["split"] == "val"]
    test = [c for c in cases if c["split"] == "test"]

    # Fit A (isotonic) and G's check weights on a *separate* split from beta: val is
    # chronological, so the earlier half calibrates A/G and the later half fits beta.
    half = max(1, len(val) // 2)
    val_a = val[:half]
    val_b = val[half:] or val
    beta_signals = [c["signal"] for c in val_b]
    beta_y = np.array([c["correct"] for c in val_b], dtype=float)
    a_signals = [c["signal"] for c in val_a]
    a_y = np.array([c["correct"] for c in val_a], dtype=float)

    # H shrinks toward the validation base rate p0 (accuracy on the beta split).
    base_rate = float(beta_y.mean()) if len(beta_y) else HISTORY_PRIOR
    for c in cases:
        c["signal"].base_rate = base_rate

    model = ConfidenceModel().fit(beta_signals, beta_y, a_signals=a_signals, a_y=a_y)
    for c in cases:
        c["f"] = float(model.predict([c["signal"]])[0])

    coefficients_ci = model.coefficient_cis(beta_signals, beta_y)
    vif = variance_inflation_factors(beta_signals, model.calibrator, model.check_weights)
    high_vif = {name: value for name, value in vif.items() if value is not None and value > 5}
    if high_vif:
        logger.warning("high variance-inflation factors (> 5): %s", high_vif)

    thresholds = choose_thresholds(
        [
            RoutingCase(
                f=c["f"],
                action=c["action"],
                origin=c["origin"],
                converged=c["converged"],
                correct=c["correct"],
            )
            for c in val
        ],
        settings.policy,
    )
    test_tiers = policy.route_all(
        [
            RoutingCase(
                f=c["f"],
                action=c["action"],
                origin=c["origin"],
                converged=c["converged"],
                correct=c["correct"],
            )
            for c in test
        ],
        settings.policy,
        thresholds,
    )
    written_back = 0
    review_cards: dict[str, str] = {}
    allowed_actions = allowed_action_names(settings.policy)
    for case, tier in zip(test, test_tiers, strict=True):
        case["tier"] = tier
        auto = tier == 1
        case["requires_human"] = not auto
        case["human_correct"] = None

        if auto:
            # The two agents agreed on a low-risk, reversible data-quality decision.
            case["resolution"] = "auto"
            case["final_action"] = case["action"]
            case["final_origin"] = case["origin"]
        else:
            # Tier 2 (uncertain) asks approve/reject; tier 3 (high-risk) asks the human
            # for their own action/origin. The agents' proposal is never auto-approved.
            risk = action_risk(case.get("action"), settings.policy)
            card = review_card(case, tier=tier, confidence=case["f"], risk=risk)
            case["review_card"] = card
            review_cards[case["anomaly_id"]] = card
            # The request is logged *before* the answer is obtained (interactive or not).
            store.audit.append_event(
                actor="human",
                event_type="human_review_requested",
                payload={"tier": tier, "card": card},
                anomaly_id=case["anomaly_id"],
            )

            given = (human_decisions or {}).get(case["anomaly_id"])
            reader = human_prompt or prompt_human
            if tier == 2:
                answer = coerce_approval(given)
                if answer is None and interactive:
                    answer = coerce_approval(reader(card, tier=2, allowed_actions=allowed_actions))
                if answer is None:
                    answer = coerce_approval(human_default)
            else:
                answer = coerce_custom(given)
                if answer is None and interactive:
                    answer = coerce_custom(reader(card, tier=3, allowed_actions=allowed_actions))
                if answer is None:
                    answer = coerce_custom(human_action_default)

            if tier == 3 and answer is not None:
                # Validate the human's own action/origin against the policy's sets.
                if answer.action not in allowed_actions:
                    raise ValueError(
                        f"tier-3 action {answer.action!r} is not in the allowed action set"
                    )
                if answer.origin not in ORIGIN_NAMES:
                    raise ValueError(f"tier-3 origin {answer.origin!r} is not a valid origin")

            if answer is None:
                # Non-interactive / programmatic mode, or no valid tier-3 action: wait.
                case["resolution"] = "pending_human"
                case["final_action"] = None
                case["final_origin"] = None
            elif tier == 2:
                applied = apply_human_decision(case, answer)
                case["resolution"] = applied["resolution"]
                case["final_action"] = applied["final_action"]
                case["final_origin"] = applied["final_origin"]
                store.audit.append_event(
                    actor="human",
                    event_type="human_decision",
                    payload={
                        "human_decision": applied["human_decision"],
                        "resolution": applied["resolution"],
                        "note": applied["note"],
                    },
                    anomaly_id=case["anomaly_id"],
                )
            else:
                applied = apply_custom_decision(case, answer)
                case["resolution"] = applied["resolution"]
                case["final_action"] = applied["final_action"]
                case["final_origin"] = applied["final_origin"]
                # Correctness of the *human's* decision (not the agents' proposal).
                case["human_correct"] = decision_correct(
                    applied["final_action"],
                    applied["final_origin"],
                    case["true_origin"],
                    settings.policy,
                )
                store.audit.append_event(
                    actor="human",
                    event_type="human_custom_decision",
                    payload={
                        "action": applied["final_action"],
                        "origin": applied["final_origin"],
                        "resolution": applied["resolution"],
                        "correct": case["human_correct"],
                        "note": applied["note"],
                    },
                    anomaly_id=case["anomaly_id"],
                )

        # Memory hygiene: only a decision that matches the observed outcome is reusable.
        if case["resolution"] in ("auto", "approved"):
            status = "verified" if case["correct"] else "rejected"
        elif case["resolution"] == "custom":
            # The tier-3 human decision is reusable only if it matches the outcome.
            status = "verified" if case["human_correct"] else "rejected"
        else:
            status = "proposed"
        store.record_decision(
            case["anomaly_id"],
            action=case["final_action"],
            origin=case["final_origin"],
            confidence=case["f"],
            tier=tier,
            status=status,
        )
        written_back += 1

    y_test = np.array([c["correct"] for c in test], dtype=float)
    f_test = np.array([c["f"] for c in test], dtype=float)
    centers, accs = reliability_curve(y_test, f_test)
    bin_counts = np.histogram(f_test, bins=10, range=(0.0, 1.0))[0] if len(f_test) else []

    rc = risk_coverage_summary(test)
    rc["bootstrap_ci"] = risk_coverage_bootstrap(test)

    # The human-in-the-loop step: what was escalated and how it was resolved.
    human_review = {
        "requested": len(review_cards),
        "auto": sum(1 for c in test if c["resolution"] == "auto"),
        "approved": sum(1 for c in test if c["resolution"] == "approved"),
        "rejected": sum(1 for c in test if c["resolution"] == "rejected"),
        "custom": sum(1 for c in test if c["resolution"] == "custom"),
        "more_info_requested": sum(1 for c in test if c["resolution"] == "more_info_requested"),
        "pending_human": sum(1 for c in test if c["resolution"] == "pending_human"),
    }

    # abstentions (no usable origin, other than a deliberate false-alarm dismissal) and
    # the fate of non-converged cases
    abstention_rate = (
        round(
            sum(1 for c in test if c["origin"] in (None, "unknown") and c["action"] != "no_action")
            / len(test),
            4,
        )
        if test
        else None
    )
    nonconverged = [c for c in test if not c["converged"]]
    nonconverged_correct_fraction = (
        round(sum(1 for c in nonconverged if c["correct"]) / len(nonconverged), 4)
        if nonconverged
        else None
    )
    proposal_source_counts = {
        src: int(sum(1 for c in test if c["proposal_source"] == src))
        for src in ("seen_before", "converged", "analyst_fallback")
    }

    # convergence rate, overall and per (true) origin, over val + test
    combined = val + test
    convergence_rate = (
        round(sum(1 for c in combined if c["converged"]) / len(combined), 4) if combined else 0.0
    )
    convergence_rate_by_origin = {}
    for origin in sorted({c["true_origin"] for c in combined}):
        group = [c for c in combined if c["true_origin"] == origin]
        n_conv = sum(1 for c in group if c["converged"])
        convergence_rate_by_origin[origin] = {
            "n": len(group),
            "converged": n_conv,
            "rate": round(n_conv / len(group), 4) if group else None,
        }

    accuracy_by_true_origin = {
        origin: {
            "n": sum(1 for c in test if c["true_origin"] == origin),
            "correct": _rate([c["correct"] for c in test if c["true_origin"] == origin]),
        }
        for origin in sorted({c["true_origin"] for c in test})
    }
    tier_accuracy = {t: _rate([c["correct"] for c in test if c["tier"] == t]) for t in (1, 2, 3)}

    operator_simulation = (
        simulate_hil.report(val, test, settings.policy.error_target)
        if simulate_operators and test
        else None
    )

    run_events = [e for e in audit.events() if int(e["seq"]) > run_start_seq]
    return {
        "case_source": case_source,
        "detector": detector,
        "detector_threshold": round(prepared["threshold"], 4),
        "correctness": "action acceptable for the true outcome and origin matches "
        "(configs/policy.yaml: acceptable_actions)",
        "thresholds": thresholds,
        "coefficients": model.coefficients,
        "coefficients_ci": coefficients_ci,
        "check_weights": model.check_weights,
        "vif": vif,
        "n_val": len(val),
        "n_val_a": len(val_a),
        "n_val_b": len(val_b),
        "base_rate": round(base_rate, 4),
        "n_test": len(test),
        "false_alarm_cases": {
            "val": sum(1 for c in val if c["false_alarm"]),
            "test": sum(1 for c in test if c["false_alarm"]),
        },
        "val_error": round(1 - float(np.mean([c["correct"] for c in val])), 4) if val else None,
        "test_error": round(1 - float(np.mean(y_test)), 4) if test else None,
        "test_origin_error": round(
            1 - float(np.mean([c["correct_origin"] for c in test if not c["false_alarm"]])), 4
        )
        if any(not c["false_alarm"] for c in test)
        else None,
        "ece_test": round(expected_calibration_error(y_test, f_test), 4) if test else None,
        "accuracy_by_true_origin": accuracy_by_true_origin,
        "tier_accuracy": tier_accuracy,
        "abstention_rate": abstention_rate,
        "nonconverged_correct_fraction": nonconverged_correct_fraction,
        "proposal_source_counts": proposal_source_counts,
        "convergence_rate": convergence_rate,
        "convergence_rate_by_origin": convergence_rate_by_origin,
        "review_cards": review_cards,
        "human_review": human_review,
        "reliability": {
            "centers": centers.tolist(),
            "accuracy": accs.tolist(),
            "bin_counts": [int(v) for v in bin_counts],
        },
        "tier_counts": {t: int(sum(1 for c in test if c["tier"] == t)) for t in (1, 2, 3)},
        "risk_coverage": rc,
        "operator_simulation": operator_simulation,
        "audit": audit.verify_chain(),
        "written_back": written_back,
        "leakage_violations": int(leakage_count),
        "audit_events": [
            {
                "seq": e["seq"],
                "anomaly_id": e["anomaly_id"],
                "actor": e["actor"],
                "event_type": e["event_type"],
                "payload": e["payload"],
            }
            for e in run_events
        ],
        "cases": [
            {
                "anomaly_id": c["anomaly_id"],
                "split": c["split"],
                "f": round(c["f"], 4),
                "model_conf": round(c["model_conf"], 4),
                "tier": c.get("tier"),
                "action": c["action"],
                "origin": c["origin"],
                "true_origin": c["true_origin"],
                "true_type": c["true_type"],
                "false_alarm": c["false_alarm"],
                "proposal_source": c["proposal_source"],
                "converged": c["converged"],
                "correct": c["correct"],
                "correct_origin": c["correct_origin"],
                "final_action": c.get("final_action"),
                "final_origin": c.get("final_origin"),
                "resolution": c.get("resolution"),
                "human_correct": c.get("human_correct"),
            }
            for c in cases
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M8 end-to-end decision pipeline.")
    parser.add_argument("--configs-dir", default=None)
    parser.add_argument(
        "--n-val", type=int, default=None, help="cap on validation cases (default: all)"
    )
    parser.add_argument("--n-test", type=int, default=None, help="cap on test cases (default: all)")
    parser.add_argument(
        "--case-source",
        choices=CASE_SOURCES,
        default="alerts",
        help="alerts = detector alert segments (deployable); events = oracle event windows",
    )
    parser.add_argument("--detector", default="rules", help="detector that raises the alerts")
    parser.add_argument("--qdrant", action="store_true")
    parser.add_argument("--reset", action="store_true", help="recreate the Qdrant collection")
    parser.add_argument(
        "--reuse-verified",
        action="store_true",
        help="retrieve against an existing collection's verified cases "
        "(no ingest, no reset; e.g. the shared cloud collection)",
    )
    parser.add_argument("--demo", action="store_true", help="run the default demo (all cases)")
    parser.add_argument(
        "--no-operator-sim", action="store_true", help="skip the simulated-operator table"
    )
    human_mode = parser.add_mutually_exclusive_group()
    human_mode.add_argument(
        "--interactive-human-review",
        action="store_true",
        help="prompt the real terminal for each escalated (tier 2/3) case",
    )
    human_mode.add_argument(
        "--human-answer",
        choices=["none", "approve", "reject", "request_more_info"],
        default="none",
        help="apply one tier-2 answer (approve/reject) to every tier-2 card",
    )
    parser.add_argument(
        "--human-action",
        default=None,
        help="tier-3 batch answer: the human's own action (from the policy action set)",
    )
    parser.add_argument(
        "--human-origin",
        default=None,
        help="tier-3 batch answer: the human's own origin",
    )
    parser.add_argument("--output-json", default="results/decision/m8_decision.json")
    args = parser.parse_args(argv)

    io.load_env()
    settings = load_settings(args.configs_dir) if args.configs_dir else load_settings()
    if bool(args.human_action) != bool(args.human_origin):
        parser.error("--human-action and --human-origin must be given together")
    human_default = None if args.human_answer == "none" else args.human_answer
    human_action_default = (
        {"action": args.human_action, "origin": args.human_origin} if args.human_action else None
    )
    report = run(
        settings,
        n_val=args.n_val,
        n_test=args.n_test,
        case_source=args.case_source,
        detector=args.detector,
        qdrant=args.qdrant,
        reset=args.reset,
        reuse_verified=args.reuse_verified,
        human_default=human_default,
        human_action_default=human_action_default,
        interactive=args.interactive_human_review,
        simulate_operators=not args.no_operator_sim,
    )

    rc = report["risk_coverage"]
    print("M8 decision pipeline")
    print(
        f"  cases            : {report['case_source']} from {report['detector']} "
        f"(thr={report['detector_threshold']})  val={report['n_val']} test={report['n_test']} "
        f"false alarms={report['false_alarm_cases']}"
    )
    print(f"  thresholds       : {report['thresholds']}")
    print(
        f"  test error       : {report['test_error']} (origin only "
        f"{report['test_origin_error']})  ECE={report['ece_test']}"
    )
    print(f"  tier counts      : {report['tier_counts']}  accuracy {report['tier_accuracy']}")
    print(f"  coefficients     : {report['coefficients']}")
    print(f"  coefficients CI  : {report['coefficients_ci']}")
    print(f"  check weights (G): {report['check_weights']}")
    print(f"  VIF              : {report['vif']} (warn if > 5)")
    print(f"  leakage violations: {report['leakage_violations']} (must be 0)")
    print(f"  abstention rate  : {report['abstention_rate']}")
    print(f"  convergence rate : {report['convergence_rate']} (must be > 0)")
    print(
        f"  risk-coverage    : f AUC={rc['auc_risk_f']} vs model_conf "
        f"AUC={rc['auc_risk_model_conf']}  95% CI {rc['bootstrap_ci']}"
    )
    print(f"  audit chain      : {report['audit']['valid']} ({report['audit']['events']} events)")
    print(f"  human review     : {report['human_review']}")
    sim = report["operator_simulation"]
    if sim:
        print(f"  operator sim     : tau_model={sim['tau_model']}")
        for strategy, row in sim["table"].items():
            cal = row["calibrated"]
            print(
                f"    {strategy:<16} error={cal['final_error']:.3f} load={cal['operator_load']:.2f}"
            )
    if report["review_cards"]:
        first = next(iter(report["review_cards"].values()))
        print("\n  example review card sent to the human:")
        for line in first.splitlines():
            print(f"    {line}")
    out = io.resolve(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
