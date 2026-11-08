# EnergyMind Tunisia — A Trust Layer for Smart-Meter Data

> **TSYP14 Technical Challenge · Phase 1 submission**
> Physics-consistent anomaly injection, two-agent deliberation and learned confidence for human–AI escalation, designed to extend to federated continual learning in Phase 2.

Automated grid decisions consume smart-meter data that can be faulty, biased or falsified. Detecting an anomaly is not enough: the system must also say **how sure it is, why, and who should decide**. EnergyMind is a trust layer that sits between raw meter data and any automated action on it.


---

## What this project does

| Challenge goal | What EnergyMind provides |
| --- | --- |
| **G1** Detect faults, degraded sensors, bias, falsified readings; separate genuine grid events from data-quality problems | Seeded, physics-consistent anomaly injector with origin labels, and a benchmark of statistical, classical and deep detectors |
| **G2** Confidence score, plain-language explanation, auditable log | Learned, calibrated confidence `f`; SHAP + LIME explanations; Qdrant vector memory plus an append-only, hash-chained audit log (SQLite or PostgreSQL) |
| **G3** Thresholds for automatic action vs human approval; operator interface | Three-tier routing by confidence and action risk, a never-automate list, review cards answered in the terminal or programmatically, and simulated operators for over- and under-trust |
| **G4** Shared learning with privacy | Designed for Phase 2 (federated continual learning); not implemented in Phase 1 |

## Architecture

```mermaid
flowchart TD
    RAW[(Raw CSV<br/>Austin 2020, 13 HH, 30 min)] --> PREP[Data treatment:<br/>cleaning, drop derived cols,<br/>quality mask, EDA]
    PREP --> DOM[Domestic features + NILM stage]
    DOM --> GT[(Dataset 1: ground truth<br/>clean baseline)]
    GT --> INJ[Injection<br/>seeded, multi-channel consistent]
    INJ --> AD[(Anomaly dataset<br/>+ type, origin, severity labels)]
    AD --> FEAT[Past-only feature pipeline]
    FEAT --> BENCH[Benchmark:<br/>detectors + classifier]
    BENCH --> BEST[Best detector + classifier]
    BEST --> ALERT[Detector alerts<br/>threshold on val at 1 FA / household-week]
    ALERT --> XAI[SHAP + LIME + physics, DER<br/>and replay evidence checks]
    XAI --> SEEN{Seen before?<br/>vector search over verified cases}
    SEEN -->|verified match| CONF
    SEEN -->|no| REC[(Dataset 2: classified anomaly<br/>+ explanation)]
    REC --> A1[Agent 1: Analyst]
    GT --> A2[Agent 2: Validator]
    REC --> A2
    A1 <-->|feedback rounds, max R| A2
    A1 --> CONF[Confidence score f]
    A2 --> CONF
    CONF --> HIL{Human in the loop<br/>tiered by confidence + risk}
    HIL --> LOG[(Qdrant memory +<br/>hash-chained audit log)]
    LOG -->|verified cases only,<br/>after outcome confirmation| SEEN
    LOG -.Phase 2.-> FCL[Federated continual learning]
```

## Dataset

The input is `Austin_TX_US_2020.csv`: **13 smart-metered households, 30-minute data, 1 Jan – 30 Dec 2020**, 227,752 rows × 104 columns.

**The data is synthetic.** It uses Tunisian-grid-compatible electrical parameters (230 V, 50 Hz) on an Austin calendar and climate. We state this explicitly in the paper and docs.

The data audit (`docs/data_report.md`) found issues that shape the whole pipeline:

- **Exact electrical identities.** S = √(P² + Q²), PF = P/S, S = V·I/1000 and E = P·0.5 h hold almost exactly. A physics check therefore catches any single-channel edit, so injection must propagate consistently across channels.
- **Leaky pre-computed features.** 64 of the 104 columns are derived (rolling, lag, z-score, flags) and include the current value. We **drop all of them** and recompute past-only features after injection.
- **Trivial provided labels.** The 698 provided `spike`/`dropout` labels are single-interval events that break the identities. They are used only as a sanity test set, not as the benchmark.
- **Weak weather–load coupling, inconsistent metadata, incomplete energy balance.** Weather, household size/type and sub-meter totals are not used as strong evidence.

The full list of findings (F1–F10) with plots is in `docs/data_report.md`.

> The raw CSV (193 MB) is not committed. See [License and data](#license-and-data) for how to obtain it. A zstd Parquet of the measured and metadata columns (~10 MB) is used for the pipeline.

## Anomaly simulation

Anomalies are injected with a seeded, config-driven injector (`configs/injection.yaml`). Every type has two variants:

- **Naive:** edits one channel (models corruption in transmission or storage). A physics check catches it.
- **Consistent:** edits the root quantity and recomputes dependent channels (models an upstream sensor fault).

| Origin | Types |
| --- | --- |
| `data_quality` | additive bias, gain error (CT), voltage sensor drift, stuck-at, dropout / comms gap, dead sensor, noise burst, unit error, sub-meter bias |
| `adversarial` | under-reporting (theft), replay, mimicry |
| `physical_event` | coherent demand peak, neighborhood outage, voltage sag |

A genuine grid event and a fault can look identical on a single meter. They differ in being **simultaneous across households** and **physically consistent**, which is the evidence the Validator agent uses.

**Protocol:** inject only where `quality_mask = 1`; one anomaly per (household, interval); separate seeds for train/val/test; prevalence levels of 1%, 5% and 10% of household-hours; replay and mimicry withheld from train/val to test the "unknown, escalate" behaviour. Details and formulas: `docs/anomaly_generation.md`.

## Benchmark

Two tasks are scored separately: **detection** (is this window anomalous?) and **classification** (which type and which origin?).

| Family | Models |
| --- | --- |
| Baselines | Robust z vs hour-of-week median, physics + coherence rules |
| Forecasting | Seasonal-naive per household (SARIMA configured, disabled: too slow at 30 min) |
| Classical ML | Isolation Forest, ECOD (PyOD); Random Forest / LightGBM for classification |
| Distance-based | Matrix-profile discords (STUMPY) with a 7-day replay check |
| Deep | LSTM autoencoder (USAD / TranAD planned, not implemented) |
| Supervised | LightGBM on the injected labels (reported as the labelled upper bound) |
| Ensemble | Mean of per-household robust z of the unsupervised members (statistics fitted on train) |

**Evaluation rules:** an event is one injected interval; a detection counts if any alert falls inside it (±1 interval). **No point-adjusted F1.** We report event precision/recall/F1 at a fixed false-alarm budget, PR-AUC, VUS-PR, false alarms per household-week, detection latency, per type × severity × variant recall, macro-F1 for type, an origin confusion matrix, ECE, and inference time per household-day. Results use 3 injection seeds (mean ± std) on a temporal test split and on a 3-household hold-out that never reaches fitting or thresholding.

**Results (prevalence 5%, 3 seeds):** event-F1 on the temporal test split is 0.89 for the supervised upper bound, 0.52 for the ensemble and the physics rules, and 0.16–0.31 for the other unsupervised detectors. Unsupervised detectors find the identity-breaking (naive) faults and miss the physics-consistent ones (H1). On the unseen hold-out households the supervised detector drops to 0.62 with 18 false alarms per household-week, while the rules hold at 0.52. Details: `docs/benchmark.md`.

Results are written to `results/benchmark/runs.jsonl`; tables are generated from it by `notebooks/04_benchmark.ipynb`.

## Explanations and the anomaly record

For the selected model, SHAP (TreeSHAP for tree models) and LIME produce per-case attributions, which are compared for stability and agreement. Each flagged case becomes an **anomaly record** with type, origin, severity, scores, attributions, a 64-dimensional signature and a plain-language template explanation.

## Memory and audit log

Two stores joined by `anomaly_id` (`docs/memory_audit.md`):

* **Qdrant** (cloud, Docker or embedded; an in-memory retriever for tests) holds the "Seen before?" memory: one 64-dim physics signature per case, filtered k-NN. Only **verified** cases are retrieved, and a written-back decision becomes reusable only after its outcome is confirmed (`verification_lag_h`, default 72 h), so unconfirmed feedback cannot leak into later decisions.
* An **append-only, hash-chained audit log** in SQLite (default) or PostgreSQL records every proposal, revision, retrieval, decision and human answer. Triggers block `UPDATE`/`DELETE`; `verify_chain()` recomputes every hash. Schema: `sql/schema.sql`.

## Two-agent decision loop

| | Agent 1 — Analyst | Agent 2 — Validator |
| --- | --- | --- |
| Reads | Detector score, type/origin probabilities (incl. `no_anomaly` for likely false alarms), SHAP/LIME | Household baseline, physics residuals, neighborhood coherence, NILM residuals, EV/PV load (DER), 7-day replay check, retrieved verified cases |
| Does **not** read | History, neighbors | Model probabilities, detector scores, SHAP/LIME, in any round (avoids anchoring) |
| Question | What does the model say, and what should be done? | Is that consistent with physics, the neighborhood and history? |

The agents choose from a **closed action set**, return structured JSON, exchange feedback for at most `R_max` rounds, and must cite evidence (uncited evidence is rejected). Giving them different evidence is what makes their agreement informative. Rule-based versions are kept as the fallback and as the ablation baseline.

## Confidence score and routing

Cases come from the **detector's alerts** (each contiguous alert run in one household is a case), so false alarms reach the decision layer as they would in deployment. For each case, the confidence is a calibrated probability that the proposed decision is correct (its action is acceptable for the true outcome and, for a real anomaly, its origin is right; a false alarm is right only when dismissed):

```
f = σ( β0 + βA·logit(A) + βL·L + βH·logit(H) + βG·G + βQ·Q )
```

| Term | Meaning |
| --- | --- |
| **A** | Local accuracy: calibrated precision of the model for the predicted type at this score |
| **L** | Convergence of the two agents (1 if converged in round 1, down to 0 if not converged) |
| **H** | Similarity-weighted outcome of top-k *verified* historical cases, shrunk toward a prior |
| **G** | Share of Validator checks supporting the proposed origin, weighted by validation precision |
| **Q** | Data completeness of the window |
| **D** | 1 when the decision was reused from memory (agents skipped) |

The weights β are **learned on validation data**, not hand-set, and calibration is checked on the test set (reliability diagram, ECE).

| Tier | Condition (thresholds chosen on validation) |
| --- | --- |
| 1 — Autonomous | `f ≥ τ_auto`, low-risk and reversible action, agents converged, origin = `data_quality` |
| 2 — Human approval | `f ≥ τ_review`, or any medium-risk action |
| 3 — Human-led | low `f`, no convergence, unseen type, any high-risk action, or origin = `adversarial` / `unknown` (a converged false-alarm dismissal goes to tier 2) |

The main evidence for `f` is the **risk–coverage curve** against the raw model probability. Cases the tiers escalate reach the **human user** as a review card (tier 2: approve / reject; tier 3: the human enters their own action and origin); the final decision is stored only after the human answers.

**Results (rule-based agents, test split):** on the deployable alert stream (167 cases, 133 of them detector false alarms) the decision error is 0.12 and `f` is well calibrated (ECE 0.055); tier-2 proposals are 99% correct and tier 3 collects the hard cases (37%). `f` ranks decisions no better than the classifier's own probability there, but on oracle event windows (69 harder cases) it ranks clearly better (AURC 0.19 vs 0.41, 95% CI of the gap excludes 0). Tier 1 stays empty at the 2% error target. With simulated operators (rubber-stamper, skeptic, calibrated), tiered-`f` routing gives the lowest final error (0.043 for a calibrated operator vs 0.120 always-auto, 0.075 for a model-probability threshold) at the cost of full operator load. Figures: `notebooks/05_decision_demo.ipynb`; details: `docs/decision_protocol.md`, `docs/model_card.md`.

## Quickstart

> Requires Python 3.11+. On Windows, use `.\tasks.ps1 <target>` instead of `make <target>`. Docker is optional (a local Qdrant or a Postgres audit log); by default the memory is in-process and the audit log is SQLite.

```bash
# 1. Clone and install
git clone https://github.com/BLINGBLANG0/tsyp.git
cd tsyp
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ml,deep,db,viz]"

# 2. Provide the data (see "License and data")
#    place Austin_TX_US_2020.csv in data/raw/

# 3. Optional: a Qdrant / Postgres service (otherwise in-process memory + SQLite)
cp .env.example .env
docker compose up -d

# 4. Run the pipeline
make data      # Steps 1-4: load, clean + quality mask, splits
make inject    # Steps 5-7: anomaly dataset + labels, features + NILM
make bench     # Step 8: 3-seed benchmark -> results/benchmark/runs.jsonl
make figures   # benchmark figures
make demo      # Steps 9-12: alerts -> agents -> f -> tiers -> audit log (+ oracle comparison)
make ablation  # rule-based agent ablation rows (add `--modes rule llm` with an LLM endpoint)
make test      # fast unit tests (no real data or database needed); make test-all for everything
```

## Repository structure

```
EnergyMind/
├── configs/            # data, injection, models, policy, agents (YAML)
├── data/               # raw (gitignored), clean, features, injected labels, splits
├── sql/schema.sql      # audit_event (hash chain, append-only) + optional case mirror
├── src/energymind/
│   ├── io.py clean.py validate.py splits.py
│   ├── inject/         # data_quality.py, adversarial.py, physical.py
│   ├── features.py nilm.py
│   ├── detect/         # robust_z, rules, sarima, iforest, lstm_ae, pyod, matrix_profile, ...
│   ├── classify.py evaluate.py explain.py records.py
│   ├── store.py retrieval.py
│   ├── agents/         # analyst, validator, llm_agent, deliberation, prompts/
│   ├── alerts.py       # detector alerts -> decision cases (+ ground-truth matching)
│   └── confidence.py policy.py review.py simulate_hil.py pipeline.py
├── notebooks/          # 01 inspect · 02 EDA · 03 injection gallery · 04 benchmark · 05 decision demo
├── tests/              # leakage, physics identities, injection determinism, deliberation, confidence
├── results/            # runs.jsonl, figures/
└── docs/               # data_report, anomaly_generation, benchmark, explainability, memory_audit,
                        # decision_protocol, model_card, fcl_design, paper_plan, proposal/
```

## Phase 2: federated continual learning

Phase 2 reframes shared learning as **federated continual learning (FCL)** using Avalanche with FedAvg. Nodes first share validated decisions (anomaly cards, never raw data); FCL then handles anomaly types that no node has seen, with replay to limit forgetting. Phase 1 contains the design only (`docs/fcl_design.md`). Other cities in the original data package, if available, are the natural additional nodes.

## Limitations

- The dataset is synthetic with weak weather–load coupling and only 13 households; conclusions about real fault rates or real reviewer behaviour are **not** claimed.
- Physics-consistent anomalies are mostly missed by unsupervised detectors, and the supervised detector does not transfer to unseen households.
- Tier 1 (autonomous) is empty at the 2% error target; every decision currently involves a human. Unseen attack types are never *proposed* correctly: a 7-day replay check escalates most replays to tier 3, but one of five replay alerts still reaches tier-2 approval with a "no action" proposal.
- The human-in-the-loop card is answered in the terminal or programmatically; operator behaviour is simulated. A reviewer UI and a user study are Phase 2.
- LLM agents have a 3-case smoke test only; the ablation rows are rule-based until an LLM endpoint is run.
- The Austin calendar and climate differ from a Tunisian deployment.
- Results are preliminary: one prevalence (5%), three seeds.

## License and data

- **Code:** MIT — see `LICENSE`.
- **Data:** `Austin_TX_US_2020.csv` exceeds GitHub's per-file limit; its source and licence are documented in `DATA_LICENSE.md`. Download it from Kaggle: <https://www.kaggle.com/datasets/shreddedcat/tsyp-austin-realdata>. The repository commits only a SHA-256 manifest (`data/raw/MANIFEST.csv`) and, where the licence allows, a compact Parquet of measured columns.

## Team

_Add team members, affiliation (IEEE Student Branch) and contact._

## Acknowledgements

TSYP14 EnergyMind Tunisia challenge organisers. Benchmarking practice follows the TSB-AD evaluation recommendations (no point-adjust, VUS-PR).
