# Model card — EnergyMind Phase 1

> Covers the models that make or rank decisions: the anomaly **detectors**, the
> **type/origin classifier**, the two **agents** and the learned **confidence `f`**.
> Numbers are from `results/benchmark/runs.jsonl` (3 injection seeds, prevalence 5%) and
> `results/decision/m8_decision*.json`; regenerate with `make bench` and `make demo`.

## 1. Overview

| Component | Model | Code | Trained on |
| --- | --- | --- | --- |
| Detector (deployed in the decision layer) | `rules`: physics-identity violation + robust baseline z | `detect/rules.py` | nothing to fit; alert threshold chosen on validation at 1 false alarm / household-week |
| Detectors (benchmarked) | robust z, seasonal-naive, Isolation Forest, ECOD, matrix profile, LSTM-AE, robust-mean ensemble, supervised LightGBM (upper bound) | `detect/` | training months (Jan–Aug) of the 10 train/val households |
| Type / origin classifier | LightGBM, isotonic-calibrated (Random Forest as comparison) | `classify.py` | training-split event windows and training alert segments (incl. `no_anomaly`) |
| Agents | rule-based Analyst + Validator (fallback and ablation baseline); LLM agents via Ollama / OpenAI-compatible (`configs/agents.yaml`) | `agents/` | not trained; closed action set, cited evidence |
| Confidence `f` | L2 logistic regression over A, L, H, G, Q, D | `confidence.py` | later half of validation (A and G weights on the earlier half) |

Version `0.1.0` (`pyproject.toml`); every result row carries `git_commit` and
`config_hash`.

## 2. Intended use

* **Primary use.** A trust layer between smart-meter data and automated actions on that
  data: flag, quarantine or dismiss suspect readings, and route each decision to
  autonomous action, human approval or a human-led decision.
* **Users.** Data-quality analysts and grid operators reviewing escalated cases.
* **Actions in scope.** The closed action set in `configs/policy.yaml`. The system
  acts on **data**, not equipment.
* **Out of scope / never automated.** Remote disconnect, switching, set-point changes,
  load control, tampering accusations, field-crew dispatch. `investigate_tampering`
  and `coordinate_with_grid_operator` are high-risk and always human-led.

## 3. Data

* `Austin_TX_US_2020.csv`: 13 households, 30-min, 2020, **synthetic** (230 V / 50 Hz on
  an Austin calendar and climate). See `docs/data_report.md` (F1–F10).
* Anomalies are **injected** (15 types × naive/consistent variants, three origins) with
  a seeded injector (`docs/anomaly_generation.md`); the 698 provided labels are a sanity
  set only.
* Splits: temporal train Jan–Aug / val Sep–Oct / test Nov–Dec, plus a 3-household
  hold-out (one solar, one EV, one commercial) that never reaches fitting or threshold
  selection and is scored on its test months only.

## 4. Performance

### 4.1 Detection (event-F1 at the false-alarm budget, test, mean ± std over 3 seeds)

| Detector | event-F1 | recall | precision | VUS-PR | FA / hh-week | hold-out F1 |
| --- | --- | --- | --- | --- | --- | --- |
| supervised (labelled upper bound) | 0.888 ± 0.005 | 0.82 | 0.96 | 0.73 | 0.68 | 0.62 ± 0.31 |
| ensemble | 0.522 ± 0.021 | 0.36 | 0.98 | 0.46 | 0.10 | 0.52 ± 0.21 |
| rules | 0.516 ± 0.018 | 0.35 | 0.98 | 0.29 | 0.10 | 0.52 ± 0.14 |

Unsupervised detectors find **naive** (identity-breaking) faults and miss most
**consistent** ones (rules, seed 1: recall 0.76 naive vs 0.00 consistent). Full table:
`docs/benchmark.md`.

### 4.2 Classification (test events)

LightGBM: type macro-F1 0.50–0.60, origin accuracy 0.78–0.80, origin ECE 0.03–0.22
across seeds. All features are computed from the observed window; label-derived scope
features were removed in this version.

### 4.3 Decision layer (rule-based agents, test split)

| | deployable (detector alerts) | oracle event windows |
| --- | --- | --- |
| test cases (false alarms) | 167 (133) | 69 (0) |
| decision error | 0.120 | 0.420 |
| ECE of `f` | 0.055 | 0.190 |
| AURC `f` vs model probability | 0.028 vs 0.035 (no significant gap, 95% CI [−0.023, 0.002]) | 0.188 vs 0.411 (`f` better, 95% CI of the gap [−0.35, −0.09]) |
| tier 1 / 2 / 3 | 0 / 137 / 30 | 0 / 21 / 48 |
| tier-2 / tier-3 accuracy | 0.99 / 0.37 | 0.81 / 0.48 |
| simulated final error (calibrated operator): always-auto / model threshold / tiered `f` / all-human | 0.120 / 0.075 / 0.043 / 0.206 | 0.420 / 0.279 / 0.172 / 0.202 |

A decision is correct when its action is acceptable for the true outcome and, for a real
anomaly, its origin matches (`acceptable_actions` in `configs/policy.yaml`).

## 5. Limitations

* **Synthetic data, 13 households.** No claim about real fault rates, real theft or real
  reviewer behaviour.
* **Consistent anomalies are hard.** Unsupervised recall on physics-consistent faults
  is near zero; the supervised detector recovers them but does not transfer to unseen
  households (hold-out false alarms 18 / household-week).
* **Unseen types can look like false alarms.** `replay` and `mimicry` are withheld from
  training, so the classifier rates a replayed block a likely false alarm and the
  Analyst proposes `no_action`. The Validator's 7-day replay check (an exact copy of the
  household's own past week) disagrees, so the case escalates: 4 of 5 replay alerts and
  13 of 14 unseen-type oracle windows reach tier 3. The remaining one reaches tier-2
  approval with a "no action" proposal — exactly where automation bias bites. None of
  the 19 is *proposed* correctly; detection of them relies on the human.
* **Tier 1 is empty.** With few eligible data-quality validation cases, the 2% error
  target admits no autonomous decision; every decision currently involves a human.
* **`f` adds ranking value where the model is uncertain** (oracle windows), not on an
  alert stream dominated by confidently dismissed false alarms.
* **Tiered routing has the lowest simulated error but full operator load**, because
  tier 1 is empty; the model-probability threshold reaches 0.075 at 25% load. Lower
  load needs autonomous tier-1 decisions, i.e. more validation data at the 2% target.
* **Human-in-the-loop numbers are simulated** (three operator profiles,
  `simulate_hil.py`); trust metrics with real users are a Phase 2 study.
* **LLM agents** have only a 3-case smoke test (`results/agents/m7_real_llm_smoke.json`); the
  ablation rows in `results/agents/m7_ablation.json` are rule-based until an LLM endpoint is
  run (`scripts/m7_ablation.py --modes rule llm`).

## 6. Ethical and safety considerations

* **No equipment actions** and a never-automate list; high-risk and adversarial
  decisions are always human-led, and tier-3 cards show no pre-selected action.
* **Tampering is never asserted automatically.** An `adversarial` origin routes to a
  human; the card says "possible tampering".
* **Privacy.** Memory stores 64-dim physics signatures, not raw consumption. Phase 2
  shares signatures and weights only (`docs/fcl_design.md`).
* **Auditability.** Every proposal, revision, retrieval, decision and human answer is an
  append-only, hash-chained audit event (`docs/memory_audit.md`); prompts are hashed
  into each proposal.
* **Feedback hygiene.** Only verified decisions are reused, and only after their
  outcome is confirmed (`verification_lag_h`); the test set is never trained on.

## 7. Reproduce

```bash
make data && make inject     # Steps 1-7
make bench && make figures   # detection + classification, results/benchmark/runs.jsonl
make demo                    # decision layer, results/decision/m8_decision*.json
make test                    # fast tests; make test-all for the real-data ones
```
