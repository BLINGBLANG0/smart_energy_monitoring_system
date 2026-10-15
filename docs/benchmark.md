# Benchmark: detection and classification (Step 8)

> Implementation: `src/energymind/benchmark.py`, `detect/`, `classify.py`, `evaluate.py`,
> `benchmark_plots.py`. Results: `results/benchmark/runs.jsonl`. Figures: `results/figures/benchmark/bench_*.png`.
> Reproduce: `python -m energymind.benchmark --prevalence 0.05 --seeds 1 2 3`.

This document specifies how the anomaly detectors and the type/origin classifier
are evaluated, and reports the Phase 1 results.

---

## 1. Scope

Two tasks are scored **separately**:

* **Detection** — is this window anomalous? Scored at **event level** against the
  injected labels.
* **Classification** — which `type` and `origin`? Scored per event.

Detection and classification are deliberately decoupled: unsupervised detectors
cannot emit a *type*, so classification is a separate supervised model.

## 2. What the models consume

| Artifact | Shape | Role |
| --- | --- | --- |
| `data/injected/injected_p{p}_s{seed}.parquet` | 227,760 × 54 | injected multi-channel series (time-series detectors) |
| `data/features/features.parquet` | 227,760 × 99 | past-only feature table (tabular detectors, classifier) |
| `data/injected/labels.parquet` | events × 13 | ground truth: `type`, `origin`, `severity`, `variant`, `scope` |
| `data/splits.json` | — | temporal windows + 3 hold-out households |

The detectors never see the raw CSV or the clean baseline; features are
recomputed on the injected series (`features.build_features`). One dataset is
produced **per `(prevalence, seed)`**; the reported grid uses prevalence 5% and
seeds 1–3.

## 3. Detectors

| Detector | Family | Input | What it targets |
| --- | --- | --- | --- |
| `robust_z` | baseline | `|P - median(how)| / (1.4826 MAD)` | the bar to beat |
| `rules` | rules | physics residuals + baseline z + coherence | naive injections (broken identities) |
| `seasonal_naive` | forecasting | `|P[t] - P[t-48]|` in robust units (scale fitted per household on train) | the forecasting baseline (SARIMA is the slower, optional upgrade) |
| `iforest` | classical ML | window features | tabular outliers |
| `ecod` | statistical (PyOD) | window features | parameter-free tail anomalies |
| `matrix_profile` | distance | univariate P (STUMPY) | discords **+ 7-day replay check** |
| `ensemble` | ensemble | mean of per-household robust z of rules + ecod + matrix_profile + iforest (median/MAD fitted on **train** scores) | combined unsupervised |
| `lstm_ae` | deep | 48-step multichannel windows (PyTorch) | multivariate reconstruction |
| `supervised` | supervised | interval features + physics + NILM residual | **labelled upper bound** |

All detectors implement the same interface (`fit` on train, `score` → higher =
more anomalous) and consume the Step 6 feature table.

## 4. Evaluation protocol

* **Unit = the injected event.** An event counts as detected if **any alert** falls
  inside `[t_start − 1, t_end + 1]`. Neighbourhood events count once, even though
  they touch many households. Events are restricted to those overlapping the
  evaluated split (`evaluate.relevant_events`), so a test score is not diluted by
  train/val events.
* **No point-adjusted F1.** Precision is measured over the alerts themselves.
* **Thresholds** are chosen on **validation** at a fixed false-alarm budget of
  **1 per household-week** (`configs/models.yaml`), but **at event level**: among
  thresholds satisfying the budget we pick the one maximising event-F1.
  * `global` — one threshold for all households;
  * `+ph` — one threshold **per household** (each within its share of the budget);
  * `.oracle` — the best threshold on the **test** split with **no** budget
    constraint (an upper bound for that score, not a usable operating point).
* **Splits.** Temporal train (Jan–Aug) / val (Sep–Oct) / test (Nov–Dec) on the 10
  train/val households, **and** a 3-household hold-out (`HH_00053` EV, `HH_00072` commercial,
  `HH_00089` solar; `benchmark.evaluation_parts`). Detectors are fit on train and
  thresholded on val **without** the hold-out households; the hold-out is scored on
  its **test months only**, so it measures transfer to unseen households and never
  re-scores months a detector was trained on. (Before this fix the hold-out score
  covered the whole year of households that were also in the training set; those
  pre-fix rows are in git history, commit `7decdbc`.)
* **Seeds.** 3 injection seeds, mean ± std.

## 5. Metrics (`evaluate.evaluate`)

| Metric | Definition |
| --- | --- |
| `event_recall` | detected events / events |
| `alert_precision` | alerts inside an event / all alerts |
| `event_f1` | harmonic mean of the two |
| `pr_auc` | point-level average precision |
| `vus_pr` | volume under the PR surface (TSB-AD): soft-label average precision with a `sqrt` ramp of `l = 0..4` intervals around each event, averaged over `l` (`evaluate.vus_pr`) |
| `inference_ms_per_household_day` | wall-clock scoring time / (households × days) |
| `fa_per_household_week` | false alarms / (households × weeks) |
| `latency_median` | intervals from `t_start` to the first alert |
| `recall_by_type/severity/variant/scope` | event recall per group |
| `recall_by_length` | event recall by length bucket (1, 2–6, 7–48, 49+ intervals) |

Classification reports `type_macro_f1`, `origin_accuracy` and `origin_ece`
(expected calibration error).

## 6. Results — 3 seeds, prevalence 5%

### 6.1 Temporal test split (10 train/val households, Nov–Dec)

**Detection** (event-F1 mean ± std over seeds at the global operating point; other
columns are seed means):

| Detector | event F1 | recall | precision | PR-AUC | VUS-PR | FA / hh-week | ms / hh-day |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **supervised** | **0.888 ± 0.005** | 0.82 | 0.96 | 0.74 | 0.73 | 0.68 | 0.24 |
| ensemble | 0.522 ± 0.021 | 0.36 | 0.98 | 0.46 | 0.46 | 0.10 | 1.29 |
| **rules** | **0.516 ± 0.018** | 0.35 | 0.98 | 0.29 | 0.29 | 0.10 | 0.01 |
| ecod | 0.311 ± 0.085 | 0.19 | 0.89 | 0.35 | 0.35 | 0.30 | 0.26 |
| matrix_profile | 0.284 ± 0.044 | 0.17 | 0.90 | 0.27 | 0.27 | 0.65 | 2.02 |
| iforest | 0.181 ± 0.045 | 0.11 | 0.50 | 0.27 | 0.28 | 1.35 | 0.27 |
| lstm_ae | 0.173 ± 0.072 | 0.13 | 0.40 | 0.14 | 0.14 | 1.52 | 0.39 |
| seasonal_naive | 0.171 ± 0.042 | 0.10 | 0.64 | 0.15 | 0.15 | 0.58 | 0.01 |
| robust_z | 0.159 ± 0.016 | 0.09 | 0.93 | 0.16 | 0.17 | 0.10 | 0.00 |

**Per-household thresholds** (`+ph`, event-F1): supervised 0.892 ± 0.020, ensemble
0.677 ± 0.033, rules 0.559 ± 0.028, ecod 0.417, seasonal_naive 0.390, robust_z 0.366,
iforest 0.361, matrix_profile 0.292, lstm_ae 0.229.

**Oracle ceilings** (best test threshold, no budget): supervised 0.901, ensemble 0.676,
rules 0.535, ecod 0.501, iforest 0.443, matrix_profile 0.342, robust_z 0.337,
seasonal_naive 0.309, lstm_ae 0.269. The supervised score sits at its ceiling; the
unsupervised scores have headroom only via better models (and, for the ensemble,
per-household thresholds), not a better global threshold.

**Where the misses are (seed 1).** For `rules`, recall is **0.76 on naive** and **0.00
on consistent** variants; by length 0.00 (1 interval), 0.00 (2–6), 0.53 (7–48), 0.15
(49+). The unsupervised detectors find the identity-breaking faults and miss the
physics-consistent ones — hypothesis **H1** confirmed. The **supervised** detector,
trained on the labels, recovers consistent recall to **0.70** (naive 0.96).

### 6.2 Household hold-out (3 unseen households, test months)

| Detector | event F1 | recall | precision | FA / hh-week |
| --- | --- | --- | --- | --- |
| supervised | 0.617 ± 0.312 | 0.88 | 0.54 | **18.47** |
| ensemble | 0.518 ± 0.209 | 0.38 | 0.87 | 0.32 |
| rules | 0.517 ± 0.135 | 0.38 | 0.85 | 0.36 |
| matrix_profile | 0.256 ± 0.035 | 0.15 | 0.81 | 1.25 |
| ecod | 0.208 ± 0.079 | 0.13 | 0.57 | 0.70 |
| robust_z | 0.188 ± 0.075 | 0.11 | 0.60 | 0.36 |
| iforest | 0.160 ± 0.034 | 0.10 | 0.52 | 0.99 |
| lstm_ae | 0.150 ± 0.161 | 0.20 | 0.27 | 5.02 |
| seasonal_naive | 0.109 ± 0.022 | 0.06 | 0.50 | 0.29 |

The hold-out has 14–22 events per seed, hence the wide spread. **The labelled detector
does not transfer**: on households it never saw, its threshold produces 18 false alarms
per household-week (budget: 1). Seed 1 attributes them: 372 of 395 false-alarm rows
come from the commercial hold-out household `HH_00072` (one commercial household is
in training, and its load level differs), 18 from the solar household, 5 from the EV
household. A model that learned the training households' load levels mistakes a new
load profile for an anomaly. The physics
rules transfer unchanged (0.52 on both splits) because they test identities, not load
levels. This is the motivation for per-node adaptation in Phase 2
(`docs/fcl_design.md`).

![leaderboard](../results/figures/benchmark/bench_detection_leaderboard.png)

![recall breakdown](../results/figures/benchmark/bench_recall_breakdown.png)

## 7. Classification

Each **event** becomes one case: detector-relevant features are aggregated (mean and
max) over the event window, plus the detector scores and the window duration. Every
feature is computed from the observed window; the event's label columns (`scope`, the
number of households the injector touched) are kept for scoring only. (Earlier
versions fed `scope` and the injected household count to the model — a label leak; the
classifier now has to infer coherence from the observed `neigh_share`.) LightGBM
(primary) and Random Forest (TreeSHAP-friendly comparison) are isotonic-calibrated and
chosen by validation macro-F1.

| Seed | model | type macro-F1 | origin accuracy | origin ECE |
| --- | --- | --- | --- | --- |
| 1 | LightGBM | 0.504 | 0.797 | 0.026 |
| 2 | LightGBM | 0.595 | 0.800 | 0.203 |
| 3 | LightGBM | 0.533 | 0.784 | 0.224 |

Removing the leaky features left origin accuracy at ~0.80, so the coherence signal
is genuinely in the data. Type macro-F1 is noisy: there are only ~200 train / ~50 test
events and some types have 1–4 examples.

![classifier](../results/figures/benchmark/bench_classifier.png)

Score separability and the precision-recall curves behind the leaderboard:

![score distributions](../results/figures/benchmark/bench_score_distributions.png)

![PR curves](../results/figures/benchmark/bench_pr_curves.png)

## 8. Selection rule

> Pick the detector with the best **event-F1 at the fixed false-alarm budget**,
> among those meeting a recall floor on high-severity anomalies; report 3 seeds
> mean ± std, no point-adjusted F1.

## 9. Reproduce

```bash
python -m energymind.inject --prevalence 0.05 --seed 1   # labels + series
python -m energymind.features                            # features + NILM
python -m energymind.benchmark --prevalence 0.05 --seeds 1 2 3
python -m energymind.benchmark_plots --prevalence 0.05 --seed 1
# or: make inject && make bench && make figures
```

`results/benchmark/runs.jsonl` — one record per `(task, model, thresholding, prevalence,
seed, split)` with metrics, `git_commit`, `config_hash`, timestamp. Figures:
`bench_detection_leaderboard`, `bench_detector_tradeoff`, `bench_recall_breakdown`,
`bench_score_distributions`, `bench_pr_curves`, `bench_classifier`.

## 10. Limitations

* Synthetic data with weak weather–load coupling; **no claim about real fault
  rates**.
* The supervised detector uses the injected labels and is an **upper bound**, not
  a deployable unsupervised method.
* `lstm_ae` is trained briefly (CPU); USAD/TranAD would be the upgrade (not
  implemented). SARIMA, COPOD, HBOS and MOMENT are configured but disabled.
* Only prevalence 5% × seeds 1–3 is reported here; the grid (1/5/10%) is configurable
  (`--prevalence`).
* The hold-out has few events per seed (14–22); its means carry wide CIs.
* Classification is limited by the small number of events per type.
