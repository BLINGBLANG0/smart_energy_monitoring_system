# Decision protocol: agents, confidence, tiers and human oversight

> Implementation: `src/energymind/alerts.py`, `agents/` (M7), `confidence.py`,
> `policy.py`, `review.py`, `simulate_hil.py`, `pipeline.py` (M8). Config:
> `configs/policy.yaml`, `configs/agents.yaml`, `configs/store.yaml`. Reproduce:
> `make demo`. Figures: `notebooks/05_decision_demo.ipynb`.

This document specifies how EnergyMind turns a detector alert into an auditable
decision: two independent agents deliberate, a learned confidence scores the
decision, a tier decides who acts, and everything is written to an append-only log.

```
detector alerts ──► case ──► "seen before?" ──► two-agent deliberation ──► confidence f
 (rules, val-chosen      (M6 Qdrant,           (M7 Analyst+Validator)       (M8)
  threshold)              verified only)                │                     │
                                                        └──► tiered routing ──┴──► audit log
                                                             (autonomous | approval | human-led)
```

---

## 0. Where the cases come from

The decision layer starts from what a deployed system has: the **detector's alerts**.
`pipeline.prepare_windows` fits the detector (`rules` by default, `--detector` to
change) on the training months, chooses its threshold on validation at the false-alarm
budget (1 per household-week), and `alerts.alert_segments` turns every contiguous run
of alerts in one household (gaps ≤ 1 interval bridged) into one case. For scoring only,
`alerts.match_segments` attaches the injected event the segment overlaps — or
`no_anomaly` if it overlaps none (a **false alarm**). The agents never see this label.

`--case-source events` instead uses one case per injected event window (oracle
segmentation). It is kept as an upper bound for the decision layer; the comparison of
the two is part of the results (§8).

The origin classifier is trained on training-split windows: the injected events (per
household) **plus** the training alerts, so it learns a `no_anomaly` class and can tell
the Analyst that an alert is likely a false alarm.

## 1. The two agents (M7)

Two agents with **different evidence**, so that agreement is informative.

| | Agent 1 — Analyst | Agent 2 — Validator |
| --- | --- | --- |
| Reads | detector score, classifier `type`/`origin` probabilities (incl. `no_anomaly`), SHAP/LIME, model severity | identity residuals, baseline deviation, neighbourhood coherence, NILM residuals, sensor diagnostics, **EV/PV load** (`der.explained_load`), **7-day replay check** (`sensor.replay_match`), verified historical precedents |
| Does **not** read | physics, neighbours, history | model probabilities, detector scores, SHAP/LIME — **in any round** |
| Question | what does the model say, and what should be done? | is that consistent with physics, the neighbourhood and history? |
| Backend | LLM (`configs/agents.yaml`, family A) | LLM (family B, different model) |
| Fallback | `RuleBasedAnalyst` | `RuleBasedValidator` |

Rules enforced by the contract layer (`agents/base.py`, `agents/deliberation.py`):

* a **closed action set** and a closed **decision-origin** set (`data_quality`,
  `physical_event`, `adversarial`, `unknown`) — agents cannot invent either;
* every proposal must cite **≥1 valid evidence id** from its own view; uncited or
  unknown ids are rejected (`validate_citations`);
* **round 1 is blind**; later rounds disclose **only the evidence ids the peer cited**,
  on frozen previous-round snapshots. Disclosure to the Validator **withholds
  model-side evidence** (`model.*`, `xai.*`): the anti-anchoring property holds in every
  round, and withheld ids are logged in `peer_evidence_disclosed`
  (`analyst_withheld_model_ids`);
* an agent may change its action/origin **only by citing new evidence**
  (`validate_revision`); a change without new evidence is rejected and logged;
* the LLM's own `support` value is self-assessed and is **never** the system
  confidence.

**Rule-based Validator branches** (in order): frozen sensor (flat run) → dropout →
broken identity → **verbatim 7-day replay** (`adversarial`, `investigate_tampering`) →
coherent neighbourhood event → **deviation explained by measured EV/PV load**
(`no_action`) → depressed load with intact identities (`adversarial`) → otherwise
ambiguous (`flag_data_suspect`, `unknown`). The rule-based Analyst follows the
classifier: a clear `no_anomaly` top class → `no_action`; a clear origin → that origin's
action; ambiguous → `flag_data_suspect`.

**The loop** (`Deliberator`): bounded by `r_max = 3` (`configs/agents.yaml`).
Convergence requires the **same origin and the same action risk class**. When the
agents agree on the origin but propose different, equally risky actions, the agreed
action is the **lower-risk** one; ties go to the reversible action, then to the **less
invasive** one in the order of the closed action set in `configs/policy.yaml`
(`no_action` < `flag_data_suspect` < … ). Differing origins or risk classes do **not**
converge; non-convergence is preserved (never averaged) and the Analyst's last proposal
becomes the proposed decision. Every message (`deliberation_started`,
`analyst_proposal`, `validator_proposal`, `peer_evidence_disclosed`,
`revision_rejected`, `convergence`/`non_convergence`, `deliberation_completed`) is an
`audit_event` in the hash-chained log.

The two agents are **injected, not hard-coded**. To run the pipeline with LLM agents,
point `configs/agents.yaml` at the backend and pass them in:

```python
from energymind.agents.llm_agent import create_analyst_agent, create_validator_agent

report = pipeline.run(
    settings,
    analyst=create_analyst_agent(settings),
    validator=create_validator_agent(settings),
)
```

If the backend is unreachable, the agents fall back to the rule-based ones per call, so
the pipeline never blocks.

## 2. Closed action set, risk and correctness

From `configs/policy.yaml`; agents choose only from this set, listed from least to most
invasive.

| Action | Risk | Reversible | Correct for |
| --- | --- | --- | --- |
| `no_action` | low | yes | `no_anomaly` (false alarm) |
| `flag_data_suspect` | low | yes | `data_quality` |
| `quarantine_and_estimate` | medium | yes | `data_quality` |
| `request_meter_reread` | low | yes | `data_quality` |
| `open_maintenance_ticket` | medium | yes | `data_quality` |
| `notify_customer` | medium | no | — |
| `investigate_tampering` | high | no | `adversarial` |
| `coordinate_with_grid_operator` | high | no | `physical_event` |

**Correctness** (`policy.decision_correct`, the target of `f`, blueprint §12): a
decision is correct when its action is in `acceptable_actions` for the true outcome
and, for a real anomaly, its origin matches. A false alarm is correct only when
dismissed. (Earlier versions scored the origin alone.)

**Never automated** (the scenario acts on data, not equipment):
`remote_disconnect, switching, setpoint_change, load_control,
tampering_accusation, field_crew_dispatch`.

## 3. Confidence score `f` (M8)

`f` is the **calibrated probability that the proposed decision is correct** — not the
model's raw probability:

```
f = sigmoid( b0 + bA·logit(A) + bL·L_eff + bH·logit(H) + bG·G + bQ·Q + bD·D )
```

| Term | Meaning |
| --- | --- |
| **A** | local accuracy — isotonic calibration of the classifier probability **of the proposed origin** → P(correct), fitted on the earlier half of validation |
| **L_eff** | `(1 − D)·L` with `L` = 1 if converged in round 1, `1-(r-1)/r_max` if converged at `r`, 0 if not |
| **H** | similarity-weighted share of the retrieved, causal, **confirmed** verified precedents whose origin equals the proposed one, shrunk toward the validation base rate: `(Σ s·o + m·p0) / (Σ s + m)`, `m = 2` |
| **G** | **precision-weighted** share of the informative Validator checks (those with a pass/fail status) that support the proposed origin; each check's weight is its smoothed validation precision P(correct \| check supports), fitted with A |
| **Q** | data completeness of the window |
| **D** | 1 on the "seen before" reuse path (agents skipped), else 0 |

β are learned with L2-regularised logistic regression (`C = 1`) on the later half of
validation, never hand-set; the report carries bootstrap 95% CIs (1,000 resamples) and
variance-inflation factors (a constant feature has no VIF and is reported as `None`).

## 4. Tiered routing (M8)

`policy.py` routes with **both `f` and the action's risk**.

| Tier | Condition (thresholds chosen on validation) |
| --- | --- |
| **1 Autonomous** | `f ≥ τ_auto` **and** low-risk & reversible **and** converged **and** origin = `data_quality` |
| **2 Human approval** | `f ≥ τ_review`, or any medium-risk action; also a **converged dismissal** (`no_action` + `unknown`: both agents judge it a false alarm) |
| **3 Human-led** | low `f`, non-converged, unseen type (novelty), any high-risk action, `adversarial` or `unknown` origin (other than a converged dismissal), or any never-automate action |

`τ_auto` is the **lowest** threshold for which tier-1 decisions on validation meet the
error target `ε = 0.02`; `τ_review` is the lowest `f` at which decisions are better than
chance. A dismissal is never autonomous (tier 1 needs a `data_quality` origin).

## 5. Human in the loop (M8)

The human in the loop is the **real user / human reviewer** the system escalates to.

```
alert → Analyst → Validator → proposed decision + confidence f → tier
  tier 1 (autonomous)   → act
  tier 2 (uncertain)    → the human approves or rejects the agents' proposal
  tier 3 (high-risk)    → the human enters their own final action + origin
        → final decision stored (memory payload + audit log)
```

**Tier 2** (`review.review_card`, `tier=2`): the human sees the proposal, confidence,
reason and evidence, and may only approve or reject it. **Tier 3**: the proposal is
shown for reference only and the human enters their own action and origin (validated
against the closed sets; invalid input is re-prompted or rejected) — no pre-selected
action, to avoid anchoring.

**Only after the human answers is the final decision stored** (`record_decision` →
memory payload + audit event). A case with no answer stays `pending_human` — the
pipeline never invents a human response. Answers come from `human_decisions`
(per case), `--interactive-human-review` (terminal prompts), or batch defaults
(`--human-answer`, `--human-action` + `--human-origin`).

### 5.1 Simulated operators (blueprint §13)

`f` and the tiers decide *which* cases reach a human; `simulate_hil.py` asks what
happens when they do. Three operator profiles review the routed cases:
**rubber-stamper** (approves 95%), **skeptic** (rejects 40% at random) and
**calibrated** (approves with probability `f`). A rejected or human-led case is decided
by the operator alone, correct with probability `human_accuracy` (0.8 by default, swept
over 0.7/0.8/0.9 in the report). Four strategies are compared on the same test cases:
always-auto, a model-probability threshold (chosen on validation for the same `ε`),
tiered `f`, and all-human. Reported per strategy × operator: final error, operator
load, automation-bias rate P(approve | proposal wrong), unjustified-rejection rate
P(reject | proposal right), and unnecessary escalation. These are simulated operators,
not a user study.

## 6. Memory and the audit trail (M6)

* **Precedents**: only `status = 'verified'` cases are retrieved (filtered k-NN on the
  64-dim physics signature), strictly earlier than the query, and — for decisions
  written back by the pipeline — only once their outcome is confirmed:
  `verified_at = t_end + verification_lag_h` (72 h, `configs/store.yaml`). A case never
  matches itself.
* **Write-back**: a decision consistent with the outcome → `verified` (reusable after
  the lag); a wrong one → `rejected` (never retrieved).
* **Audit log**: append-only, hash-chained (`row_hash = SHA-256(prev_hash ‖
  canonical_json(row))`); triggers block `UPDATE`/`DELETE`. The log persists across
  runs; a report's `audit_events` holds that run's events, `audit` verifies the chain.

## 7. End-to-end pipeline (Step 12)

```
alerts (detector fit on train, threshold on val) → case windows
  → retrieve confirmed verified precedents → seen-before gate?
        yes → reuse the historical decision (agents skipped), D=1
        no  → two-agent deliberation (history as Validator evidence)
  → confidence f (A/G on val-A, β on val-B) → tier (τ on validation)
        tier 1 → autonomous: act and store the decision
        tier 2/3 → review card → human answer (or pending)
  → store the final decision + append-only audit log
  → report: calibration, risk–coverage (+ bootstrap CIs), tiers, operator simulation
```

## 8. Results (rule-based agents, prevalence 5%, seed 1, test split)

| | deployable: detector alerts | oracle: event windows |
| --- | --- | --- |
| val / test cases | 94 / 167 | 40 / 69 |
| test false alarms | 133 | 0 |
| decision error (origin error on real anomalies) | 0.120 (0.441) | 0.420 (0.391) |
| ECE of `f` | 0.055 | 0.190 |
| AURC `f` vs model probability | 0.028 vs 0.035; gap CI [−0.023, 0.002] (n.s.) | 0.188 vs 0.411; gap CI [−0.349, −0.094] |
| τ_auto / τ_review | 0.999 / 0.078 | 0.932 / 0.004 |
| tier 1 / 2 / 3 | 0 / 137 / 30 | 0 / 21 / 48 |
| tier-2 / tier-3 proposal accuracy | 0.99 / 0.37 | 0.81 / 0.48 |
| β with 95% CI excluding 0 | A, G | A, H, G |
| simulated final error, calibrated operator (always-auto / model threshold / tiered `f` / all-human) | 0.120 / 0.075 / 0.043 / 0.206 | 0.420 / 0.279 / 0.172 / 0.202 |
| operator load (model threshold / tiered `f`) | 25% / 100% | 86% / 100% |

Reading:

* **False alarms dominate the alert stream** (133 of 167 test cases: mostly single
  intervals, e.g. EV charging bursts). The classifier's `no_anomaly` class, the
  Validator's DER check and the less-invasive tie-break let the agents dismiss 97% of
  them correctly.
* **`f` is well calibrated on the alert stream** but does not rank better than the
  model probability there, because the classifier already dismisses false alarms
  confidently. Where the model is uncertain (oracle windows) `f` ranks clearly better.
* **The tiers separate good from bad proposals** (tier 2: 99% correct; tier 3: 37%), but
  **tier 1 is empty**: few validation cases are tier-1-eligible, and the 2% target then
  admits only `f ≥ 0.999`. Tiered routing gives the lowest simulated error at full
  operator load; reaching lower load needs more validation data, not a looser target.
* **Unseen attack types are never proposed correctly.** The Validator's replay check
  escalates 4 of 5 replay alerts (and 13 of 14 unseen-type oracle windows) to tier 3;
  the rest reach tier-2 approval with a `no_action` proposal.
* Compared with the previous 20-case run (test error 0.40, ECE 0.32, negative weight on
  A), the gains come from more cases, scoring the action, the false-alarm class, the
  DER and replay evidence, and the fixed evaluation — not from tuning on test.

## 9. Reproduce

```bash
make demo        # = the two commands below
python -W ignore -m energymind.pipeline --case-source alerts --output-json results/decision/m8_decision.json
python -W ignore -m energymind.pipeline --case-source events --output-json results/decision/m8_decision_events.json

python -W ignore -m energymind.pipeline --human-answer approve \
    --human-action flag_data_suspect --human-origin data_quality   # batch answers
python -W ignore -m energymind.pipeline --interactive-human-review  # real prompts
python -W ignore -m energymind.pipeline --qdrant --reset            # live Qdrant
python scripts/m7_ablation.py --modes rule --cases 40              # make ablation
```

**Tests**: contract and deliberation (`test_agent_base.py`, `test_analyst.py`,
`test_validator.py`, `test_llm_agent.py`, `test_deliberation.py`), alerts
(`test_alerts.py`), confidence/policy (`test_confidence.py`, `test_policy.py`),
operators (`test_simulate_hil.py`), human review (`test_review.py`), memory
(`test_store.py`, `test_retrieval.py`). `make test` runs the fast suite; the real-data
pipeline tests are marked `slow` (`make test-all`).

## 10. Limitations

* **Human review is not yet a UI** — cards are answered in the terminal or
  programmatically; trust metrics with real users are a Phase 2 study. The operator
  table is a simulation with an assumed `human_accuracy`.
* **One seed, rule-based agents.** The decision results use the 5%/seed-1 run; LLM
  agents have a 3-case smoke test only (`results/agents/m7_real_llm_smoke.json`), and
  `results/agents/m7_ablation.json` holds rule-based rows until an LLM endpoint is run.
* **Thresholds** are only as good as the validation split; they are re-fitted per run
  and must be frozen (with seeds) before the final results table.
* **The "seen before" path is rare**: it fired on 1 (alerts) and 2 (oracle) test cases
  and never in the β-fitting half of validation, so `D` is constant there and its weight
  is 0 — the reliability of decision reuse is not yet measured. The 72 h verification
  lag and `tau_sim = 0.9` keep reuse conservative.
* The `support` field is agent self-assessment; the calibrated confidence is `f`,
  computed downstream — never mixed with the LLM's own number.

**Phase 2**: the same `f` and tiers gate federated continual-learning decisions;
peer-retrieved precedents are forced to tier ≥ 2 at first use (`docs/fcl_design.md`).
