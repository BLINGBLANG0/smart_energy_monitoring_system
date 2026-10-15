# Phase 2 design: federated continual learning (G4)

> Status: **design only** — no multi-node code in Phase 1. Source: blueprint §14.
> Phase 1 hooks it relies on: `retrieval.Retriever` (one search interface),
> `splits.experience_ids` (`experience_id = month`), `Case.verified_at` (verification
> lag), `policy.classify_tier` (tiers), `confidence.ConfidenceModel` (`f`).

The challenge's fourth goal is shared learning with privacy. EnergyMind meets it in
Phase 2 as **federated continual learning (FCL)**: every node (a neighbourhood, a
factory line, a microgrid) learns continually from its own anomaly stream, nodes first
share **verified decisions** through their vector memories, and only an anomaly that no
node has stored triggers federated averaging of model weights. Raw readings never leave
a node.

---

## 1. Why FCL, and what Phase 1 already shows

* **Continual.** New anomaly types appear after deployment (`replay` and `mimicry` are
  withheld from training in Phase 1 for exactly this reason), and normal load drifts
  with the seasons (finding O3: a baseline fitted on Jan–Aug is biased in Sep–Dec).
  Retraining from scratch forgets older patterns; fine-tuning on new data alone causes
  catastrophic forgetting.
* **Federated.** Smart-meter data reveals household routines, so it should stay local,
  and each node sees anomaly types the others have not yet seen.
* **Evidence from Phase 1.** The household hold-out (`docs/benchmark.md` §6.2) shows the
  labelled detector does **not** transfer to unseen households: its event-F1 drops from
  0.89 (temporal test) to 0.62 ± 0.31, with 18 false alarms per household-week against
  a budget of 1. Physics rules transfer (0.52 on both). Models trained on one population
  need local adaptation, and that is what FCL provides without pooling data.

## 2. Decision sharing first, FCL for what nobody has seen

```mermaid
flowchart TD
    A[Anomaly at node i\ndetected + classified + signature] --> L{Local vector memory:\nverified match?}
    L -->|yes| RL[Reuse local decision\nconfidence f, usual tiers]
    L -->|no| P{Peer search: send the 64-dim\nsignature only}
    P -->|verified match at node j| RP[Import node j's decision\nas a PROPOSAL, tier >= 2 at first use]
    RP --> V[Operator confirms locally\ncase stored at node i as verified]
    P -->|no match anywhere\n+ classifier novelty high| N[Novel anomaly:\ntwo agents + human-led tier 3]
    N --> Q[(Local queue of verified\nexamples of the new pattern)]
    Q --> T{>= n_min verified examples\nor drift detector fires?}
    T -->|no| Q
    T -->|yes| FCL[FCL round: local Avalanche training\nIncrementalClassifier adds the class\nReplay / EWC against forgetting]
    FCL --> AGG[FedAvg across nodes\n+ new class id broadcast]
    AGG --> REG[(Shared registry:\nclass definition + verified signatures)]
    REG --> P
```

| Step | Crosses node boundaries | Stays local |
| --- | --- | --- |
| Peer search | 64-dim signature, predicted type/origin, node type | raw readings, household id, timestamps finer than the hour |
| Peer answer | top-k verified cases: signature, decision, outcome, similarity, model version | the peer's evidence and operator identities |
| FCL round | model weights, new class id and definition | replay buffers, training data |

### Rules that keep sharing safe

* **A peer decision is never auto-executed at first use.** Context differs (a factory
  line is not a household), so it enters as a proposal at tier ≥ 2. Once confirmed
  locally it becomes a local verified case and is reused normally.
* **Only verified, confirmed cases are shared.** Phase 1 already enforces this locally:
  retrieval returns `status = verified` only, and a written-back decision becomes
  retrievable only after `verification_lag_h` (default 72 h, `configs/store.yaml`). Peers
  answer with cases seen at ≥ k households (k-anonymity), signed by the node, and a
  node's answers are weighted by its own verified precision.
* **"Not stored anywhere" needs two conditions:** maximum similarity across all memories
  below `tau_sim`, **and** classifier novelty above its threshold. Similarity alone would
  call every slightly unusual known fault "new".
* **One example is not enough to train on.** An FCL round starts when a node holds
  `n_min` verified examples of the new pattern (e.g. 20, tuned in Phase 2) or when its
  drift detector fires.
* After the round, the new class id and its verified signatures enter the shared
  registry, so the next node that meets the pattern gets a peer match instead of
  starting from zero.

## 3. The Phase 1 interface Phase 2 plugs into

Retrieval already sits behind one interface (`src/energymind/retrieval.py`):

```python
class Retriever(Protocol):
    def upsert(self, cases: list[Case]) -> None: ...
    def search(self, signature, *, type_pred=None, origin_pred=None,
               status="verified", k=5, before=None) -> list[Match]: ...
    def count(self) -> int: ...
```

`InMemoryRetriever` and `LocalQdrantRetriever` implement it today. Phase 2 adds a
`PeerRetriever` (local search first, then a signed query to peers or the shared
registry) behind the same protocol, so the pipeline, the "seen before" gate, the
Validator's history evidence and the `H` term of `f` stay unchanged. Peer matches carry
`source="peer:<node>"` so the router can force tier ≥ 2 on first use.

## 4. Mapping to Avalanche

| Avalanche concept | In EnergyMind |
| --- | --- |
| Experience | one month of a node's data with its anomalies (`experience_id = month`, `splits.experience_ids`) |
| Scenario | domain-incremental for detection (same task, drifting normal load); class-incremental for classification (new anomaly types per experience) |
| Model | the PyTorch LSTM-AE (`detect/lstm_ae.py`) for detection; an MLP classifier with an `IncrementalClassifier` head that adds output units for a new anomaly type |
| Strategy | baselines: Naive (fine-tune), Cumulative (upper bound); CL: Replay (small local buffer), EWC, LwF |
| Metrics | average F1 across experiences, forgetting, backward and forward transfer, per node |

Avalanche handles the continual part and is not a federated framework. The federation
is a small FedAvg loop around Avalanche strategies (or Flower as the transport).

```python
for t, month in enumerate(months):                    # experience index
    local_states = []
    for node in nodes:
        node.model.load_state_dict(global_state)
        node.strategy.train(node.stream[t])             # Replay / EWC on local data only
        local_states.append((node.model.state_dict(), node.n_samples[t]))
    global_state = fedavg(local_states)                 # sample-weighted; heads aligned by class id
    for node in nodes:
        node.strategy.eval(node.test_stream[: t + 1])   # forgetting on every past experience
```

## 5. What is shared, what stays local

| Item | Shared? | Why |
| --- | --- | --- |
| Raw readings, household ids, replay buffers | no | personal data |
| Model weights after each experience | yes (optionally secure aggregation or DP noise) | joint learning without pooling data |
| New class ids and their definitions | yes | every node's head grows consistently |
| Verified case signatures (64-dim) with origin and outcome | yes, only if seen at ≥ k households | cross-node "seen before" |
| Calibration tables (precision per type and score bin; check precisions for `G`) | yes, aggregated | a new node starts calibrated |

The 64-dim signature (`records.build_signature`) is a resampled, per-household
standardised shape plus physics residuals: it carries no absolute consumption level or
household identity, which is why it, and not the window, is what crosses nodes.

## 6. Governance carries over unchanged

The same confidence `f` and tiers gate FCL-era decisions. Two additions:

* `D`-style indicator **P** (peer precedent used) enters the confidence regression, so
  `f` learns how reliable imported decisions are, separately from local reuse;
* a model update from an FCL round is a **model version change**: it is written to the
  audit log, and the thresholds `tau_auto` / `tau_review` are re-chosen on the node's
  validation month before the new model may act autonomously.

## 7. Phase 2 experiment

* **Nodes.** If the original `Data.zip` holds other cities, each city is a node (a
  natural non-IID split). Otherwise the 13 Austin households form 3 nodes by type
  (residential, solar/EV, commercial).
* **Comparisons.** Local-only CL; centralised CL (upper bound); FedAvg without CL; FCL
  (FedAvg + Replay/EWC).
* **Metrics.** Per-node event-F1 and macro-F1 per experience, forgetting, forward
  transfer to unseen types (`replay`, `mimicry`), false alarms per household-week, and
  the decision-layer metrics of Phase 1 (risk–coverage of `f`, tier accuracy).
* **Baselines to cite.** Shrestha/Nowroozi et al. (LSTM-AE + FedAvg, 3 clients) for FL;
  the drift-aware VAE ensemble (arXiv 2602.12976) for incremental learning.

## 8. Open risks

* **Non-IID heads.** Class-incremental heads must be aligned by class id before FedAvg;
  the registry is the source of truth for ids.
* **Poisoned peers.** Robust aggregation (median / trimmed mean) and per-node precision
  weighting limit a faulty or malicious node.
* **Synthetic data.** Every Phase 1 limitation (13 synthetic households, Austin
  calendar) carries over; a real multi-utility pilot is the external test.
