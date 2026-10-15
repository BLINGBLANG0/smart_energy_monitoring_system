"""Simulated operators for over- and under-trust (blueprint Section 13, Phase 1).

The tiers decide *which* cases reach a human; this module asks what happens when
they do, under three simulated operator profiles, and compares routing strategies
on the same test cases:

Operators (tier-2 approval behaviour, from the blueprint):

* ``rubber_stamper`` -- approves 95% of proposals (over-trust);
* ``skeptic``        -- rejects 40% of proposals at random (under-trust);
* ``calibrated``     -- approves with probability ``f`` (reliance tracks confidence).

When an operator rejects a proposal, or leads a tier-3 case, they decide on their
own, and that independent decision is correct with probability ``human_accuracy``
(an explicit assumption, swept in the report rather than hidden).

Strategies:

* ``always_auto``      -- every proposal is applied, no human;
* ``model_threshold``  -- auto when the raw model probability ``>= tau_model``
  (chosen on validation for the same error target), otherwise human approval;
* ``tiered_f``         -- the EnergyMind tiers (1 auto, 2 approval, 3 human-led);
* ``all_human``        -- every case is human-led.

Metrics per (strategy, operator), Monte-Carlo averaged: final error, operator load
(share of cases a human touches), automation-bias rate P(approve | proposal wrong),
unjustified-rejection rate P(reject | proposal right), and unnecessary escalation
(share of escalated cases whose proposal was already right). Real reviewer
behaviour is a Phase 2 user study; nothing here claims it.
"""

from __future__ import annotations

import numpy as np

OPERATORS = ("rubber_stamper", "skeptic", "calibrated")
STRATEGIES = ("always_auto", "model_threshold", "tiered_f", "all_human")
#: Default accuracy of an operator's own (independent) decision.
HUMAN_ACCURACY = 0.8


def approve_probability(operator: str, f: float) -> float:
    if operator == "rubber_stamper":
        return 0.95
    if operator == "skeptic":
        return 0.60
    if operator == "calibrated":
        return float(min(max(f, 0.0), 1.0))
    raise ValueError(f"unknown operator: {operator}")


def choose_model_threshold(val_cases: list[dict], error_target: float) -> float:
    """Lowest raw-model-probability threshold whose auto decisions meet ``error_target``.

    Returns ``inf`` (nothing automated) when no threshold meets the target on
    validation -- the same rule ``policy.choose_thresholds`` applies to ``f``.
    """
    confs = sorted({float(c["model_conf"]) for c in val_cases})
    for tau in confs:
        auto = [c for c in val_cases if float(c["model_conf"]) >= tau]
        if auto and 1.0 - np.mean([bool(c["correct"]) for c in auto]) <= error_target:
            return float(tau)
    return float("inf")


def _route(strategy: str, case: dict, tau_model: float) -> str:
    """``auto`` / ``approval`` / ``human_led`` for one case under one strategy."""
    if strategy == "always_auto":
        return "auto"
    if strategy == "all_human":
        return "human_led"
    if strategy == "model_threshold":
        return "auto" if float(case["model_conf"]) >= tau_model else "approval"
    if strategy == "tiered_f":
        return {1: "auto", 2: "approval"}.get(case.get("tier"), "human_led")
    raise ValueError(f"unknown strategy: {strategy}")


def simulate(
    test_cases: list[dict],
    *,
    tau_model: float,
    human_accuracy: float = HUMAN_ACCURACY,
    n_sims: int = 200,
    seed: int = 0,
) -> dict:
    """Monte-Carlo table ``{strategy: {operator: metrics}}`` over ``test_cases``.

    Each case needs ``f``, ``model_conf``, ``correct`` (the proposal was right) and
    ``tier`` (the EnergyMind routing).
    """
    if not test_cases:
        return {}
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, dict]] = {}
    for strategy in STRATEGIES:
        routes = [_route(strategy, c, tau_model) for c in test_cases]
        out[strategy] = {}
        for operator in OPERATORS:
            errors, bias, unjust = [], [], []
            for _ in range(n_sims):
                wrong = 0
                approve_wrong = n_wrong_reviewed = 0
                reject_right = n_right_reviewed = 0
                for case, route in zip(test_cases, routes, strict=True):
                    right = bool(case["correct"])
                    if route == "auto":
                        final = right
                    elif route == "human_led":
                        final = rng.random() < human_accuracy
                    else:
                        approved = rng.random() < approve_probability(operator, case["f"])
                        if right:
                            n_right_reviewed += 1
                            reject_right += not approved
                        else:
                            n_wrong_reviewed += 1
                            approve_wrong += approved
                        final = right if approved else rng.random() < human_accuracy
                    wrong += not final
                errors.append(wrong / len(test_cases))
                if n_wrong_reviewed:
                    bias.append(approve_wrong / n_wrong_reviewed)
                if n_right_reviewed:
                    unjust.append(reject_right / n_right_reviewed)
            escalated = [c for c, r in zip(test_cases, routes, strict=True) if r != "auto"]
            out[strategy][operator] = {
                "final_error": round(float(np.mean(errors)), 4),
                "final_error_std": round(float(np.std(errors)), 4),
                "operator_load": round(len(escalated) / len(test_cases), 4),
                "automation_bias_rate": round(float(np.mean(bias)), 4) if bias else None,
                "unjustified_rejection_rate": round(float(np.mean(unjust)), 4) if unjust else None,
                "unnecessary_escalation": round(
                    float(np.mean([bool(c["correct"]) for c in escalated])), 4
                )
                if escalated
                else None,
            }
    return out


def human_accuracy_sweep(
    test_cases: list[dict],
    *,
    tau_model: float,
    accuracies: tuple[float, ...] = (0.7, 0.8, 0.9),
    operator: str = "calibrated",
    n_sims: int = 200,
    seed: int = 0,
) -> dict:
    """Final error per strategy as the operator's own accuracy varies (sensitivity)."""
    sweep: dict[str, dict[str, float]] = {}
    for accuracy in accuracies:
        table = simulate(
            test_cases, tau_model=tau_model, human_accuracy=accuracy, n_sims=n_sims, seed=seed
        )
        sweep[f"{accuracy:.2f}"] = {
            strategy: table[strategy][operator]["final_error"] for strategy in table
        }
    return sweep


def report(
    val_cases: list[dict],
    test_cases: list[dict],
    error_target: float,
    *,
    human_accuracy: float = HUMAN_ACCURACY,
    n_sims: int = 200,
    seed: int = 0,
) -> dict:
    """The full operator-simulation block written into the M8 report."""
    tau_model = choose_model_threshold(val_cases, error_target)
    return {
        "assumptions": {
            "human_accuracy": human_accuracy,
            "approve_probability": {
                "rubber_stamper": 0.95,
                "skeptic": 0.60,
                "calibrated": "f",
            },
            "n_sims": n_sims,
            "note": "simulated operators (blueprint Section 13); not a user study",
        },
        "tau_model": None if not np.isfinite(tau_model) else round(tau_model, 4),
        "proposal_error_test": round(
            1.0 - float(np.mean([bool(c["correct"]) for c in test_cases])), 4
        )
        if test_cases
        else None,
        "table": simulate(
            test_cases,
            tau_model=tau_model,
            human_accuracy=human_accuracy,
            n_sims=n_sims,
            seed=seed,
        ),
        "human_accuracy_sweep": human_accuracy_sweep(
            test_cases, tau_model=tau_model, n_sims=n_sims, seed=seed
        ),
    }
