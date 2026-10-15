"""Simulated operators and routing strategies (blueprint Section 13)."""

from __future__ import annotations

import math

import pytest

from energymind import simulate_hil


def _cases(n_right: int, n_wrong: int, *, tier: int = 2, f_right=0.9, f_wrong=0.3) -> list[dict]:
    right = [
        {"f": f_right, "model_conf": 0.9, "correct": True, "tier": tier} for _ in range(n_right)
    ]
    wrong = [
        {"f": f_wrong, "model_conf": 0.95, "correct": False, "tier": tier} for _ in range(n_wrong)
    ]
    return right + wrong


def test_always_auto_error_is_the_proposal_error_and_load_zero():
    table = simulate_hil.simulate(_cases(8, 2), tau_model=0.5, n_sims=20)
    for operator in simulate_hil.OPERATORS:
        row = table["always_auto"][operator]
        assert row["final_error"] == pytest.approx(0.2)
        assert row["operator_load"] == 0.0


def test_rubber_stamper_shows_automation_bias_and_skeptic_unjustified_rejection():
    table = simulate_hil.simulate(_cases(50, 50), tau_model=math.inf, n_sims=50, seed=1)
    reviewed = table["model_threshold"]  # tau = inf -> everything goes to approval
    assert reviewed["rubber_stamper"]["automation_bias_rate"] > 0.9
    assert reviewed["skeptic"]["unjustified_rejection_rate"] == pytest.approx(0.4, abs=0.05)
    # the calibrated operator approves wrong (low-f) proposals far less often
    assert (
        reviewed["calibrated"]["automation_bias_rate"]
        < reviewed["rubber_stamper"]["automation_bias_rate"]
    )


def test_all_human_error_follows_human_accuracy():
    table = simulate_hil.simulate(_cases(10, 0), tau_model=0.5, human_accuracy=0.7, n_sims=400)
    assert table["all_human"]["calibrated"]["final_error"] == pytest.approx(0.3, abs=0.03)
    assert table["all_human"]["calibrated"]["operator_load"] == 1.0


def test_tiered_routing_uses_the_tiers():
    cases = _cases(5, 0, tier=1) + _cases(0, 5, tier=3)
    table = simulate_hil.simulate(cases, tau_model=0.5, human_accuracy=1.0, n_sims=10)
    row = table["tiered_f"]["calibrated"]
    assert row["operator_load"] == 0.5
    assert row["final_error"] == 0.0  # tier 1 right, tier 3 fixed by a perfect human


def test_model_threshold_is_chosen_on_validation_for_the_error_target():
    val = [
        {"model_conf": 0.99, "correct": True},
        {"model_conf": 0.95, "correct": True},
        {"model_conf": 0.80, "correct": False},
    ]
    assert simulate_hil.choose_model_threshold(val, error_target=0.02) == 0.95
    assert math.isinf(simulate_hil.choose_model_threshold(val[2:], error_target=0.02))


def test_report_carries_assumptions_and_sweep():
    cases = _cases(6, 4)
    report = simulate_hil.report(cases, cases, 0.02, n_sims=10)
    assert report["assumptions"]["human_accuracy"] == simulate_hil.HUMAN_ACCURACY
    assert set(report["table"]) == set(simulate_hil.STRATEGIES)
    assert set(report["human_accuracy_sweep"]) == {"0.70", "0.80", "0.90"}
    assert report["proposal_error_test"] == pytest.approx(0.4)
