import numpy as np
import pytest

from meta_judge.metrics import (
    accuracy,
    brier_score,
    compute_auac,
    compute_normalized_auac,
    compute_oracle_curve,
    cost_at_target_accuracy,
    evaluate_routing_curve,
    exact_match,
    expected_calibration_error,
    normalize_answer,
    peak_hybrid_gain,
    token_f1,
)


def test_squad_normalization_and_qa_metrics():
    assert normalize_answer("The Eiffel Tower, Paris!") == "eiffel tower paris"
    assert exact_match("The United States.", "united states") == 1
    assert exact_match("Paris", "London") == 0
    assert token_f1("a quick brown fox", "quick brown fox") == pytest.approx(1.0)
    assert token_f1("cat", "dog") == pytest.approx(0.0)
    assert token_f1("big red apple", "red apple pie") == pytest.approx(2 * (2 / 3) * (2 / 3) / (4 / 3))


def test_ece_and_brier():
    y = np.array([0, 0, 1, 1])
    p_perfect = np.array([0.0, 0.0, 1.0, 1.0])
    assert brier_score(y, p_perfect) == pytest.approx(0.0)
    assert expected_calibration_error(y, p_perfect) == pytest.approx(0.0)

    p_bad = np.array([1.0, 1.0, 0.0, 0.0])
    assert brier_score(y, p_bad) == pytest.approx(1.0)
    assert expected_calibration_error(y, p_bad) == pytest.approx(1.0)


def test_routing_curve_rescue_harm_accounting():
    # Sample 0: rescue (J1=0, J2=1), Sample 1: harm (J1=1, J2=0), Samples 2-3: tie (both 1)
    c1 = np.array([0, 1, 1, 1])
    c2 = np.array([1, 0, 1, 1])
    scores = np.array([0.9, 0.1, 0.3, 0.2])  # Ideal ranking: rescue first, harm last
    rows = evaluate_routing_curve(scores, c1, c2, budgets=[0.0, 0.25, 0.5, 1.0])

    assert rows[0]["accuracy"] == pytest.approx(0.75)
    assert rows[1]["accuracy"] == pytest.approx(1.0)
    assert rows[1]["rescue_count"] == 1.0
    assert rows[1]["harm_count"] == 0.0
    assert rows[3]["accuracy"] == pytest.approx(0.75)
    assert rows[3]["harm_count"] == 1.0

    auac = compute_auac([r["norm_cost"] for r in rows], [r["accuracy"] for r in rows])
    assert auac > 0.85
    norm_auac = compute_normalized_auac([r["norm_cost"] for r in rows], [r["accuracy"] for r in rows], 0.75, 1.0)
    assert 0.5 < norm_auac <= 1.0
    assert cost_at_target_accuracy([r["norm_cost"] for r in rows], [r["accuracy"] for r in rows], 1.0) == pytest.approx(0.25)
    assert peak_hybrid_gain([r["accuracy"] for r in rows], 0.75, 0.75) == pytest.approx(0.25)


def test_oracle_curve_dominates_random():
    rng = np.random.default_rng(0)
    c1 = rng.integers(0, 2, size=100)
    c2 = rng.integers(0, 2, size=100)
    budgets = np.linspace(0, 1, 11)
    oracle_rows = compute_oracle_curve(c1, c2, budgets)
    rand_rows = evaluate_routing_curve(rng.random(100), c1, c2, budgets)
    assert compute_auac([r["norm_cost"] for r in oracle_rows], [r["accuracy"] for r in oracle_rows]) > compute_auac(
        [r["norm_cost"] for r in rand_rows], [r["accuracy"] for r in rand_rows]
    )
    assert accuracy(c1, c1) == 1.0
