import numpy as np
import pytest

from meta_judge.calibration import (
    RiskControlledBudgetCalibrator,
    SplitConformalDeferral,
    TemperatureScaler,
)
from meta_judge.metrics import binary_nll
from meta_judge.routers import (
    ConformalCascadeRouter,
    OneSidedGBDTRouter,
    SADRLinearRouter,
    SADRNeuralEnsembleRouter,
    SADRGBDTRouter,
    compute_ternary_targets,
)


def _make_synthetic_deferral_data(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    # Feature 0 drives rescue (positive) vs harm (negative)
    signal = X[:, 0]
    j1_c = np.ones(n, dtype=int)
    j2_c = np.ones(n, dtype=int)
    # High signal -> rescue (J1=0, J2=1); Low signal -> harm (J1=1, J2=0)
    rescue_mask = signal > 0.7
    harm_mask = signal < -0.7
    j1_c[rescue_mask] = 0
    j2_c[rescue_mask] = 1
    j1_c[harm_mask] = 1
    j2_c[harm_mask] = 0
    cost = rng.uniform(1.0, 3.0, size=n)
    return X, j1_c, j2_c, cost


def test_temperature_scaler_improves_overconfident_nll():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=500)
    # Overconfident logits (scale 5x too large)
    logits = (2 * y - 1) * 5.0 + rng.normal(0, 4.0, size=500)
    p_raw = 1.0 / (1.0 + np.exp(-logits))
    nll_raw = binary_nll(y, p_raw)

    ts = TemperatureScaler().fit(logits, y)
    p_cal = ts.transform(logits)
    assert ts.temperature > 1.0
    assert binary_nll(y, p_cal) <= nll_raw + 1e-6


def test_split_conformal_deferral_sets():
    rng = np.random.default_rng(7)
    y_cal = rng.integers(0, 2, size=200)
    # Realistic noisy calibration probabilities so both singleton and {0,1} sets exist
    p_cal = np.where(y_cal == 1, rng.uniform(0.55, 0.99, size=200), rng.uniform(0.01, 0.45, size=200))
    cp = SplitConformalDeferral(alpha=0.1).fit(p_cal, y_cal)

    # Clear confident sample should have singleton set (not deferred); ambiguous 0.5 deferred
    p_test = np.array([0.95, 0.5, 0.05])
    defer = cp.should_defer(p_test)
    assert bool(defer[0]) is False
    assert bool(defer[1]) is True
    assert bool(defer[2]) is False
    scores = cp.deferral_score(p_test)
    assert scores[1] > scores[0] and scores[1] > scores[2]


def test_clopper_pearson_ucb():
    rc = RiskControlledBudgetCalibrator(delta=0.05)
    assert rc.clopper_pearson_ucb(0, 100) < 0.05
    assert rc.clopper_pearson_ucb(50, 100) > 0.5


def test_sadr_routers_rank_rescue_above_tie_above_harm():
    X, c1, c2, cost = _make_synthetic_deferral_data(500, seed=1)
    y_tern = compute_ternary_targets(c1, c2)
    assert set(np.unique(y_tern)) == {0, 1, 2}

    tr, ca, te = slice(0, 300), slice(300, 400), slice(400, 500)
    for router in [
        SADRLinearRouter(cost_aware=False, seed=0),
        SADRGBDTRouter(cost_aware=False, seed=0),
        SADRNeuralEnsembleRouter(n_members=3, epochs=35, cost_aware=False, seed=0),
        OneSidedGBDTRouter(cost_aware=False, seed=0),
    ]:
        router.fit(
            X[tr], c1[tr], c2[tr],
            X_cal=X[ca], j1_correct_cal=c1[ca], j2_correct_cal=c2[ca],
        )
        s = router.score(X[te], cost_vec=cost[te])
        assert np.all(np.isfinite(s))
        y_te = compute_ternary_targets(c1[te], c2[te])
        # Rescue mean score must clearly exceed harm mean score
        assert s[y_te == 2].mean() > s[y_te == 0].mean() + 0.1

    # Verify cost normalization lowers score for higher-cost items with equal features
    # AND does NOT invert negative-advantage ordering (expensive harm < cheap harm!)
    lin = SADRLinearRouter(cost_aware=True, seed=0).fit(X[tr], c1[tr], c2[tr])
    x_pos = np.tile(np.array([[2.0, 0.0, 0.0, 0.0, 0.0, 0.0]]), (2, 1))
    s_pos = lin.score(x_pos, cost_vec=np.array([1.0, 4.0]))
    assert s_pos[0] > s_pos[1]
    x_neg = np.tile(np.array([[-2.0, 0.0, 0.0, 0.0, 0.0, 0.0]]), (2, 1))
    s_neg = lin.score(x_neg, cost_vec=np.array([1.0, 4.0]))
    assert s_neg[1] < s_neg[0], "Expensive harmful sample must rank LOWER than cheap harmful sample"
    # Threshold route at lam=0 must route rescue and reject harm
    assert bool(lin.predict_route(x_pos[:1], cost_vec=np.array([1.0]), lam=0.0)[0]) is True
    assert bool(lin.predict_route(x_neg[:1], cost_vec=np.array([1.0]), lam=0.0)[0]) is False

    # Degenerate single-class training fold must not crash
    lin_deg = SADRLinearRouter(cost_aware=True, seed=0).fit(X[:20], np.ones(20), np.ones(20))
    assert np.allclose(lin_deg.predict_advantage(X[:5]), 0.0)

    # Verify neural ensemble epistemic std is non-negative and finite
    ens = SADRNeuralEnsembleRouter(n_members=3, epochs=20, seed=0).fit(X[tr], c1[tr], c2[tr])
    probs, adv_mean, adv_std = ens.predict_ternary_probs_and_std(X[te])
    assert probs.shape == (100, 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(adv_std >= 0.0) and np.all(np.isfinite(adv_mean))


def test_conformal_cascade_router_interface():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(100, 3))
    p = rng.uniform(0, 1, size=100)
    y = (p > 0.5).astype(int)
    c1 = (y == y).astype(int)
    c2 = c1.copy()
    r = ConformalCascadeRouter(alpha=0.1).fit(
        X[:50], c1[:50], c2[:50], j1_prob_cal=p[50:], y_true_cal=y[50:]
    )
    s = r.score(X[:10], j1_prob=p[:10])
    assert s.shape == (10,) and np.all(np.isfinite(s))
