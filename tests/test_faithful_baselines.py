"""Unit tests verifying mathematical faithfulness of 2023-2026 baselines & SADR beta."""

import numpy as np
import pytest

from meta_judge.calibration import SplitConformalDeferral, TrustOrEscalateCalibrator
from meta_judge.routers import (
    CascadeRoutingRouter,
    JitkrittumDiff01Router,
    JitkrittumDiffProbRouter,
    SADRGBDTRouter,
    SADRLinearRouter,
    SADRNeuralEnsembleRouter,
    compute_ternary_targets,
)


def _synthetic_deferral(n: int = 500, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    y = rng.integers(0, 2, size=n)
    # Tier-1 accurate for X[:, 0] < 0; Tier-2 accurate for X[:, 0] > 0 (specialist complementarity!)
    l1 = (2 * y - 1) * np.where(X[:, 0] < 0.0, 2.2, -0.5) + rng.normal(0, 0.8, size=n)
    l2 = (2 * y - 1) * np.where(X[:, 0] > 0.0, 2.2, -0.5) + rng.normal(0, 0.8, size=n)
    p1 = 1.0 / (1.0 + np.exp(-l1))
    p2 = 1.0 / (1.0 + np.exp(-l2))
    c1 = ((p1 >= 0.5).astype(int) == y).astype(int)
    c2 = ((p2 >= 0.5).astype(int) == y).astype(int)
    cost = rng.uniform(1.0, 3.0, size=n)
    return X, y, p1, p2, c1, c2, cost


def test_jitkrittum_diff01_ranks_rescue_above_harm():
    X, y, p1, p2, c1, c2, cost = _synthetic_deferral(500, seed=1)
    tr, te = slice(0, 350), slice(350, 500)
    for backbone in ("lgbm", "ridge"):
        r = JitkrittumDiff01Router(backbone=backbone, cost_aware=False, seed=0).fit(
            X[tr], c1[tr], c2[tr]
        )
        s = r.score(X[te])
        y_tern = compute_ternary_targets(c1[te], c2[te])
        assert np.all(np.isfinite(s))
        assert s[y_tern == 2].mean() > s[y_tern == 0].mean() + 0.3


def test_jitkrittum_diffprob_uses_continuous_probability_gap():
    rng = np.random.default_rng(7)
    n = 400
    X = rng.normal(size=(n, 4))
    y = np.ones(n, dtype=int)
    # All hard predictions are CORRECT (c1 == c2 == 1 -> Diff-01 target is identically 0!),
    # while continuous probability gap p2_y - p1_y varies strongly with X[:, 0]!
    p1 = np.clip(0.75 - 0.15 * np.tanh(X[:, 0]), 0.55, 0.95)
    p2 = np.clip(0.75 + 0.15 * np.tanh(X[:, 0]), 0.55, 0.95)
    c1 = np.ones(n, dtype=int)
    c2 = np.ones(n, dtype=int)

    r01 = JitkrittumDiff01Router(backbone="lgbm", cost_aware=False, seed=0).fit(X[:300], c1[:300], c2[:300])
    rpr = JitkrittumDiffProbRouter(cost_aware=False, seed=0).fit(
        X[:300], c1[:300], c2[:300],
        j1_prob_train=p1[:300], j2_prob_train=p2[:300], y_true_train=y[:300],
    )
    assert np.allclose(r01.score(X[300:]), 0.0)
    s_pr = rpr.score(X[300:])
    corr = np.corrcoef(s_pr, p2[300:] - p1[300:])[0, 1]
    assert corr > 0.7


def test_cascade_routing_independent_quality_estimators():
    X, y, p1, p2, c1, c2, cost = _synthetic_deferral(500, seed=2)
    tr, ca, te = slice(0, 300), slice(300, 400), slice(400, 500)
    cr = CascadeRoutingRouter(cost_aware=True, seed=0).fit(
        X[tr], c1[tr], c2[tr],
        X_cal=X[ca], j1_correct_cal=c1[ca], j2_correct_cal=c2[ca],
    )
    q1, q2 = cr.predict_quality_estimates(X[te])
    assert np.all((q1 >= 0.0) & (q1 <= 1.0))
    assert np.all((q2 >= 0.0) & (q2 <= 1.0))
    y_tern = compute_ternary_targets(c1[te], c2[te])
    assert (q2 - q1)[y_tern == 2].mean() > (q2 - q1)[y_tern == 0].mean() + 0.3

    # Verify predict_route consistency with q2 - q1 > lam * norm_cost
    route0 = cr.predict_route(X[te], cost_vec=cost[te], lam=0.0)
    assert np.array_equal(route0, (q2 - q1) > 0.0)


def test_trust_or_escalate_fixed_sequence_and_cascade():
    rng = np.random.default_rng(11)
    n_cal, n_test = 600, 600
    conf_cal = rng.uniform(0.5, 1.0, size=n_cal)
    # True error probability decreases linearly with confidence
    err_prob_cal = np.clip(0.55 - 0.55 * (conf_cal - 0.5) / 0.5, 0.01, 0.6)
    err_cal = (rng.random(n_cal) < err_prob_cal).astype(int)

    cal = TrustOrEscalateCalibrator(alpha=0.15, delta=0.05)
    lam, st = cal.calibrate_single(conf_cal, err_cal, n_stages=1)
    assert np.isfinite(lam)
    assert st["ucb_risk"] <= 0.15

    # Out-of-sample risk on calibrated test split should satisfy alpha target
    conf_te = rng.uniform(0.5, 1.0, size=n_test)
    err_prob_te = np.clip(0.55 - 0.55 * (conf_te - 0.5) / 0.5, 0.01, 0.6)
    err_te = (rng.random(n_test) < err_prob_te).astype(int)
    sel = conf_te >= lam
    assert np.sum(sel) > 20
    assert float(np.mean(err_te[sel])) <= 0.18

    # Fixed-sequence stopping check: construct non-monotone sequence where the top
    # statistically testable high-confidence bucket (n=35 >= n_min) fails alpha=0.10
    # immediately — must stop and NOT jump over to the lower 0.60 bucket!
    c_seq = np.array([0.96] * 35 + [0.60] * 150)
    e_seq = np.array([1] * 35 + [0] * 150)
    lam_stop, st_stop = TrustOrEscalateCalibrator(alpha=0.10, delta=0.05).calibrate_single(c_seq, e_seq)
    assert lam_stop == float("inf")
    assert st_stop["n_selected"] == 0

    # Two-stage cascade calibration (Algorithm 2)
    c2_cal = rng.uniform(0.7, 1.0, size=n_cal)
    e2_cal = (rng.random(n_cal) < 0.04).astype(int)
    thrs, st_list = TrustOrEscalateCalibrator(alpha=0.15, delta=0.05).calibrate_cascade(
        [conf_cal, c2_cal], [err_cal, e2_cal]
    )
    assert len(thrs) == 2 and st_list[1]["remaining_in"] <= n_cal
    chosen = TrustOrEscalateCalibrator(alpha=0.15, delta=0.05)
    chosen.thresholds = thrs
    dec = chosen.decide_cascade([conf_te, rng.uniform(0.7, 1.0, size=n_test)])
    assert set(np.unique(dec)).issubset({-1, 0, 1})


def test_split_conformal_marginal_coverage_guarantee():
    rng = np.random.default_rng(19)
    n_cal, n_te = 400, 1000
    y_cal = rng.integers(0, 2, size=n_cal)
    l_cal = (2 * y_cal - 1) * 1.4 + rng.normal(0, 1.0, size=n_cal)
    p_cal = 1.0 / (1.0 + np.exp(-l_cal))

    y_te = rng.integers(0, 2, size=n_te)
    l_te = (2 * y_te - 1) * 1.4 + rng.normal(0, 1.0, size=n_te)
    p_te = 1.0 / (1.0 + np.exp(-l_te))

    alpha = 0.1
    cp = SplitConformalDeferral(alpha=alpha).fit(p_cal, y_cal)
    sets = cp.prediction_sets(p_te)
    coverage = float(np.mean(sets[np.arange(n_te), y_te]))
    # Allow tiny finite-sample fluctuation (exact guarantee holds in expectation over splits)
    assert coverage >= 1.0 - alpha - 0.03


def test_sadr_beta_harm_aversion_monotonic_without_retraining():
    X, y, p1, p2, c1, c2, cost = _synthetic_deferral(500, seed=5)
    tr, ca, te = slice(0, 300), slice(300, 400), slice(400, 500)

    for router in (
        SADRLinearRouter(cost_aware=False, seed=0),
        SADRGBDTRouter(cost_aware=False, seed=0),
        SADRNeuralEnsembleRouter(n_members=3, epochs=30, cost_aware=False, seed=0),
    ):
        router.fit(
            X[tr], c1[tr], c2[tr],
            X_cal=X[ca], j1_correct_cal=c1[ca], j2_correct_cal=c2[ca],
        )
        # Increasing beta without retraining must monotonically shrink routed fraction at lam=0
        fracs = [float(np.mean(router.predict_route(X[te], lam=0.0, harm_weight=b))) for b in (0.5, 1.0, 2.0, 4.0)]
        assert fracs[0] >= fracs[1] >= fracs[2] >= fracs[3]
        assert fracs[0] > fracs[3]

        # Score strictly decreases (or stays equal if p_harm==0) as beta increases
        s_lo = router.score(X[te], harm_weight=0.5)
        s_hi = router.score(X[te], harm_weight=3.0)
        assert np.all(s_hi <= s_lo + 1e-12)
