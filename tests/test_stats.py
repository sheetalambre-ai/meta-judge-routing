import numpy as np
import pytest

from meta_judge.stats import (
    compare_methods_paired,
    holm_bonferroni,
    mcnemar_exact_test,
    paired_bootstrap_ci,
    paired_permutation_test,
    wilcoxon_paired_test,
)


def test_mcnemar_identical_and_asymmetric():
    a = np.array([1, 0, 1, 1, 0, 1])
    res_same = mcnemar_exact_test(a, a)
    assert res_same["p_value"] == pytest.approx(1.0)
    assert res_same["n_discordant"] == 0.0

    x = np.ones(30, dtype=int)
    y = np.zeros(30, dtype=int)
    res_diff = mcnemar_exact_test(x, y)
    assert res_diff["p_value"] < 1e-6
    assert res_diff["diff"] == pytest.approx(1.0)


def test_bootstrap_and_permutation_symmetry():
    a = np.array([1, 1, 1, 0, 1, 0] * 10, dtype=float)
    b = np.array([0, 1, 0, 0, 1, 0] * 10, dtype=float)
    assert paired_bootstrap_ci(a, a, n_boot=500)["p_value"] == pytest.approx(1.0)
    assert paired_permutation_test(a, a, n_perm=500)["p_value"] == pytest.approx(1.0)

    bs1 = paired_bootstrap_ci(a, b, n_boot=2000, seed=1)
    bs2 = paired_bootstrap_ci(b, a, n_boot=2000, seed=1)
    assert bs1["diff"] == pytest.approx(-bs2["diff"])
    assert bs1["ci_low"] == pytest.approx(-bs2["ci_high"])
    assert bs1["p_value"] == pytest.approx(bs2["p_value"])

    pm1 = paired_permutation_test(a, b, n_perm=2000, seed=1)
    pm2 = paired_permutation_test(b, a, n_perm=2000, seed=1)
    assert pm1["p_value"] == pytest.approx(pm2["p_value"])


def test_holm_bonferroni_and_compare():
    adj = holm_bonferroni([0.005, 0.02, 0.04, 0.2])
    assert adj[0] == pytest.approx(0.02)
    assert adj[1] == pytest.approx(0.06)
    assert adj[2] == pytest.approx(0.08)
    assert adj[3] == pytest.approx(0.2)

    a = np.array([1] * 40 + [0] * 10)
    b = np.array([1] * 25 + [0] * 25)
    out = compare_methods_paired(a, b, n_boot=1000, n_perm=1000, seed=0)
    assert out["mcnemar_p"] < 0.001
    assert out["bootstrap_p"] < 0.01
    assert out["permutation_p"] < 0.01
    assert wilcoxon_paired_test([0.1, 0.2, 0.3], [0.1, 0.2, 0.3])["p_value"] == pytest.approx(1.0)
