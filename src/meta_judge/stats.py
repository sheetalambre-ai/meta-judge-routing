"""Rigorous paired statistical hypothesis tests for judge routing evaluation."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon


def mcnemar_exact_test(
    correct_a: np.ndarray, correct_b: np.ndarray
) -> Dict[str, float]:
    """Exact two-sided McNemar test on paired binary correctness arrays."""
    a = np.asarray(correct_a, dtype=int)
    b = np.asarray(correct_b, dtype=int)
    if len(a) != len(b):
        raise ValueError("Arrays must have equal length.")
    b10 = int(np.sum((a == 1) & (b == 0)))  # A right, B wrong
    b01 = int(np.sum((a == 0) & (b == 1)))  # A wrong, B right
    n_disc = b10 + b01
    if n_disc == 0:
        pval = 1.0
        chi2_cc = 0.0
    else:
        pval = float(binomtest(min(b10, b01), n=n_disc, p=0.5, alternative="two-sided").pvalue)
        chi2_cc = float(((abs(b10 - b01) - 1.0) ** 2) / n_disc)
    return {
        "n_a_wins": float(b10),
        "n_b_wins": float(b01),
        "n_discordant": float(n_disc),
        "chi2_cc": chi2_cc,
        "p_value": pval,
        "diff": float(np.mean(a) - np.mean(b)),
    }


def paired_bootstrap_ci(
    values_a: np.ndarray,
    values_b: np.ndarray,
    n_boot: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap difference (mean(A) - mean(B)) with percentile CI and centered p-value.

    The two-sided p-value is computed by centering bootstrap differences around 0
    (testing H0: E[A - B] = 0), avoiding the invalid one-sided shortcut of counting
    uncentered diffs <= 0.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError("Arrays must have equal length.")
    n = len(a)
    d = a - b
    obs = float(np.mean(d))
    if np.allclose(d, 0.0):
        return {
            "diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(boot_means, alpha))
    hi = float(np.quantile(boot_means, 1.0 - alpha))

    # Centered bootstrap null distribution
    null_means = boot_means - obs
    pval = float((np.sum(np.abs(null_means) >= abs(obs) - 1e-15) + 1.0) / (n_boot + 1.0))
    return {
        "diff": obs,
        "ci_low": lo,
        "ci_high": hi,
        "p_value": min(1.0, pval),
    }


def paired_permutation_test(
    values_a: np.ndarray,
    values_b: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Exact-style two-sided paired sign-flip permutation test on (A - B)."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError("Arrays must have equal length.")
    d = a - b
    obs = abs(float(np.mean(d)))
    if np.allclose(d, 0.0):
        return {"diff": float(np.mean(d)), "p_value": 1.0}

    rng = np.random.default_rng(seed)
    n = len(d)
    # Vectorized sign flips in chunks to keep memory tiny
    chunk = 2000
    exceed = 0
    done = 0
    while done < n_perm:
        cur = min(chunk, n_perm - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(cur, n))
        perm_means = np.abs((signs * d).mean(axis=1))
        exceed += int(np.sum(perm_means >= obs - 1e-15))
        done += cur
    pval = float((exceed + 1.0) / (n_perm + 1.0))
    return {"diff": float(np.mean(d)), "p_value": min(1.0, pval)}


def wilcoxon_paired_test(
    values_a: Sequence[float], values_b: Sequence[float]
) -> Dict[str, float]:
    """Two-sided Wilcoxon signed-rank test (e.g., across CV folds)."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    d = a - b
    if np.allclose(d, 0.0):
        return {"stat": 0.0, "p_value": 1.0, "diff_mean": 0.0}
    res = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    return {
        "stat": float(res.statistic),
        "p_value": float(res.pvalue),
        "diff_mean": float(np.mean(d)),
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    m = len(p_values)
    if m == 0:
        return []
    pv = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(pv)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pv[idx]
        running_max = max(running_max, float(val))
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()


def compare_methods_paired(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    n_boot: int = 10000,
    n_perm: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Run McNemar, paired bootstrap, and permutation tests together."""
    mc = mcnemar_exact_test(correct_a, correct_b)
    bs = paired_bootstrap_ci(correct_a, correct_b, n_boot=n_boot, seed=seed)
    pm = paired_permutation_test(correct_a, correct_b, n_perm=n_perm, seed=seed)
    return {
        "acc_a": float(np.mean(correct_a)),
        "acc_b": float(np.mean(correct_b)),
        "diff": bs["diff"],
        "ci_low": bs["ci_low"],
        "ci_high": bs["ci_high"],
        "mcnemar_p": mc["p_value"],
        "bootstrap_p": bs["p_value"],
        "permutation_p": pm["p_value"],
        "n_a_wins": mc["n_a_wins"],
        "n_b_wins": mc["n_b_wins"],
    }
