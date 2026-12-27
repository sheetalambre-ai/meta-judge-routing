"""Corrected paired statistical hypothesis tests.

Audit fixes applied:
- `mcnemar_test` uses `scipy.stats.binomtest` (overflow-safe for large `n`).
- `paired_bootstrap` uses a centered two-sided null distribution (`boot - obs`)
  with deterministic `np.random.default_rng(seed)` so p-values are symmetric
  under `(pred_a, pred_b)` swaps.
- Adds `paired_permutation_test` and `holm_bonferroni` family-wise correction.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest


def mcnemar_test(pred_a: np.ndarray, pred_b: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    """Exact two-sided McNemar test on paired binary predictions vs ground truth."""
    a_correct = np.asarray(pred_a) == np.asarray(gt)
    b_correct = np.asarray(pred_b) == np.asarray(gt)

    n01 = int(np.sum((~a_correct) & b_correct))
    n10 = int(np.sum(a_correct & (~b_correct)))
    n = n01 + n10
    if n == 0:
        return 0.0, 1.0

    stat = float(((abs(n01 - n10) - 1.0) ** 2) / n)
    p = float(binomtest(min(n01, n10), n=n, p=0.5, alternative="two-sided").pvalue)
    return stat, p


def paired_bootstrap(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    gt: np.ndarray,
    n_samples: int = 5000,
    seed: int = 42,
) -> Tuple[float, Tuple[float, float], float]:
    """Paired bootstrap accuracy difference with centered two-sided p-value."""
    a_corr = (np.asarray(pred_a) == np.asarray(gt)).astype(np.float64)
    b_corr = (np.asarray(pred_b) == np.asarray(gt)).astype(np.float64)
    d = a_corr - b_corr
    obs = float(np.mean(d))
    if np.allclose(d, 0.0):
        return 0.0, (0.0, 0.0), 1.0

    rng = np.random.default_rng(seed)
    n = len(d)
    idx = rng.integers(0, n, size=(n_samples, n))
    diffs = d[idx].mean(axis=1)

    ci = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
    null_diffs = diffs - obs
    p_val = float((np.sum(np.abs(null_diffs) >= abs(obs) - 1e-15) + 1.0) / (n_samples + 1.0))
    return obs, ci, min(1.0, p_val)


def paired_permutation_test(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    gt: np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip permutation test on correctness differences."""
    a_corr = (np.asarray(pred_a) == np.asarray(gt)).astype(np.float64)
    b_corr = (np.asarray(pred_b) == np.asarray(gt)).astype(np.float64)
    d = a_corr - b_corr
    obs = abs(float(np.mean(d)))
    if np.allclose(d, 0.0):
        return 1.0

    rng = np.random.default_rng(seed)
    n = len(d)
    exceed = 0
    done = 0
    chunk = 2000
    while done < n_perm:
        cur = min(chunk, n_perm - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(cur, n))
        perm_means = np.abs((signs * d).mean(axis=1))
        exceed += int(np.sum(perm_means >= obs - 1e-15))
        done += cur
    return min(1.0, float((exceed + 1.0) / (n_perm + 1.0)))


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni family-wise error correction."""
    m = len(p_values)
    if m == 0:
        return []
    pv = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(pv)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(pv[idx])
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()
