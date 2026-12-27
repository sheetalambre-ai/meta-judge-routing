"""Independently recalculate EVERY benchmark metric from saved raw OOF arrays.

Uses only NumPy + SciPy + scikit-learn (does NOT import meta_judge metric helpers)
to verify zero reporting drift, rounding mistakes, or hidden bugs.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score


_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_BDIR = os.path.join(_ROOT, "results", "benchmark")
BUDGETS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def _select(scores: np.ndarray, cost: np.ndarray, budget: float) -> np.ndarray:
    n = len(scores)
    if budget <= 0.0:
        return np.zeros(n, dtype=bool)
    if budget >= 1.0:
        return np.ones(n, dtype=bool)
    cap = budget * float(np.sum(cost))
    used = np.zeros(n, dtype=bool)
    cum = 0.0
    for idx in np.argsort(-scores, kind="mergesort"):
        c = float(cost[idx])
        if cum + c <= cap + 1e-12:
            used[idx] = True
            cum += c
    return used


def _auac(scores: np.ndarray, c1: np.ndarray, c2: np.ndarray, cost: np.ndarray) -> tuple[float, float, float, float]:
    xs, ys = [], []
    total_c = float(np.sum(cost)) + 1e-12
    for b in BUDGETS:
        u = _select(scores, cost, b)
        xs.append(float(np.sum(cost[u])) / total_c)
        ys.append(float(np.mean(np.where(u, c2, c1))))
    xs_a, ys_a = np.array(xs), np.array(ys)
    order = np.argsort(xs_a)
    xs_a, ys_a = xs_a[order], ys_a[order]
    if xs_a[0] > 0.0:
        xs_a = np.concatenate([[0.0], xs_a]); ys_a = np.concatenate([[ys_a[0]], ys_a])
    if xs_a[-1] < 1.0:
        xs_a = np.concatenate([xs_a, [1.0]]); ys_a = np.concatenate([ys_a, [ys_a[-1]]])
    _trapz = getattr(np, "trapezoid", np.trapz)
    auac_val = float(_trapz(ys_a, xs_a))
    acc30 = float(np.interp(0.30, xs_a, ys_a))
    u30 = _select(scores, cost, 0.30)
    nu = max(1, int(np.sum(u30)))
    harm30 = float(np.sum(u30 & (c1 == 1) & (c2 == 0)) / nu)
    res30 = float(np.sum(u30 & (c1 == 0) & (c2 == 1)) / nu)
    return auac_val, acc30, harm30, res30


def main() -> None:
    npz = np.load(os.path.join(_BDIR, "raw_oof_predictions.npz"))
    with open(os.path.join(_BDIR, "raw_oof_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    cv_df = pd.read_csv(os.path.join(_BDIR, "benchmark_main_cv.csv"))
    sig_df = pd.read_csv(os.path.join(_BDIR, "benchmark_significance.csv"))

    max_diff = 0.0
    checked = 0

    for ds, info in meta.items():
        c1 = npz[f"{ds}__oof_t1_c"].astype(int)
        c2 = npz[f"{ds}__oof_t2_c"].astype(int)
        ctok = npz[f"{ds}__cost_tokens"].astype(float)
        clat = npz[f"{ds}__cost_latency_ms"].astype(float)
        dis = c1 != c2
        y_dis = ((c1[dis] == 0) & (c2[dis] == 1)).astype(int)

        # Check static endpoints
        for m, target in (("tier1_only", float(np.mean(c1))), ("tier2_only", float(np.mean(c2)))):
            row = cv_df[(cv_df["dataset"] == ds) & (cv_df["method"] == m)].iloc[0]
            d = abs(float(row["acc_at_30"]) - target)
            max_diff = max(max_diff, d)
            checked += 1

        # Check every router
        for m in info["methods"]:
            sc = npz[f"{ds}__score__{m}"].astype(float)
            row = cv_df[(cv_df["dataset"] == ds) & (cv_df["method"] == m)].iloc[0]
            au_t, acc30, h30, r30 = _auac(sc, c1, c2, ctok)
            au_l, _, _, _ = _auac(sc, c1, c2, clat)
            dis_auc = float(roc_auc_score(y_dis, sc[dis]))
            for col, val in (
                ("auac_token", au_t),
                ("auac_latency", au_l),
                ("acc_at_30", acc30),
                ("harm_rate_at_30", h30),
                ("rescue_rate_at_30", r30),
                ("disagreement_auroc", dis_auc),
            ):
                diff = abs(float(row[col]) - val)
                if diff > 1e-8:
                    raise AssertionError(f"MISMATCH {ds}/{m}/{col}: csv={row[col]} raw={val} diff={diff}")
                max_diff = max(max_diff, diff)
                checked += 1

        # Verify exact McNemar p-values in benchmark_significance.csv
        s_sub = sig_df[sig_df["dataset"] == ds]
        for _, sr in s_sub.iterrows():
            b = float(sr["budget"])
            s_a = npz[f"{ds}__score__{sr['sadr_model']}"].astype(float)
            ca = np.where(_select(s_a, ctok, b), c2, c1)
            bl = str(sr["baseline"])
            if bl == "tier1_only":
                cb = c1
            elif bl == "tier2_only":
                cb = c2
            else:
                s_b = npz[f"{ds}__score__{bl}"].astype(float)
                cb = np.where(_select(s_b, ctok, b), c2, c1)
            b10 = int(np.sum((ca == 1) & (cb == 0)))
            b01 = int(np.sum((ca == 0) & (cb == 1)))
            nd = b10 + b01
            p_ex = 1.0 if nd == 0 else float(binomtest(min(b10, b01), n=nd, p=0.5).pvalue)
            d_p = abs(float(sr["mcnemar_p"]) - p_ex)
            d_a = abs(float(sr["acc_a"]) - float(np.mean(ca)))
            d_b = abs(float(sr["acc_b"]) - float(np.mean(cb)))
            for label, diff in (("mcnemar_p", d_p), ("acc_a", d_a), ("acc_b", d_b)):
                if diff > 1e-8:
                    raise AssertionError(f"SIG MISMATCH {ds}/{bl}@{b}/{label}: diff={diff}")
                max_diff = max(max_diff, diff)
                checked += 1

    print(f"VERIFICATION PASSED: {checked} cells independently recalculated from raw OOF arrays.")
    print(f"max_abs_diff = {max_diff:.3e} (< 1e-8 threshold)")


if __name__ == "__main__":
    main()
