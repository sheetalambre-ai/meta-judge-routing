"""Complete, reproducible, single-threaded SADR benchmark suite on real cached data.

Fixes Windows OpenMP thread contention by setting single-thread BLAS/OMP/Torch caps
BEFORE importing NumPy, LightGBM, or PyTorch. Writes ALL outputs strictly under
`results/benchmark/` (never overwrites historical root artifacts).
"""

from __future__ import annotations

import os

# Must run BEFORE importing numpy / scipy / torch / lightgbm
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

import json
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

torch.set_num_threads(1)

from meta_judge.calibration import (
    OptimalThresholdCalibrator,
    TemperatureScaler,
    TrustOrEscalateCalibrator,
)
from meta_judge.data import make_group_kfold_splits
from meta_judge.features import ALL_FEATURE_GROUPS, select_feature_columns
from meta_judge.metrics import (
    auroc,
    compute_auac,
    evaluate_routing_curve,
    expected_calibration_error,
    select_top_budget,
)
from meta_judge.pipeline import (
    BUDGETS,
    ExtractedDataset,
    _binary_logits_from_out,
    build_default_routers,
    compute_single_judge_audit,
    load_extracted_dataset,
    run_ablation_suite,
    run_oof_benchmark,
    run_significance_suite,
)
from meta_judge.plotting import (
    plot_ablations,
    plot_calibration_and_audit,
    plot_ood_transfer_heatmap,
    plot_pareto_frontiers,
    plot_signed_advantage_mechanism,
)
from meta_judge.routers import (
    CalibratedConfidenceRouter,
    CascadeRoutingRouter,
    ConformalCascadeRouter,
    JitkrittumDiff01Router,
    JitkrittumDiffProbRouter,
    OneSidedGBDTRouter,
    OneSidedRFRouter,
    SADRGBDTRouter,
    SADRLinearRouter,
    SADRNeuralEnsembleRouter,
)
from meta_judge.stats import holm_bonferroni


def verify_dataset_integrity(ds: ExtractedDataset) -> None:
    assert np.all(np.isfinite(ds.X_full)), f"{ds.name}: non-finite X_full"
    assert np.all(np.isfinite(ds.cost_tokens)) and np.all(ds.cost_tokens > 0)
    assert np.all(np.isfinite(ds.cost_latency_ms)) and np.all(ds.cost_latency_ms > 0)
    p1 = np.array([o.prob_positive for o in ds.nli_outs])
    p2 = np.array([o.prob_positive for o in ds.tier2_outs])
    assert np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))
    auc1, auc2 = auroc(ds.y_true, p1), auroc(ds.y_true, p2)
    print(f"  [gate] {ds.name}: n={len(ds.y_true)} pos={ds.y_true.mean():.3f} | T1_AUROC={auc1:.4f} T2_AUROC={auc2:.4f}", flush=True)
    if auc1 <= 0.50 or auc2 <= 0.50:
        raise RuntimeError(f"Polarity check failed on {ds.name}: T1={auc1:.3f}, T2={auc2:.3f}")


def save_raw_oof_bundle(
    oof_bundles: Dict[str, Dict[str, Any]],
    out_dir: str,
) -> None:
    """Persist raw OOF arrays + scores so every metric can be independently recalculated."""
    npz_dict: Dict[str, np.ndarray] = {}
    meta: Dict[str, Any] = {}
    for key, b in oof_bundles.items():
        ds = key.split(":", 1)[1]
        for field in (
            "y_true", "t1_raw", "t2_raw", "oof_t1_pred", "oof_t2_pred",
            "oof_t1_c", "oof_t2_c", "oof_t1_p", "oof_t2_p",
            "cost_tokens", "cost_latency_ms", "tier1_latency_ms",
        ):
            npz_dict[f"{ds}__{field}"] = np.asarray(b[field])
        methods = sorted(b["oof_scores"].keys())
        for m in methods:
            npz_dict[f"{ds}__score__{m}"] = np.asarray(b["oof_scores"][m], dtype=np.float64)
        meta[ds] = {"n": int(len(b["y_true"])), "methods": methods}

    np.savez_compressed(os.path.join(out_dir, "raw_oof_predictions.npz"), **npz_dict)
    with open(os.path.join(out_dir, "raw_oof_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def run_auac_bootstrap_ci(
    summary_df: pd.DataFrame,
    oof_bundles: Dict[str, Dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Paired bootstrap 95% CI and centered two-sided p-value directly on Delta-AUAC."""
    rows: List[Dict[str, Any]] = []
    sadr_cands = ["sadr_linear", "sadr_gbdt", "sadr_neural_ens"]
    baselines = [
        "calibrated_confidence", "conformal_cascade", "legacy_rf_onesided",
        "onesided_gbdt", "jitkrittum_diff01", "jitkrittum_diffprob", "cascade_routing",
    ]
    rng = np.random.default_rng(seed)

    for key, b in oof_bundles.items():
        ds = key.split(":", 1)[1]
        sub = summary_df[summary_df["dataset"] == ds]
        best_sadr = str(sub[sub["method"].isin(sadr_cands)].sort_values("auac_token", ascending=False).iloc[0]["method"])
        c1 = b["oof_t1_c"]
        c2 = b["oof_t2_c"]
        cost = b["cost_tokens"]
        s_a = b["oof_scores"][best_sadr]
        n = len(c1)

        def auac_from_idx(scores: np.ndarray, idx: np.ndarray) -> float:
            crv = evaluate_routing_curve(scores[idx], c1[idx], c2[idx], BUDGETS, cost_vec=cost[idx])
            return compute_auac([r["norm_cost"] for r in crv], [r["accuracy"] for r in crv])

        full_idx = np.arange(n)
        auac_a_obs = auac_from_idx(s_a, full_idx)
        boot_idxs = [rng.integers(0, n, size=n) for _ in range(n_boot)]
        auac_a_boot = np.array([auac_from_idx(s_a, idx) for idx in boot_idxs])

        raw_ps = []
        tmp_rows = []
        for bl in baselines:
            s_b = b["oof_scores"][bl]
            auac_b_obs = auac_from_idx(s_b, full_idx)
            auac_b_boot = np.array([auac_from_idx(s_b, idx) for idx in boot_idxs])
            obs_diff = auac_a_obs - auac_b_obs
            diffs = auac_a_boot - auac_b_boot
            ci_lo = float(np.quantile(diffs, 0.025))
            ci_hi = float(np.quantile(diffs, 0.975))
            null_d = diffs - obs_diff
            p_val = float((np.sum(np.abs(null_d) >= abs(obs_diff) - 1e-15) + 1.0) / (n_boot + 1.0))
            raw_ps.append(min(1.0, p_val))
            tmp_rows.append({
                "dataset": ds,
                "sadr_model": best_sadr,
                "baseline": bl,
                "auac_sadr": auac_a_obs,
                "auac_baseline": auac_b_obs,
                "delta_auac": obs_diff,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "p_value": min(1.0, p_val),
            })
        for tr, adj in zip(tmp_rows, holm_bonferroni(raw_ps)):
            tr["p_value_holm"] = adj
            rows.append(tr)
    return pd.DataFrame(rows)


def run_multiseed_all(
    datasets: Sequence[ExtractedDataset],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
) -> pd.DataFrame:
    keep = {
        "calibrated_confidence", "conformal_cascade", "legacy_rf_onesided",
        "onesided_gbdt", "jitkrittum_diff01", "jitkrittum_diffprob",
        "cascade_routing", "sadr_linear", "sadr_gbdt", "sadr_neural_ens",
    }
    rows: List[Dict[str, Any]] = []
    for ds in datasets:
        print(f"  Multi-seed (5 seeds) :: {ds.name}", flush=True)
        agg: Dict[str, List[Dict[str, float]]] = {}
        for s in seeds:
            routers = [x for x in build_default_routers(seed=s) if x[0] in keep]
            df_s, _, _ = run_oof_benchmark(ds, routers=routers, n_splits=5, cal_frac=0.25, seed=s)
            for _, r in df_s.iterrows():
                if r["method"] in keep:
                    agg.setdefault(r["method"], []).append({
                        "auac_token": float(r["auac_token"]),
                        "auac_latency": float(r["auac_latency"]),
                        "acc_at_30": float(r["acc_at_30"]),
                        "harm_rate_at_30": float(r["harm_rate_at_30"]),
                        "disagreement_auroc": float(r["disagreement_auroc"]),
                        "peak_gain": float(r["peak_gain"]),
                    })
        for m, vals in agg.items():
            rows.append({
                "dataset": ds.name, "method": m, "n_seeds": len(seeds),
                "auac_tok_mean": float(np.mean([v["auac_token"] for v in vals])),
                "auac_tok_std": float(np.std([v["auac_token"] for v in vals])),
                "auac_lat_mean": float(np.mean([v["auac_latency"] for v in vals])),
                "auac_lat_std": float(np.std([v["auac_latency"] for v in vals])),
                "acc30_mean": float(np.mean([v["acc_at_30"] for v in vals])),
                "acc30_std": float(np.std([v["acc_at_30"] for v in vals])),
                "harm30_mean": float(np.mean([v["harm_rate_at_30"] for v in vals])),
                "harm30_std": float(np.std([v["harm_rate_at_30"] for v in vals])),
                "dis_auroc_mean": float(np.mean([v["disagreement_auroc"] for v in vals])),
                "dis_auroc_std": float(np.std([v["disagreement_auroc"] for v in vals])),
                "peak_gain_mean": float(np.mean([v["peak_gain"] for v in vals])),
            })
    return pd.DataFrame(rows)


def run_trust_or_escalate_eval(datasets: Sequence[ExtractedDataset], seed: int = 42) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for ds in datasets:
        y = ds.y_true
        t1_l = np.array([_binary_logits_from_out(o) for o in ds.nli_outs])
        t2_l = np.array([_binary_logits_from_out(o) for o in ds.tier2_outs])
        folds = make_group_kfold_splits(ds.samples, n_splits=5, cal_frac=0.25, seed=seed)
        for alpha in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
            acc_t1: List[int] = []
            acc_t2: List[int] = []
            all_corr: List[int] = []
            abstained = total = t2_used = 0
            for f in folds:
                cal_fit = np.concatenate([f["train"], f["cal"]])
                te = f["test"]
                ts1 = TemperatureScaler().fit(t1_l[cal_fit], y[cal_fit])
                ts2 = TemperatureScaler().fit(t2_l[cal_fit], y[cal_fit])
                p1_c, p1_t = ts1.transform(t1_l[cal_fit]), ts1.transform(t1_l[te])
                p2_c, p2_t = ts2.transform(t2_l[cal_fit]), ts2.transform(t2_l[te])
                e1_c = ((p1_c >= 0.5).astype(int) != y[cal_fit]).astype(int)
                e2_c = ((p2_c >= 0.5).astype(int) != y[cal_fit]).astype(int)
                e1_t = ((p1_t >= 0.5).astype(int) != y[te]).astype(int)
                e2_t = ((p2_t >= 0.5).astype(int) != y[te]).astype(int)

                toe = TrustOrEscalateCalibrator(alpha=alpha, delta=0.05)
                toe.calibrate_cascade(
                    [np.maximum(p1_c, 1 - p1_c), np.maximum(p2_c, 1 - p2_c)],
                    [e1_c, e2_c],
                )
                dec = toe.decide_cascade([np.maximum(p1_t, 1 - p1_t), np.maximum(p2_t, 1 - p2_t)])
                for i, di in enumerate(dec):
                    total += 1
                    if di == 0:
                        acc_t1.append(1 - int(e1_t[i]))
                        all_corr.append(1 - int(e1_t[i]))
                    elif di == 1:
                        acc_t2.append(1 - int(e2_t[i]))
                        all_corr.append(1 - int(e2_t[i]))
                        t2_used += 1
                    else:
                        abstained += 1
                        all_corr.append(1 - int(e2_t[i]))
                        t2_used += 1
            sel = acc_t1 + acc_t2
            risk = (1.0 - float(np.mean(sel))) if sel else float("nan")
            rows.append({
                "dataset": ds.name, "alpha_target_risk": alpha,
                "coverage": len(sel) / total,
                "t1_accept_frac": len(acc_t1) / total,
                "t2_accept_frac": len(acc_t2) / total,
                "abstain_frac": abstained / total,
                "t2_call_rate": t2_used / total,
                "emp_selective_risk": risk,
                "risk_satisfied": bool(risk <= alpha) if sel else True,
                "fallback_full_acc": float(np.mean(all_corr)),
            })
    return pd.DataFrame(rows)


def run_beta_asymmetry_eval(datasets: Sequence[ExtractedDataset], seed: int = 42) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    betas = (0.5, 1.0, 1.5, 2.0, 3.0)
    for ds in datasets:
        y = ds.y_true
        t1_l = np.array([_binary_logits_from_out(o) for o in ds.nli_outs])
        t2_l = np.array([_binary_logits_from_out(o) for o in ds.tier2_outs])
        X_sub, _ = select_feature_columns(ds.X_full, ds.feature_cols, ALL_FEATURE_GROUPS)
        folds = make_group_kfold_splits(ds.samples, n_splits=5, cal_frac=0.25, seed=seed)
        for m_name, factory in (
            ("sadr_linear", lambda: SADRLinearRouter(cost_aware=True, seed=seed)),
            ("sadr_gbdt", lambda: SADRGBDTRouter(cost_aware=True, seed=seed)),
            ("sadr_neural_ens", lambda: SADRNeuralEnsembleRouter(n_members=5, epochs=80, cost_aware=True, seed=seed)),
        ):
            agg = {b: {"used": [], "res": [], "hrm": [], "c1": [], "c2": []} for b in betas}
            for f in folds:
                tr, ca, te = f["train"], f["cal"], f["test"]
                ts1 = TemperatureScaler().fit(t1_l[ca], y[ca])
                th1 = OptimalThresholdCalibrator("balanced_accuracy").fit(ts1.transform(t1_l[ca]), y[ca])
                ts2 = TemperatureScaler().fit(t2_l[ca], y[ca])
                th2 = OptimalThresholdCalibrator("balanced_accuracy").fit(ts2.transform(t2_l[ca]), y[ca])
                c1_tr = (th1.predict(ts1.transform(t1_l[tr])) == y[tr]).astype(int)
                c1_ca = (th1.predict(ts1.transform(t1_l[ca])) == y[ca]).astype(int)
                c1_te = (th1.predict(ts1.transform(t1_l[te])) == y[te]).astype(int)
                c2_tr = (th2.predict(ts2.transform(t2_l[tr])) == y[tr]).astype(int)
                c2_ca = (th2.predict(ts2.transform(t2_l[ca])) == y[ca]).astype(int)
                c2_te = (th2.predict(ts2.transform(t2_l[te])) == y[te]).astype(int)
                router = factory().fit(
                    X_sub[tr], c1_tr, c2_tr,
                    X_cal=X_sub[ca], j1_correct_cal=c1_ca, j2_correct_cal=c2_ca,
                )
                for b in betas:
                    u = router.predict_route(X_sub[te], cost_vec=ds.cost_tokens[te], lam=0.0, harm_weight=b)
                    agg[b]["used"].extend(u.astype(int).tolist())
                    agg[b]["res"].extend((u & (c1_te == 0) & (c2_te == 1)).astype(int).tolist())
                    agg[b]["hrm"].extend((u & (c1_te == 1) & (c2_te == 0)).astype(int).tolist())
                    agg[b]["c1"].extend(c1_te.tolist())
                    agg[b]["c2"].extend(c2_te.tolist())
            for b in betas:
                u = np.array(agg[b]["used"], dtype=bool)
                r = np.array(agg[b]["res"], dtype=int)
                h = np.array(agg[b]["hrm"], dtype=int)
                c1 = np.array(agg[b]["c1"], dtype=int)
                c2 = np.array(agg[b]["c2"], dtype=int)
                nu = int(np.sum(u))
                rows.append({
                    "dataset": ds.name, "model": m_name, "beta_harm_weight": b,
                    "routed_frac": float(np.mean(u)), "n_routed": nu,
                    "rescue_count": int(np.sum(r)), "harm_count": int(np.sum(h)),
                    "net_rescue": int(np.sum(r) - np.sum(h)),
                    "harm_rate_routed": float(np.sum(h) / nu) if nu > 0 else 0.0,
                    "accuracy": float(np.mean(np.where(u, c2, c1))),
                    "acc_j1": float(np.mean(c1)),
                })
    return pd.DataFrame(rows)


def run_ood_with_shift_diagnostics(
    datasets_by_name: Dict[str, ExtractedDataset],
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Zero-shot 6-pair OOD transfer + ECE shift & epistemic sigma_Delta correlation."""
    rows: List[Dict[str, Any]] = []
    shift_rows: List[Dict[str, Any]] = []
    routers = [
        ("calibrated_confidence", ALL_FEATURE_GROUPS, lambda: CalibratedConfidenceRouter()),
        ("conformal_cascade", ALL_FEATURE_GROUPS, lambda: ConformalCascadeRouter(alpha=0.1)),
        ("legacy_rf_onesided", ("legacy_4",), lambda: OneSidedRFRouter(seed=seed)),
        ("onesided_gbdt", ALL_FEATURE_GROUPS, lambda: OneSidedGBDTRouter(cost_aware=True, seed=seed)),
        ("jitkrittum_diff01", ALL_FEATURE_GROUPS, lambda: JitkrittumDiff01Router(backbone="lgbm", cost_aware=True, seed=seed)),
        ("jitkrittum_diffprob", ALL_FEATURE_GROUPS, lambda: JitkrittumDiffProbRouter(cost_aware=True, seed=seed)),
        ("cascade_routing", ALL_FEATURE_GROUPS, lambda: CascadeRoutingRouter(cost_aware=True, seed=seed)),
        ("sadr_linear", ALL_FEATURE_GROUPS, lambda: SADRLinearRouter(c=0.5, cost_aware=True, seed=seed)),
        ("sadr_gbdt", ALL_FEATURE_GROUPS, lambda: SADRGBDTRouter(cost_aware=True, seed=seed)),
        ("sadr_neural_ens_g-0.5", ALL_FEATURE_GROUPS, lambda: SADRNeuralEnsembleRouter(n_members=5, epistemic_gamma=-0.5, cost_aware=True, seed=seed)),
        ("sadr_neural_ens_g0", ALL_FEATURE_GROUPS, lambda: SADRNeuralEnsembleRouter(n_members=5, epistemic_gamma=0.0, cost_aware=True, seed=seed)),
        ("sadr_neural_ens_g+0.5", ALL_FEATURE_GROUPS, lambda: SADRNeuralEnsembleRouter(n_members=5, epistemic_gamma=0.5, cost_aware=True, seed=seed)),
    ]

    for src_name, src in datasets_by_name.items():
        f0 = make_group_kfold_splits(src.samples, n_splits=4, cal_frac=0.25, seed=seed)[0]
        tr_idx = np.concatenate([f0["train"], f0["cal"]])
        cal_idx = f0["test"]

        t1_l_s = np.array([_binary_logits_from_out(o) for o in src.nli_outs])
        t1_raw_s = np.array([o.prob_positive for o in src.nli_outs])
        t2_raw_s = np.array([o.prob_positive for o in src.tier2_outs])
        t2_l_s = np.array([_binary_logits_from_out(o) for o in src.tier2_outs])

        ts1 = TemperatureScaler().fit(t1_l_s[cal_idx], src.y_true[cal_idx])
        th1 = OptimalThresholdCalibrator("balanced_accuracy").fit(ts1.transform(t1_l_s[cal_idx]), src.y_true[cal_idx])
        ts2 = TemperatureScaler().fit(t2_l_s[cal_idx], src.y_true[cal_idx])
        th2 = OptimalThresholdCalibrator("balanced_accuracy").fit(ts2.transform(t2_l_s[cal_idx]), src.y_true[cal_idx])

        p1_tr, p1_ca = ts1.transform(t1_l_s[tr_idx]), ts1.transform(t1_l_s[cal_idx])
        c1_tr = (th1.predict(p1_tr) == src.y_true[tr_idx]).astype(int)
        c1_ca = (th1.predict(p1_ca) == src.y_true[cal_idx]).astype(int)
        c2_tr = (th2.predict(ts2.transform(t2_l_s[tr_idx])) == src.y_true[tr_idx]).astype(int)
        c2_ca = (th2.predict(ts2.transform(t2_l_s[cal_idx])) == src.y_true[cal_idx]).astype(int)

        id_ece1 = expected_calibration_error(src.y_true[cal_idx], p1_ca)
        id_ece2 = expected_calibration_error(src.y_true[cal_idx], ts2.transform(t2_l_s[cal_idx]))

        fitted = []
        for r_name, groups, factory in routers:
            X_s, _ = select_feature_columns(src.X_full, src.feature_cols, groups)
            router = factory().fit(
                X_s[tr_idx], c1_tr, c2_tr,
                j1_prob_train=t1_raw_s[tr_idx], j2_prob_train=t2_raw_s[tr_idx],
                y_true_train=src.y_true[tr_idx], cost_train=src.cost_tokens[tr_idx],
                X_cal=X_s[cal_idx], j1_correct_cal=c1_ca, j2_correct_cal=c2_ca,
                j1_prob_cal=t1_raw_s[cal_idx], j1_logits_cal=t1_l_s[cal_idx],
                y_true_cal=src.y_true[cal_idx],
            )
            fitted.append((r_name, groups, router))

        for tgt_name, tgt in datasets_by_name.items():
            if tgt_name == src_name:
                continue
            t1_l_t = np.array([_binary_logits_from_out(o) for o in tgt.nli_outs])
            t1_raw_t = np.array([o.prob_positive for o in tgt.nli_outs])
            t2_l_t = np.array([_binary_logits_from_out(o) for o in tgt.tier2_outs])
            p1_t = ts1.transform(t1_l_t)
            p2_t = ts2.transform(t2_l_t)
            y_t = tgt.y_true
            c1_t = (th1.predict(p1_t) == y_t).astype(int)
            c2_t = (th2.predict(p2_t) == y_t).astype(int)
            cost_t = tgt.cost_tokens
            acc_j1_t, acc_j2_t = float(np.mean(c1_t)), float(np.mean(c2_t))
            acc_or_t = float(np.mean(np.maximum(c1_t, c2_t)))
            ood_ece1 = expected_calibration_error(y_t, p1_t)
            ood_ece2 = expected_calibration_error(y_t, p2_t)

            ens_rho = float("nan")
            ens_p = float("nan")
            ens_std_ood = float("nan")
            ens_std_id = float("nan")

            for r_name, groups, router in fitted:
                X_t, _ = select_feature_columns(tgt.X_full, tgt.feature_cols, groups)
                sc_t = router.score(X_t, j1_prob=t1_raw_t, j1_logits=t1_l_t, cost_vec=cost_t)
                crv = evaluate_routing_curve(sc_t, c1_t, c2_t, BUDGETS, cost_vec=cost_t)
                xs = [r["norm_cost"] for r in crv]
                ys = [r["accuracy"] for r in crv]
                u30 = select_top_budget(sc_t, cost_t, 0.30)
                nu = max(1, int(np.sum(u30)))
                harm30 = float(np.sum(u30 & (c1_t == 1) & (c2_t == 0)) / nu)
                from meta_judge.metrics import compute_normalized_auac, compute_signed_advantage_auroc
                rows.append({
                    "source": src_name, "target": tgt_name, "method": r_name,
                    "n_target": int(len(y_t)),
                    "acc_j1": acc_j1_t, "acc_j2": acc_j2_t, "acc_oracle": acc_or_t,
                    "auac_token": compute_auac(xs, ys),
                    "norm_auac": compute_normalized_auac(xs, ys, acc_j1_t, acc_or_t),
                    "acc_at_30": float(np.interp(0.30, xs, ys)),
                    "harm_rate_at_30": harm30,
                    "disagreement_auroc": compute_signed_advantage_auroc(sc_t, c1_t, c2_t),
                })
                if r_name == "sadr_neural_ens_g0":
                    X_ca, _ = select_feature_columns(src.X_full[cal_idx], src.feature_cols, groups)
                    _, _, std_id = router.predict_ternary_probs_and_std(X_ca)
                    _, adv_ood, std_ood = router.predict_ternary_probs_and_std(X_t)
                    true_adv = (c2_t - c1_t).astype(np.float64)
                    abs_err = np.abs(adv_ood - true_adv)
                    sr = spearmanr(std_ood, abs_err)
                    ens_rho = float(sr.statistic)
                    ens_p = float(sr.pvalue)
                    ens_std_ood = float(np.mean(std_ood))
                    ens_std_id = float(np.mean(std_id))

            shift_rows.append({
                "source": src_name, "target": tgt_name,
                "t1_id_ece": id_ece1, "t1_ood_ece": ood_ece1, "t1_ece_delta": ood_ece1 - id_ece1,
                "t2_id_ece": id_ece2, "t2_ood_ece": ood_ece2, "t2_ece_delta": ood_ece2 - id_ece2,
                "ens_std_id_mean": ens_std_id, "ens_std_ood_mean": ens_std_ood,
                "ens_std_vs_abs_err_spearman": ens_rho, "spearman_p": ens_p,
            })
    return pd.DataFrame(rows), pd.DataFrame(shift_rows)


def main() -> None:
    t0 = time.perf_counter()
    cache_dir = os.path.join(_ROOT, "cache", "extracted")
    out_dir = os.path.join(_ROOT, "results", "benchmark")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    names = ["pilot_halueval_qa", "pilot_ragtruth", "pilot_fixed_rag_qa"]
    datasets: Dict[str, ExtractedDataset] = {}
    print("=== Loading & Verifying Real Caches ===", flush=True)
    for n in names:
        ds = load_extracted_dataset(os.path.join(cache_dir, f"{n}.json"), "nli", "minicheck")
        verify_dataset_integrity(ds)
        datasets[n] = ds
    ds_list = list(datasets.values())

    print("\n=== 1. Judge Audit & Calibration ===", flush=True)
    audit_df, rel_data = compute_single_judge_audit(ds_list, n_splits=5, cal_frac=0.25, seed=42)
    audit_df.to_csv(os.path.join(out_dir, "benchmark_judge_audit.csv"), index=False)

    print("\n=== 2. Main 5-Fold StratifiedGroupKFold CV (13 routers) ===", flush=True)
    sum_parts, curves_all, oof_bundles = [], {}, {}
    for ds in ds_list:
        ts = time.perf_counter()
        df_s, cv_c, bundle = run_oof_benchmark(ds, n_splits=5, cal_frac=0.25, seed=42)
        sum_parts.append(df_s)
        curves_all[f"nli->minicheck:{ds.name}"] = cv_c
        oof_bundles[f"nli->minicheck:{ds.name}"] = bundle
        print(f"  [{ds.name}] done in {time.perf_counter() - ts:.1f}s", flush=True)
    summary_df = pd.concat(sum_parts, ignore_index=True)
    summary_df.to_csv(os.path.join(out_dir, "benchmark_main_cv.csv"), index=False)
    with open(os.path.join(out_dir, "benchmark_curves.json"), "w", encoding="utf-8") as f:
        json.dump(curves_all, f, indent=1)
    save_raw_oof_bundle(oof_bundles, out_dir)

    print("\n=== 3. Significance Tests (McNemar + Bootstrap + Perm + Holm + Δ-AUAC CI) ===", flush=True)
    sig_df = run_significance_suite(
        summary_df, oof_bundles, cascade_label="nli->minicheck",
        budgets_eval=(0.20, 0.30, 0.50), n_boot=10000, n_perm=10000, seed=42,
    )
    sig_df.to_csv(os.path.join(out_dir, "benchmark_significance.csv"), index=False)
    auac_ci_df = run_auac_bootstrap_ci(summary_df, oof_bundles, n_boot=2000, seed=42)
    auac_ci_df.to_csv(os.path.join(out_dir, "benchmark_auac_bootstrap.csv"), index=False)

    print("\n=== 4. Trust or Escalate (Jung et al., ICLR 2025) ===", flush=True)
    toe_df = run_trust_or_escalate_eval(ds_list, seed=42)
    toe_df.to_csv(os.path.join(out_dir, "benchmark_trust_or_escalate.csv"), index=False)

    print("\n=== 5. Multi-Seed Stability (5 independent seeds) ===", flush=True)
    ms_df = run_multiseed_all(ds_list, seeds=(0, 1, 2, 3, 4))
    ms_df.to_csv(os.path.join(out_dir, "benchmark_multiseed.csv"), index=False)

    print("\n=== 6. Ablations A-E + Zero-Retraining Beta Sweep ===", flush=True)
    ab_df = run_ablation_suite(ds_list, n_splits=5, cal_frac=0.25, seed=42)
    ab_df.to_csv(os.path.join(out_dir, "benchmark_ablations.csv"), index=False)
    beta_df = run_beta_asymmetry_eval(ds_list, seed=42)
    beta_df.to_csv(os.path.join(out_dir, "benchmark_beta_asymmetry.csv"), index=False)

    print("\n=== 7. Cross-Dataset OOD Transfer & Shift Diagnostics ===", flush=True)
    ood_df, shift_df = run_ood_with_shift_diagnostics(datasets, seed=42)
    ood_df.to_csv(os.path.join(out_dir, "benchmark_ood_transfer.csv"), index=False)
    shift_df.to_csv(os.path.join(out_dir, "benchmark_ood_shift_diagnostics.csv"), index=False)

    print("\n=== 8. Generating 300-DPI Figures ===", flush=True)
    plot_pareto_frontiers(curves_all, fig_dir, cascade_prefix="nli->minicheck", stem="fig1_pareto_frontiers")
    plot_signed_advantage_mechanism(audit_df, summary_df, fig_dir, cascade_label="nli->minicheck")
    plot_ablations(ab_df, fig_dir)
    plot_ood_transfer_heatmap(ood_df, fig_dir)
    plot_calibration_and_audit(audit_df, rel_data, fig_dir, cascade_label="nli->minicheck")

    print(f"\nCOMPLETE BENCHMARK FINISHED in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
