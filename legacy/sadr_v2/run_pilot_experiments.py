"""Controlled real-data SADR pilot evaluation suite.

Strictly writes all outputs under `results/pilot/` (NEVER overwrites historical files!).
Includes strict integrity/polarity/degeneracy gates that fail loudly if anything looks wrong.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np
import pandas as pd

from meta_judge.calibration import (
    OptimalThresholdCalibrator,
    TemperatureScaler,
    TrustOrEscalateCalibrator,
)
from meta_judge.data import make_group_kfold_splits
from meta_judge.features import ALL_FEATURE_GROUPS, select_feature_columns
from meta_judge.metrics import auroc
from meta_judge.pipeline import (
    ExtractedDataset,
    _binary_logits_from_out,
    compute_single_judge_audit,
    load_extracted_dataset,
    run_ablation_suite,
    run_ood_transfer_matrix,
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
from meta_judge.routers import SADRLinearRouter, SADRGBDTRouter, SADRNeuralEnsembleRouter


def verify_dataset_integrity(ds: ExtractedDataset) -> None:
    """Hard sanity gate: zero NaNs/Infs, non-degenerate predictions, positive polarity."""
    assert np.all(np.isfinite(ds.X_full)), f"{ds.name}: non-finite values in X_full"
    assert np.all(np.isfinite(ds.cost_tokens)) and np.all(ds.cost_tokens > 0), f"{ds.name}: bad cost_tokens"
    assert np.all(np.isfinite(ds.cost_latency_ms)) and np.all(ds.cost_latency_ms > 0), f"{ds.name}: bad latencies"

    p1 = np.array([o.prob_positive for o in ds.nli_outs])
    p2 = np.array([o.prob_positive for o in ds.tier2_outs])
    assert np.all(np.isfinite(p1)) and np.all(np.isfinite(p2)), f"{ds.name}: non-finite judge probs"

    auc1 = auroc(ds.y_true, p1)
    auc2 = auroc(ds.y_true, p2)
    print(f"  [gate] {ds.name}: n={len(ds.y_true)} pos_rate={ds.y_true.mean():.3f} | T1_AUROC={auc1:.3f} T2_AUROC={auc2:.3f}", flush=True)
    if auc1 <= 0.50:
        raise RuntimeError(f"Tier-1 polarity/signal failed on {ds.name}: AUROC={auc1:.3f}")
    if auc2 <= 0.50:
        raise RuntimeError(f"Tier-2 polarity/signal failed on {ds.name}: AUROC={auc2:.3f}")

    # Verify zero group leakage across all 5 folds
    folds = make_group_kfold_splits(ds.samples, n_splits=5, cal_frac=0.25, seed=42)
    groups = np.array([s.group_id for s in ds.samples])
    for fi, f in enumerate(folds):
        assert len(set(groups[f["train"]]) & set(groups[f["cal"]])) == 0, f"{ds.name} fold {fi} tr/cal leak"
        assert len(set(groups[f["train"]]) & set(groups[f["test"]])) == 0, f"{ds.name} fold {fi} tr/te leak"
        assert len(set(groups[f["cal"]]) & set(groups[f["test"]])) == 0, f"{ds.name} fold {fi} ca/te leak"


def run_trust_or_escalate_eval(datasets: List[ExtractedDataset], seed: int = 42) -> pd.DataFrame:
    """Out-of-fold evaluation of Jung et al. (ICLR 2025) Fixed-Sequence Testing."""
    rows: List[Dict[str, Any]] = []
    for ds in datasets:
        y = ds.y_true
        t1_l = np.array([_binary_logits_from_out(o) for o in ds.nli_outs])
        t2_l = np.array([_binary_logits_from_out(o) for o in ds.tier2_outs])
        folds = make_group_kfold_splits(ds.samples, n_splits=5, cal_frac=0.25, seed=seed)

        for alpha in (0.10, 0.15, 0.20, 0.25, 0.30):
            accepted_t1_corr: List[int] = []
            accepted_t2_corr: List[int] = []
            abstained = 0
            total = 0
            all_final_corr: List[int] = []
            t2_used = 0
            for f in folds:
                tr, ca, te = f["train"], f["cal"], f["test"]
                cal_fit = np.concatenate([tr, ca])  # calibration only, zero test leakage
                ts1 = TemperatureScaler().fit(t1_l[cal_fit], y[cal_fit])
                ts2 = TemperatureScaler().fit(t2_l[cal_fit], y[cal_fit])
                p1_c, p1_t = ts1.transform(t1_l[cal_fit]), ts1.transform(t1_l[te])
                p2_c, p2_t = ts2.transform(t2_l[cal_fit]), ts2.transform(t2_l[te])
                conf1_c, conf1_t = np.maximum(p1_c, 1.0 - p1_c), np.maximum(p1_t, 1.0 - p1_t)
                conf2_c, conf2_t = np.maximum(p2_c, 1.0 - p2_c), np.maximum(p2_t, 1.0 - p2_t)
                err1_c = ((p1_c >= 0.5).astype(int) != y[cal_fit]).astype(int)
                err2_c = ((p2_c >= 0.5).astype(int) != y[cal_fit]).astype(int)
                err1_t = ((p1_t >= 0.5).astype(int) != y[te]).astype(int)
                err2_t = ((p2_t >= 0.5).astype(int) != y[te]).astype(int)

                toe = TrustOrEscalateCalibrator(alpha=alpha, delta=0.05)
                toe.calibrate_cascade([conf1_c, conf2_c], [err1_c, err2_c])
                dec = toe.decide_cascade([conf1_t, conf2_t])
                for i, d_i in enumerate(dec):
                    total += 1
                    if d_i == 0:
                        accepted_t1_corr.append(1 - int(err1_t[i]))
                        all_final_corr.append(1 - int(err1_t[i]))
                    elif d_i == 1:
                        accepted_t2_corr.append(1 - int(err2_t[i]))
                        all_final_corr.append(1 - int(err2_t[i]))
                        t2_used += 1
                    else:
                        abstained += 1
                        all_final_corr.append(1 - int(err2_t[i]))
                        t2_used += 1

            sel_corr = accepted_t1_corr + accepted_t2_corr
            emp_sel_risk = (1.0 - float(np.mean(sel_corr))) if sel_corr else float("nan")
            rows.append({
                "dataset": ds.name,
                "alpha_target_risk": alpha,
                "coverage": len(sel_corr) / total,
                "t1_accept_frac": len(accepted_t1_corr) / total,
                "t2_accept_frac": len(accepted_t2_corr) / total,
                "abstain_frac": abstained / total,
                "t2_call_rate": t2_used / total,
                "emp_selective_risk": emp_sel_risk,
                "risk_satisfied": bool(emp_sel_risk <= alpha) if sel_corr else True,
                "fallback_full_acc": float(np.mean(all_final_corr)),
            })
    return pd.DataFrame(rows)


def run_beta_free_threshold_eval(datasets: List[ExtractedDataset], seed: int = 42) -> pd.DataFrame:
    """Test-time asymmetric harm aversion beta on a SINGLE fitted SADR model (no retraining!)."""
    rows: List[Dict[str, Any]] = []
    betas = (0.5, 1.0, 1.5, 2.0, 3.0)
    for ds in datasets:
        y = ds.y_true
        t1_l = np.array([_binary_logits_from_out(o) for o in ds.nli_outs])
        t2_l = np.array([_binary_logits_from_out(o) for o in ds.tier2_outs])
        X_sub, _ = select_feature_columns(ds.X_full, ds.feature_cols, ALL_FEATURE_GROUPS)
        folds = make_group_kfold_splits(ds.samples, n_splits=5, cal_frac=0.25, seed=seed)

        for model_name, factory in (
            ("sadr_linear", lambda: SADRLinearRouter(cost_aware=True, seed=seed)),
            ("sadr_gbdt", lambda: SADRGBDTRouter(cost_aware=True, seed=seed)),
            ("sadr_neural_ens", lambda: SADRNeuralEnsembleRouter(n_members=5, epochs=80, cost_aware=True, seed=seed)),
        ):
            agg = {b: {"used": [], "rescue": [], "harm": [], "c1": [], "c2": []} for b in betas}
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

                # Fit ONCE per fold; sweep beta purely at test time!
                router = factory().fit(
                    X_sub[tr], c1_tr, c2_tr,
                    X_cal=X_sub[ca], j1_correct_cal=c1_ca, j2_correct_cal=c2_ca,
                )
                for b in betas:
                    u = router.predict_route(X_sub[te], cost_vec=ds.cost_tokens[te], lam=0.0, harm_weight=b)
                    agg[b]["used"].extend(u.astype(int).tolist())
                    agg[b]["rescue"].extend((u & (c1_te == 0) & (c2_te == 1)).astype(int).tolist())
                    agg[b]["harm"].extend((u & (c1_te == 1) & (c2_te == 0)).astype(int).tolist())
                    agg[b]["c1"].extend(c1_te.tolist())
                    agg[b]["c2"].extend(c2_te.tolist())

            for b in betas:
                u = np.array(agg[b]["used"], dtype=bool)
                r = np.array(agg[b]["rescue"], dtype=int)
                h = np.array(agg[b]["harm"], dtype=int)
                c1 = np.array(agg[b]["c1"], dtype=int)
                c2 = np.array(agg[b]["c2"], dtype=int)
                final_acc = float(np.mean(np.where(u, c2, c1)))
                n_u = int(np.sum(u))
                rows.append({
                    "dataset": ds.name,
                    "model": model_name,
                    "beta_harm_weight": b,
                    "routed_frac": float(np.mean(u)),
                    "n_routed": n_u,
                    "rescue_count": int(np.sum(r)),
                    "harm_count": int(np.sum(h)),
                    "net_rescue": int(np.sum(r) - np.sum(h)),
                    "harm_rate_routed": float(np.sum(h) / n_u) if n_u > 0 else 0.0,
                    "accuracy": final_acc,
                    "acc_j1": float(np.mean(c1)),
                })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    cache_dir = os.path.join(_ROOT, "cache", "extracted")
    out_dir = os.path.join(_ROOT, "results", "pilot")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    names = ["pilot_halueval_qa", "pilot_ragtruth", "pilot_fixed_rag_qa"]
    datasets = {}
    print("=== Loading & Verifying Pilot Caches ===", flush=True)
    for n in names:
        p = os.path.join(cache_dir, f"{n}.json")
        ds = load_extracted_dataset(p, "nli", "minicheck")
        verify_dataset_integrity(ds)
        datasets[n] = ds

    ds_list = list(datasets.values())

    # 1. Single-judge audit & complementarity
    print("\n=== 1. Single-Judge Audit ===", flush=True)
    audit_df, rel_data = compute_single_judge_audit(ds_list, n_splits=5, cal_frac=0.25, seed=42, cascade_label="nli->minicheck")
    audit_df.to_csv(os.path.join(out_dir, "pilot_judge_audit.csv"), index=False)

    # 2. Trust or Escalate (Jung et al., ICLR 2025)
    print("\n=== 2. Trust or Escalate (Fixed-Sequence Clopper-Pearson) ===", flush=True)
    toe_df = run_trust_or_escalate_eval(ds_list, seed=42)
    toe_df.to_csv(os.path.join(out_dir, "pilot_trust_or_escalate.csv"), index=False)

    # 3. Main 5-fold StratifiedGroupKFold CV across all 13 routers
    print("\n=== 3. Main 5-Fold Group-Stratified CV (13 routers) ===", flush=True)
    sum_parts, curves_all, oof_bundles = [], {}, {}
    for ds in ds_list:
        print(f"  CV :: {ds.name}", flush=True)
        df_s, cv_c, bundle = run_oof_benchmark(ds, n_splits=5, cal_frac=0.25, seed=42, cascade_label="nli->minicheck")
        sum_parts.append(df_s)
        curves_all[f"nli->minicheck:{ds.name}"] = cv_c
        oof_bundles[f"nli->minicheck:{ds.name}"] = bundle
    summary_df = pd.concat(sum_parts, ignore_index=True)
    summary_df.to_csv(os.path.join(out_dir, "pilot_main_cv_summary.csv"), index=False)
    with open(os.path.join(out_dir, "pilot_main_cv_curves.json"), "w", encoding="utf-8") as f:
        json.dump(curves_all, f, indent=1)

    # 4. Statistical significance (Holm-Bonferroni corrected)
    print("\n=== 4. Paired Significance Tests ===", flush=True)
    sig_df = run_significance_suite(
        summary_df, oof_bundles, cascade_label="nli->minicheck",
        budgets_eval=(0.20, 0.30, 0.50), n_boot=10000, n_perm=10000, seed=42,
    )
    sig_df.to_csv(os.path.join(out_dir, "pilot_significance.csv"), index=False)

    # 5. Ablations A-E + Zero-retraining beta sweep at lam=0
    print("\n=== 5. Ablations A-E + Zero-Retraining Beta Sweep ===", flush=True)
    ab_df = run_ablation_suite(ds_list, n_splits=5, cal_frac=0.25, seed=42)
    ab_df.to_csv(os.path.join(out_dir, "pilot_ablations.csv"), index=False)
    beta_df = run_beta_free_threshold_eval(ds_list, seed=42)
    beta_df.to_csv(os.path.join(out_dir, "pilot_beta_threshold.csv"), index=False)

    # 6. Zero-shot Cross-Dataset OOD Transfer (all 6 directed pairs)
    print("\n=== 6. Zero-Shot Cross-Dataset OOD Transfer ===", flush=True)
    ood_df = run_ood_transfer_matrix(datasets, source_names=tuple(names), seed=42)
    ood_df.to_csv(os.path.join(out_dir, "pilot_ood_transfer.csv"), index=False)

    # 7. Figures
    print("\n=== 7. Generating Pilot Figures ===", flush=True)
    plot_pareto_frontiers(curves_all, fig_dir, cascade_prefix="nli->minicheck", stem="fig1_pareto_frontiers")
    plot_signed_advantage_mechanism(audit_df, summary_df, fig_dir, cascade_label="nli->minicheck")
    plot_ablations(ab_df, fig_dir)
    plot_ood_transfer_heatmap(ood_df, fig_dir)
    plot_calibration_and_audit(audit_df, rel_data, fig_dir, cascade_label="nli->minicheck")

    print(f"\nALL PILOT EXPERIMENTS COMPLETE in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
