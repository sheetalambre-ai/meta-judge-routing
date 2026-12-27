"""Run the complete SADR experimental benchmark suite from cached extractions."""

from __future__ import annotations

import json
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import pandas as pd

from meta_judge.pipeline import (
    compute_single_judge_audit,
    load_extracted_dataset,
    run_ablation_suite,
    run_multiseed_stability,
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


def main() -> None:
    t0 = time.perf_counter()
    cache_dir = os.path.join(_ROOT, "cache", "extracted")
    res_dir = os.path.join(_ROOT, "results")
    fig_dir = os.path.join(res_dir, "figures")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # 1. Load primary cascade: NLI -> MiniCheck across all available datasets
    ds_order = ["halueval_qa", "ragtruth", "halueval_summary", "halubench_ood", "fixed_rag_qa"]
    mc_datasets = {}
    for name in ds_order:
        p = os.path.join(cache_dir, f"{name}.json")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if "minicheck" in raw.get("stages", {}) and all(x is not None for x in raw["stages"]["minicheck"]):
                mc_datasets[name] = load_extracted_dataset(p, "nli", "minicheck")
                print(f"[loaded] nli->minicheck {name}: n={len(mc_datasets[name].y_true)}", flush=True)

    # 2. Load secondary generative SLM cascades: NLI -> Qwen2.5-1.5B & MiniCheck -> Qwen2.5-1.5B
    qwen_datasets = []
    mc_qwen_datasets = []
    for name in ("halueval_qa", "fixed_rag_qa"):
        p = os.path.join(cache_dir, f"{name}.json")
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if "qwen" in raw.get("stages", {}) and any(x is not None for x in raw["stages"]["qwen"]):
            qwen_datasets.append(load_extracted_dataset(p, "nli", "qwen"))
            mc_qwen_datasets.append(load_extracted_dataset(p, "minicheck", "qwen"))
            print(f"[loaded] qwen cascades {name}: n={len(qwen_datasets[-1].y_true)}", flush=True)

    # 3. Single-judge audit & complementarity
    print("\n=== Running Single-Judge Audit ===", flush=True)
    audit_parts = []
    rel_all = {}
    a1, r1 = compute_single_judge_audit(list(mc_datasets.values()), cascade_label="nli->minicheck")
    audit_parts.append(a1)
    rel_all.update(r1)
    if qwen_datasets:
        a2, r2 = compute_single_judge_audit(qwen_datasets, cascade_label="nli->qwen2.5-1.5b")
        audit_parts.append(a2)
        rel_all.update(r2)
    audit_df = pd.concat(audit_parts, ignore_index=True)
    audit_df.to_csv(os.path.join(res_dir, "single_judge_audit.csv"), index=False)

    # 4. Main 5-fold group-stratified CV across all cascades
    print("\n=== Running Main 5-Fold Group-Stratified CV ===", flush=True)
    summary_parts = []
    curves_all = {}
    oof_bundles = {}

    for ds in mc_datasets.values():
        print(f"  CV nli->minicheck :: {ds.name}", flush=True)
        df_s, cv_c, bundle = run_oof_benchmark(ds, cascade_label="nli->minicheck")
        summary_parts.append(df_s)
        curves_all[f"nli->minicheck:{ds.name}"] = cv_c
        oof_bundles[f"nli->minicheck:{ds.name}"] = bundle

    for ds in qwen_datasets:
        print(f"  CV nli->qwen2.5-1.5b :: {ds.name}", flush=True)
        df_s, cv_c, bundle = run_oof_benchmark(ds, cascade_label="nli->qwen2.5-1.5b")
        summary_parts.append(df_s)
        curves_all[f"nli->qwen2.5-1.5b:{ds.name}"] = cv_c
        oof_bundles[f"nli->qwen2.5-1.5b:{ds.name}"] = bundle

    for ds in mc_qwen_datasets:
        print(f"  CV minicheck->qwen2.5-1.5b :: {ds.name}", flush=True)
        df_s, cv_c, bundle = run_oof_benchmark(ds, cascade_label="minicheck->qwen2.5-1.5b")
        summary_parts.append(df_s)
        curves_all[f"minicheck->qwen2.5-1.5b:{ds.name}"] = cv_c
        oof_bundles[f"minicheck->qwen2.5-1.5b:{ds.name}"] = bundle

    summary_df = pd.concat(summary_parts, ignore_index=True)
    summary_df.to_csv(os.path.join(res_dir, "main_cv_summary.csv"), index=False)
    with open(os.path.join(res_dir, "main_cv_curves.json"), "w", encoding="utf-8") as f:
        json.dump(curves_all, f, indent=1)

    # 5. Statistical significance tests (Holm-Bonferroni corrected)
    print("\n=== Running Significance Tests (McNemar + Bootstrap + Permutation + Holm) ===", flush=True)
    sig_parts = [run_significance_suite(summary_df, oof_bundles, cascade_label="nli->minicheck")]
    if qwen_datasets:
        sig_parts.append(run_significance_suite(summary_df, oof_bundles, cascade_label="nli->qwen2.5-1.5b"))
    sig_df = pd.concat(sig_parts, ignore_index=True)
    sig_df.to_csv(os.path.join(res_dir, "significance_tests.csv"), index=False)

    # 6. Ablation suites
    print("\n=== Running 4 Ablation Suites ===", flush=True)
    ab_ds = [mc_datasets[k] for k in ("halueval_qa", "ragtruth", "halubench_ood", "fixed_rag_qa") if k in mc_datasets]
    ablation_df = run_ablation_suite(ab_ds)
    ablation_df.to_csv(os.path.join(res_dir, "ablations.csv"), index=False)

    # 7. Zero-shot Cross-Dataset & Cross-Domain OOD Transfer Matrix
    print("\n=== Running Zero-Shot OOD Transfer Matrix ===", flush=True)
    ood_df = run_ood_transfer_matrix(mc_datasets)
    ood_df.to_csv(os.path.join(res_dir, "ood_transfer_matrix.csv"), index=False)

    # 8. Multi-seed stability (5 seeds)
    print("\n=== Running 5-Seed Stability ===", flush=True)
    ms_ds = [mc_datasets[k] for k in ("halueval_qa", "ragtruth") if k in mc_datasets]
    ms_df = run_multiseed_stability(ms_ds, seeds=(0, 1, 2, 3, 4))
    ms_df.to_csv(os.path.join(res_dir, "multiseed_stability.csv"), index=False)

    # 9. Publication figures
    print("\n=== Generating Figures ===", flush=True)
    plot_pareto_frontiers(curves_all, fig_dir, cascade_prefix="nli->minicheck", stem="fig1_pareto_frontiers")
    plot_signed_advantage_mechanism(audit_df, summary_df, fig_dir, cascade_label="nli->minicheck")
    plot_ablations(ablation_df, fig_dir)
    plot_ood_transfer_heatmap(ood_df, fig_dir)
    plot_calibration_and_audit(audit_df, rel_all, fig_dir, cascade_label="nli->minicheck")
    if qwen_datasets:
        plot_pareto_frontiers(curves_all, fig_dir, cascade_prefix="nli->qwen2.5-1.5b", stem="fig6_qwen_generative_cascade")

    print(f"\nALL EXPERIMENTS & FIGURES COMPLETE in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
