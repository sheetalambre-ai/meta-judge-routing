import os
import tempfile

import numpy as np

from meta_judge.data import VerificationSample
from meta_judge.features import build_feature_table
from meta_judge.judges import JudgeOutput
from meta_judge.pipeline import (
    ExtractedDataset,
    compute_single_judge_audit,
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


def _make_synthetic_ds(name: str, n: int = 120, seed: int = 0) -> ExtractedDataset:
    rng = np.random.default_rng(seed)
    samples = []
    docs, claims = [], []
    nli_outs, t2_outs = [], []
    y = rng.integers(0, 2, size=n)
    for i in range(n):
        dom = ("drop", "pubmedqa", "financebench", "covidqa")[i % 4] if name == "halubench_ood" else "qa"
        doc = f"Entity{i} reported {100 + i} units in 2024. Additional context words here."
        claim = f"Entity{i} reported {100 + i} units." if y[i] == 1 else f"Other{i} did not report 999 units."
        docs.append(doc)
        claims.append(claim)
        samples.append(
            VerificationSample(
                sample_id=f"{name}_{i}",
                dataset=name,
                task_type=dom,
                question="What happened?",
                document=doc,
                claim=claim,
                label=int(y[i]),
                group_id=f"{name}_g_{i // 2}",
            )
        )
        # Tier-1 noisy signal; Tier-2 stronger signal with genuine rescues & harms
        l1 = (2 * y[i] - 1) * 1.1 + rng.normal(0, 1.3)
        p1 = float(1.0 / (1.0 + np.exp(-l1)))
        l2 = (2 * y[i] - 1) * 1.8 + rng.normal(0, 1.2)
        p2 = float(1.0 / (1.0 + np.exp(-l2)))
        nli_outs.append(
            JudgeOutput(
                prob_positive=p1,
                logits=[l1, 0.0, -l1],
                pred=int(p1 >= 0.5),
                latency_ms=100.0 + float(rng.uniform(0, 20)),
                input_tokens=60 + (i % 50),
                extra={
                    "p_entail": p1,
                    "p_neutral": 0.1,
                    "p_contra": max(0.0, 0.9 - p1),
                    "msp_unc": 1.0 - max(p1, 1.0 - p1),
                    "entropy": 0.4,
                    "margin_top2": abs(2 * p1 - 1),
                },
            )
        )
        t2_outs.append(
            JudgeOutput(
                prob_positive=p2,
                logits=[-l2 / 2, l2 / 2],
                pred=int(p2 >= 0.5),
                latency_ms=1000.0 + float(rng.uniform(0, 200)),
                input_tokens=60 + (i % 50),
            )
        )
    ce = rng.normal(0, 1, size=n)
    bi = rng.uniform(0.3, 0.9, size=n)
    cost = np.array([o.input_tokens for o in t2_outs], dtype=np.float64)
    X, cols = build_feature_table(docs, claims, nli_outs, ce_logits=ce, bi_cosines=bi, tier2_costs=cost)
    return ExtractedDataset(
        name=name,
        samples=samples,
        y_true=y,
        X_full=X,
        feature_cols=cols,
        nli_outs=nli_outs,
        tier2_outs=t2_outs,
        tier2_name="minicheck",
        cost_tokens=cost,
        cost_latency_ms=np.array([o.latency_ms for o in t2_outs], dtype=np.float64),
        tier1_latency_ms=np.array([o.latency_ms for o in nli_outs], dtype=np.float64),
    )


def test_end_to_end_pipeline_and_plotting():
    d1 = _make_synthetic_ds("halueval_qa", n=100, seed=1)
    d2 = _make_synthetic_ds("ragtruth", n=100, seed=2)
    d3 = _make_synthetic_ds("halubench_ood", n=100, seed=3)

    audit_df, rel = compute_single_judge_audit([d1, d2, d3], n_splits=3, cal_frac=0.33)
    assert len(audit_df) > 0

    df_s, cv_c, bundle = run_oof_benchmark(d1, n_splits=3, cal_frac=0.33)
    assert "sadr_neural_ens" in df_s["method"].values
    assert "sadr_gbdt" in df_s["method"].values
    assert "conformal_cascade" in df_s["method"].values

    sig_df = run_significance_suite(
        df_s, {"nli->minicheck:halueval_qa": bundle}, budgets_eval=(0.30,), n_boot=200, n_perm=200
    )
    assert len(sig_df) > 0 and "mcnemar_p_holm" in sig_df.columns

    ab_df = run_ablation_suite([d1], n_splits=3, cal_frac=0.33)
    assert len(ab_df) > 0

    ood_df = run_ood_transfer_matrix(
        {"halueval_qa": d1, "ragtruth": d2, "halubench_ood": d3},
        source_names=("halueval_qa", "ragtruth"),
    )
    assert len(ood_df) > 0

    with tempfile.TemporaryDirectory() as tmp:
        curves = {"nli->minicheck:halueval_qa": cv_c}
        plot_pareto_frontiers(curves, tmp)
        plot_signed_advantage_mechanism(audit_df, df_s, tmp)
        plot_ablations(ab_df, tmp)
        plot_ood_transfer_heatmap(ood_df, tmp)
        plot_calibration_and_audit(audit_df, rel, tmp)
        for stem in (
            "fig1_pareto_frontiers",
            "fig2_signed_advantage_mechanism",
            "fig3_ablations",
            "fig4_ood_transfer_heatmap",
            "fig5_calibration_and_audit",
        ):
            assert os.path.exists(os.path.join(tmp, f"{stem}.png"))
            assert os.path.exists(os.path.join(tmp, f"{stem}.pdf"))
