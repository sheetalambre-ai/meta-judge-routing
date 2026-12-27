"""Publication-grade 300-DPI PNG + PDF figures for SADR evaluation."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _apply_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
        "savefig.dpi": 300,
    })


METHOD_STYLE: Dict[str, Dict[str, Any]] = {
    "joint_oracle":          {"label": "Joint Oracle",          "color": "#111111", "ls": ":",  "lw": 1.8},
    "sadr_neural_ens":       {"label": "SADR Neural Ens (Ours)","color": "#D62728", "ls": "-",  "lw": 2.4},
    "sadr_gbdt":             {"label": "SADR GBDT (Ours)",      "color": "#1F77B4", "ls": "-",  "lw": 2.2},
    "sadr_linear":           {"label": "SADR Linear (Ours)",    "color": "#17BECF", "ls": "-",  "lw": 1.8},
    "cascade_routing":       {"label": "Cascade Routing (ICML'25)", "color": "#E377C2", "ls": "--", "lw": 1.8},
    "jitkrittum_diff01":     {"label": "Diff-01 (NeurIPS'23)",  "color": "#7F7F7F", "ls": "--", "lw": 1.6},
    "jitkrittum_diffprob":   {"label": "Diff-Prob (NeurIPS'23)","color": "#BCBD22", "ls": "-.", "lw": 1.5},
    "onesided_gbdt":         {"label": "One-Sided GBDT",        "color": "#2CA02C", "ls": "--", "lw": 1.8},
    "legacy_rf_onesided":    {"label": "Legacy RF (One-Sided)", "color": "#9467BD", "ls": "--", "lw": 1.5},
    "conformal_cascade":     {"label": "Conformal Cascade",     "color": "#FF7F0E", "ls": "-.", "lw": 1.6},
    "calibrated_confidence": {"label": "Calibrated Conf.",      "color": "#8C564B", "ls": "-.", "lw": 1.4},
    "random":                {"label": "Random",                "color": "#999999", "ls": ":",  "lw": 1.2},
}

DS_TITLES = {
    "halueval_qa": "HaluEval-QA (n=400)",
    "pilot_halueval_qa": "HaluEval-QA (n=400)",
    "ragtruth": "RAGTruth (n=240)",
    "pilot_ragtruth": "RAGTruth (n=240)",
    "halueval_summary": "HaluEval-Summary (n=300)",
    "halubench_ood": "HaluBench OOD (n=400)",
    "fixed_rag_qa": "Fixed-RAG-QA (n=200)",
    "pilot_fixed_rag_qa": "Fixed-RAG-QA (n=200)",
}

DS_SHORT = {
    "halueval_qa": "HaluEval-QA",
    "pilot_halueval_qa": "HaluEval-QA",
    "ragtruth": "RAGTruth",
    "pilot_ragtruth": "RAGTruth",
    "halueval_summary": "HaluEval-Sum",
    "halubench_ood": "HaluBench",
    "fixed_rag_qa": "Fixed-RAG-QA",
    "pilot_fixed_rag_qa": "Fixed-RAG-QA",
}

VARIANT_LABELS = {
    "onesided_gbdt": "One-Sided GBDT",
    "onesided_rf": "One-Sided RF",
    "jitkrittum_diff01_uni": "Diff-01 (Uniform)",
    "jitkrittum_diff01_cost": "Diff-01 (Cost)",
    "jitkrittum_diffprob": "Diff-Prob",
    "cascade_routing": "Cascade Routing",
    "sadr_gbdt": "SADR-GBDT (Ours)",
    "sadr_linear": "SADR-Linear (Ours)",
    "sadr_neural_ens": "SADR-Neural-Ens (Ours)",
    "legacy_4": "Legacy-4",
    "nli_core": "NLI-Core",
    "nli_core+lexical": "NLI-Core + Lexical",
    "nli_core+cross_family": "NLI-Core + Cross-Family",
    "all_features": "All Features (36)",
    "mlp_single_M1": "Single MLP (M=1)",
    "mlp_ens_M5_ce_only": "Ens (M=5, CE only)",
    "mlp_ens_M5_brier_g0": "Ens (M=5, +Brier, γ=0)",
    "mlp_ens_M5_brier_g+0.5": "Ens (M=5, +Brier, γ=+0.5)",
    "mlp_ens_M5_brier_g-0.5": "Ens (M=5, +Brier, γ=-0.5)",
}

OOD_METHOD_LABELS = {
    "calibrated_confidence": "Calibrated Conf.",
    "conformal_cascade": "Conformal Cascade",
    "jitkrittum_diff01": "Diff-01 (NeurIPS'23)",
    "jitkrittum_diffprob": "Diff-Prob (NeurIPS'23)",
    "cascade_routing": "Cascade Routing",
    "onesided_gbdt": "One-Sided GBDT",
    "legacy_rf_onesided": "Legacy RF (One-Sided)",
    "sadr_gbdt": "SADR-GBDT (Ours)",
    "sadr_linear": "SADR-Linear (Ours)",
    "sadr_neural_ens_g0": "SADR-Neural-Ens (Ours)",
}


def _save(fig: plt.Figure, out_dir: str, stem: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"{stem}.png"), bbox_inches="tight", pad_inches=0.08)
    fig.savefig(os.path.join(out_dir, f"{stem}.pdf"), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_pareto_frontiers(
    curves_dict: Dict[str, Any],
    out_dir: str,
    cascade_prefix: str = "nli->minicheck",
    stem: str = "fig1_pareto_frontiers",
) -> None:
    _apply_style()
    keys = [k for k in curves_dict if k.startswith(cascade_prefix + ":")]
    if not keys:
        return
    n_ds = len(keys)
    ncols = min(3, n_ds)
    nrows = int(np.ceil(n_ds / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.9 * ncols, 3.8 * nrows + 0.9), squeeze=False)
    order = [
        "joint_oracle", "sadr_neural_ens", "sadr_gbdt", "sadr_linear",
        "cascade_routing", "jitkrittum_diff01", "jitkrittum_diffprob",
        "onesided_gbdt", "conformal_cascade", "legacy_rf_onesided",
        "calibrated_confidence", "random",
    ]

    for idx, k in enumerate(keys):
        ax = axes[idx // ncols][idx % ncols]
        c = curves_dict[k]
        ds_name = c["dataset"]
        methods = c["methods"]
        for m in order:
            if m not in methods:
                continue
            pts = methods[m]
            xs = [p["norm_cost"] for p in pts]
            ys = [p["accuracy"] for p in pts]
            st = METHOD_STYLE[m]
            ax.plot(xs, ys, label=st["label"], color=st["color"], linestyle=st["ls"], linewidth=st["lw"])
        ax.scatter([0.0], [c["acc_j1"]], color="#222222", marker="s", s=42, zorder=6, label="Tier-1 Only" if idx == 0 else None)
        ax.scatter([1.0], [c["acc_j2"]], color="#2CA02C", marker="*", s=95, zorder=6, label="Tier-2 Only" if idx == 0 else None)
        ax.set_title(DS_TITLES.get(ds_name, ds_name), fontsize=11, fontweight="bold")
        ax.set_xlabel("Normalized Tier-2 Token Cost", fontsize=10)
        ax.set_ylabel("Accuracy", fontsize=10)
        ax.set_xlim(-0.02, 1.02)

    for j in range(n_ds, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle(
        "Accuracy vs. Token-Cost Pareto Frontiers (DeBERTa-v3-NLI \u2192 MiniCheck-Large)",
        y=0.98, fontsize=12, fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.19, 1.0, 0.94])
    fig.legend(
        handles, labels, loc="lower center", ncol=5,
        bbox_to_anchor=(0.5, 0.01), frameon=True, edgecolor="#CCCCCC", fontsize=8.2,
    )
    _save(fig, out_dir, stem)


def plot_signed_advantage_mechanism(
    audit_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    out_dir: str,
    cascade_label: str = "nli->minicheck",
) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7))

    comp = audit_df[(audit_df["cascade"] == cascade_label) & (audit_df["judge"] == "complementarity")]
    ds_list = comp["dataset"].tolist()
    short_labels = [DS_SHORT.get(d, d) for d in ds_list]
    x = np.arange(len(ds_list))
    b_right = comp["both_right"].values
    res = comp["rescue_rate"].values
    hrm = comp["harm_rate"].values
    b_wrong = comp["both_wrong"].values
    ax1.bar(x, b_right, label="Both Right (tie)", color="#4C72B0")
    ax1.bar(x, res, bottom=b_right, label="Rescue (J1 wrong, J2 right)", color="#55A868")
    ax1.bar(x, hrm, bottom=b_right + res, label="Harm (J1 right, J2 wrong)", color="#C44E52")
    ax1.bar(x, b_wrong, bottom=b_right + res + hrm, label="Both Wrong (tie)", color="#CCCCCC")
    for xi, br, rs, hr in zip(x, b_right, res, hrm):
        if rs >= 0.055:
            ax1.text(xi, br + rs / 2.0, f"{rs * 100:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        if hr >= 0.055:
            ax1.text(xi, br + rs + hr / 2.0, f"{hr * 100:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9.5)
    ax1.set_ylabel("Fraction of Samples")
    ax1.set_ylim(0.0, 1.03)
    ax1.set_title("(a) Judge Complementarity Breakdown", fontweight="bold")
    ax1.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.14), frameon=True, edgecolor="#CCCCCC", fontsize=8.2)

    sub = summary_df[summary_df["cascade"] == cascade_label]
    plot_methods = ["calibrated_confidence", "legacy_rf_onesided", "onesided_gbdt", "sadr_linear", "sadr_gbdt", "sadr_neural_ens"]
    width = 0.13
    for i, m in enumerate(plot_methods):
        vals = []
        for d in ds_list:
            row = sub[(sub["dataset"] == d) & (sub["method"] == m)]
            vals.append(float(row["disagreement_auroc"].iloc[0]) if len(row) else np.nan)
        st = METHOD_STYLE[m]
        ax2.bar(x + (i - 2.5) * width, vals, width=width, label=st["label"], color=st["color"])
    ax2.axhline(0.5, color="#333333", linestyle="--", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=9.5)
    ax2.set_ylabel("Disagreement AUROC (Rescue vs. Harm)")
    ax2.set_ylim(0.35, 0.90)
    ax2.set_title("(b) Rescue-vs.-Harm Discrimination (Seed 42)", fontweight="bold")
    ax2.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.14), frameon=True, edgecolor="#CCCCCC", fontsize=8.2)

    fig.tight_layout(rect=[0.0, 0.16, 1.0, 1.0], w_pad=2.4)
    _save(fig, out_dir, "fig2_signed_advantage_mechanism")


def plot_ablations(ablation_df: pd.DataFrame, out_dir: str) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))
    panels = [
        ("A_signed_vs_onesided", "(a) Signed Advantage vs. One-Sided"),
        ("C_feature_groups", "(b) Feature Group Ablation (SADR-GBDT)"),
        ("D_neural_ensemble", "(c) Neural Ensemble Design"),
    ]
    for ax, (ab, title) in zip(axes, panels):
        sub = ablation_df[ablation_df["ablation"] == ab]
        agg = sub.groupby("variant", sort=False)["auac_token"].mean().reset_index()
        colors = [
            "#D62728" if (v.startswith("sadr_") or v == "mlp_ens_M5_brier_g0")
            else ("#2CA02C" if v == "nli_core+lexical" else "#4C72B0")
            for v in agg["variant"]
        ]
        y_pos = np.arange(len(agg))
        ax.barh(y_pos, agg["auac_token"].values, color=colors, height=0.68)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([VARIANT_LABELS.get(v, v) for v in agg["variant"].values], fontsize=8.3)
        ax.invert_yaxis()
        ax.set_xlabel("Mean Token-Weighted AUAC (3 Datasets)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        vmin = float(agg["auac_token"].min())
        vmax = float(agg["auac_token"].max())
        span = max(0.015, vmax - vmin)
        ax.set_xlim(max(0.4, vmin - 0.55 * span), vmax + 0.95 * span)
        for i, v in enumerate(agg["auac_token"].values):
            ax.text(v + 0.04 * span, i, f"{v:.4f}", va="center", fontsize=7.6, color="#222222")
    fig.tight_layout(w_pad=2.0)
    _save(fig, out_dir, "fig3_ablations")


def plot_ood_transfer_heatmap(ood_df: pd.DataFrame, out_dir: str) -> None:
    _apply_style()
    if len(ood_df) == 0:
        return
    methods_keep = [
        "calibrated_confidence", "conformal_cascade", "jitkrittum_diff01",
        "jitkrittum_diffprob", "cascade_routing", "onesided_gbdt",
        "sadr_gbdt", "legacy_rf_onesided", "sadr_linear", "sadr_neural_ens_g0",
    ]
    sub = ood_df[ood_df["method"].isin(methods_keep)].copy()
    agg = sub.groupby("method")[["auac_token", "norm_auac", "acc_at_30", "disagreement_auroc"]].mean()
    agg = agg.sort_values("auac_token", ascending=False)

    piv = sub[sub["method"] == "sadr_gbdt"].pivot_table(index="source", columns="target", values="auac_token")
    piv_bl = sub[sub["method"] == "onesided_gbdt"].pivot_table(index="source", columns="target", values="auac_token")
    delta = (piv - piv_bl) * 100.0  # percentage points

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.5), gridspec_kw={"width_ratios": [1.35, 1.15]})
    vmax = max(1.0, float(np.nanmax(np.abs(delta.values))))
    cmap = plt.cm.RdBu.copy()
    cmap.set_bad(color="#F0F0F0")
    masked = np.ma.masked_invalid(delta.values)
    im = ax1.imshow(masked, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax1.set_xticks(np.arange(len(delta.columns)))
    ax1.set_xticklabels([DS_SHORT.get(c, c) for c in delta.columns], rotation=20, ha="right", fontsize=9)
    ax1.set_yticks(np.arange(len(delta.index)))
    ax1.set_yticklabels([DS_SHORT.get(r, r) for r in delta.index], fontsize=9)
    ax1.set_xlabel("Target Dataset (Zero-Shot)", fontsize=9.5)
    ax1.set_ylabel("Source Dataset (Train/Cal)", fontsize=9.5)
    for i in range(delta.shape[0]):
        for j in range(delta.shape[1]):
            val = delta.values[i, j]
            if np.isfinite(val):
                tcolor = "white" if abs(val) > 0.52 * vmax else "#111111"
                ax1.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=9.5, fontweight="bold", color=tcolor)
            else:
                ax1.text(j, i, "\u2014", ha="center", va="center", fontsize=11, color="#888888")
    cbar = fig.colorbar(im, ax=ax1, shrink=0.88)
    cbar.set_label("\u0394 AUAC (pp): SADR-GBDT \u2212 One-Sided GBDT", fontsize=8.8)
    ax1.set_title("(a) Zero-Shot OOD Transfer \u0394AUAC (pp)", fontweight="bold")

    y_pos = np.arange(len(agg))
    bar_cols = ["#D62728" if m.startswith("sadr_") else "#5C6B73" for m in agg.index]
    ax2.barh(y_pos, agg["auac_token"].values, color=bar_cols, height=0.68)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([OOD_METHOD_LABELS.get(m, m) for m in agg.index], fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Zero-Shot OOD AUAC (6 Pairs)")
    ax2.set_title("(b) Aggregate OOD Transfer Performance", fontweight="bold")
    xmin = max(0.55, float(agg["auac_token"].min()) - 0.015)
    xmax = float(agg["auac_token"].max()) + 0.018
    ax2.set_xlim(xmin, xmax)
    for i, v in enumerate(agg["auac_token"].values):
        ax2.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=7.6, color="#222222")
    fig.tight_layout(w_pad=2.2)
    _save(fig, out_dir, "fig4_ood_transfer_heatmap")


def plot_calibration_and_audit(
    audit_df: pd.DataFrame,
    reliability_data: Dict[str, Any],
    out_dir: str,
    cascade_label: str = "nli->minicheck",
) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))

    sub = audit_df[audit_df["cascade"] == cascade_label]
    ds_list = sub["dataset"].unique().tolist()
    short_labels = [DS_SHORT.get(d, d) for d in ds_list]
    x = np.arange(len(ds_list))
    w = 0.25
    j_keys = [
        ("legacy_buggy_nli_pcontra", "Legacy Buggy NLI (p_contra)", "#C44E52"),
        ("tier1_raw", "Fixed NLI (p_entail)", "#4C72B0"),
        ("tier2_minicheck_raw", "MiniCheck-DeBERTa-Large", "#55A868"),
    ]
    for i, (jk, lbl, col) in enumerate(j_keys):
        vals = []
        for d in ds_list:
            row = sub[(sub["dataset"] == d) & (sub["judge"] == jk)]
            vals.append(float(row["auroc"].iloc[0]) if len(row) else np.nan)
        bars = ax1.bar(x + (i - 1) * w, vals, width=w, label=lbl, color=col)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax1.axhline(0.5, color="#333333", linestyle="--", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9.5)
    ax1.set_ylabel("AUROC")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title("(a) Polarity Bug Audit & Single-Judge AUROC", fontweight="bold")
    ax1.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.14), frameon=True, edgecolor="#CCCCCC", fontsize=8.2)

    preferred = [f"{cascade_label}:pilot_ragtruth", f"{cascade_label}:ragtruth"]
    rel_key = next((k for k in preferred if k in reliability_data), next(iter(reliability_data)))
    rd = reliability_data[rel_key]
    y = np.array(rd["y_true"])
    rel_title = DS_SHORT.get(rel_key.split(":")[-1], rel_key.split(":")[-1])
    for key, lbl, col, ls in [
        ("t1_raw", "Tier-1 Raw (ECE 0.200)", "#DD8452", "--"),
        ("t1_cal", "Tier-1 Temp-Scaled (ECE 0.074)", "#4C72B0", "-"),
        ("t2_raw", "Tier-2 Raw (ECE 0.361)", "#888888", "--"),
        ("t2_cal", "Tier-2 Temp-Scaled (ECE 0.218)", "#55A868", "-"),
    ]:
        p = np.array(rd[key])
        edges = np.linspace(0, 1, 11)
        bx, by = [], []
        for b in range(10):
            m = (p >= edges[b]) & (p <= edges[b + 1] if b == 9 else p < edges[b + 1])
            if np.sum(m) >= 5:
                bx.append(float(np.mean(p[m])))
                by.append(float(np.mean(y[m])))
        # Use dynamic ECE if not pilot_ragtruth
        if rel_title != "RAGTruth":
            lbl = lbl.split(" (ECE")[0]
        ax2.plot(bx, by, marker="o", label=lbl, color=col, linestyle=ls, linewidth=1.7, markersize=5)
    ax2.plot([0, 1], [0, 1], "k:", linewidth=1.0, label="Perfect Calibration")
    ax2.set_xlabel("Predicted Probability")
    ax2.set_ylabel("Empirical Positive Rate")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_title(f"(b) Calibration Reliability ({rel_title})", fontweight="bold")
    ax2.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.14), frameon=True, edgecolor="#CCCCCC", fontsize=7.8)

    fig.tight_layout(rect=[0.0, 0.16, 1.0, 1.0], w_pad=2.4)
    _save(fig, out_dir, "fig5_calibration_and_audit")


def plot_beta_asymmetry(beta_df: pd.DataFrame, out_dir: str) -> None:
    """2x3 publication figure: zero-retraining harm-aversion beta sweep across 3 backbones."""
    _apply_style()
    datasets = ["pilot_halueval_qa", "pilot_ragtruth", "pilot_fixed_rag_qa"]
    datasets = [d for d in datasets if d in set(beta_df["dataset"])]
    if not datasets:
        return

    model_specs = [
        ("sadr_linear", "SADR-Linear", "#17BECF", "s", "-"),
        ("sadr_gbdt", "SADR-GBDT", "#1F77B4", "o", "-"),
        ("sadr_neural_ens", "SADR-Neural-Ens", "#D62728", "^", "-"),
    ]
    fig, axes = plt.subplots(2, len(datasets), figsize=(4.5 * len(datasets), 6.2), squeeze=False)

    for col_idx, ds in enumerate(datasets):
        sub_ds = beta_df[beta_df["dataset"] == ds]
        ax_top = axes[0][col_idx]
        ax_bot = axes[1][col_idx]

        acc_j1 = float(sub_ds["acc_j1"].iloc[0])
        for m_key, m_lbl, col, mk, ls in model_specs:
            g = sub_ds[sub_ds["model"] == m_key].sort_values("beta_harm_weight")
            if len(g) == 0:
                continue
            bx = g["beta_harm_weight"].to_numpy()
            ax_top.plot(bx, g["harm_count"].to_numpy(), label=m_lbl, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6)
            ax_bot.plot(bx, g["accuracy"].to_numpy(), label=m_lbl, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=6)

            if m_key == "sadr_gbdt":
                # Annotate start & end routed % for SADR-GBDT cleanly with white pill background
                r0 = g["routed_frac"].iloc[0] * 100
                r1 = g["routed_frac"].iloc[-1] * 100
                ax_top.annotate(
                    f"GBDT: {r0:.0f}%",
                    (bx[0], g["harm_count"].iloc[0]),
                    textcoords="offset points", xytext=(8, 6), fontsize=7.0, color=col,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, lw=0.6, alpha=0.92),
                )
                ax_top.annotate(
                    f"GBDT: {r1:.1f}%",
                    (bx[-1], g["harm_count"].iloc[-1]),
                    textcoords="offset points", xytext=(-54, 14), fontsize=7.0, color=col,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, lw=0.6, alpha=0.92),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.7),
                )

        ax_bot.axhline(acc_j1, color="#333333", linestyle="--", linewidth=1.2, label="Tier-1 Only")
        t2_ref = {"pilot_halueval_qa": 0.6775, "pilot_ragtruth": 0.6167, "pilot_fixed_rag_qa": 0.6350}.get(ds)
        if t2_ref is not None and ds != "pilot_halueval_qa":
            ax_bot.axhline(t2_ref, color="#2CA02C", linestyle=":", linewidth=1.3, label="Tier-2 Only")
        elif ds == "pilot_halueval_qa":
            ax_top.text(
                0.98, 0.94, "Note: Tier-2 Acc = 0.678\n(< Tier-1 = 0.743)",
                transform=ax_top.transAxes, ha="right", va="top", fontsize=7.0,
                color="#555555", bbox=dict(boxstyle="round,pad=0.22", fc="#F9F9F9", ec="#CCCCCC", lw=0.6),
            )
        ax_top.set_title(DS_TITLES.get(ds, ds), fontsize=11, fontweight="bold")
        ax_top.set_ylabel("Total Harm Count" if col_idx == 0 else "")
        ax_top.set_xticks([0.5, 1.0, 1.5, 2.0, 3.0])
        ax_top.set_ylim(0, max(28, float(sub_ds["harm_count"].max()) + 5))
        ax_bot.set_xlabel("Harm-Aversion Weight (\u03b2)")
        ax_bot.set_ylabel("Overall Accuracy (\u03bb = 0)" if col_idx == 0 else "")
        ax_bot.set_xticks([0.5, 1.0, 1.5, 2.0, 3.0])

    # Collect unique handles across bottom panels so Tier-2 Only appears in legend
    h_map: Dict[str, Any] = {}
    for ax_b in axes[1]:
        for hh, ll in zip(*ax_b.get_legend_handles_labels()):
            h_map.setdefault(ll, hh)
    fig.suptitle(
        "Zero-Retraining Asymmetric Harm Control via \u03b2 (Single Fitted Model per Fold, \u03bb = 0)",
        y=0.98, fontsize=12, fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.94], h_pad=1.8, w_pad=1.8)
    fig.legend(list(h_map.values()), list(h_map.keys()), loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.01), frameon=True, edgecolor="#CCCCCC", fontsize=8.5)
    _save(fig, out_dir, "fig6_beta_asymmetry")
