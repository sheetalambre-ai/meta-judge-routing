"""Regenerate all 6 publication-grade PNG+PDF figures directly from saved benchmark artifacts.

Writes identical vector PDF + 300-DPI PNG figures into BOTH:
- `results/benchmark/figures/`
- `paper/figures/`
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

import json
import shutil
import sys

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from meta_judge.plotting import (
    plot_ablations,
    plot_beta_asymmetry,
    plot_calibration_and_audit,
    plot_ood_transfer_heatmap,
    plot_pareto_frontiers,
    plot_signed_advantage_mechanism,
)


def main() -> None:
    bdir = os.path.join(_ROOT, "results", "benchmark")
    out_bench = os.path.join(bdir, "figures")
    out_paper = os.path.join(_ROOT, "paper", "figures")
    os.makedirs(out_bench, exist_ok=True)
    os.makedirs(out_paper, exist_ok=True)

    with open(os.path.join(bdir, "benchmark_curves.json"), "r", encoding="utf-8") as f:
        curves_all = json.load(f)

    audit_df = pd.read_csv(os.path.join(bdir, "benchmark_judge_audit.csv"))
    summary_df = pd.read_csv(os.path.join(bdir, "benchmark_main_cv.csv"))
    ab_df = pd.read_csv(os.path.join(bdir, "benchmark_ablations.csv"))
    ood_df = pd.read_csv(os.path.join(bdir, "benchmark_ood_transfer.csv"))
    beta_df = pd.read_csv(os.path.join(bdir, "benchmark_beta_asymmetry.csv"))

    npz = np.load(os.path.join(bdir, "raw_oof_predictions.npz"))
    with open(os.path.join(bdir, "raw_oof_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    rel_data = {}
    for ds in meta:
        rel_data[f"nli->minicheck:{ds}"] = {
            "y_true": npz[f"{ds}__y_true"].tolist(),
            "t1_raw": npz[f"{ds}__t1_raw"].tolist(),
            "t1_cal": npz[f"{ds}__oof_t1_p"].tolist(),
            "t2_raw": npz[f"{ds}__t2_raw"].tolist(),
            "t2_cal": npz[f"{ds}__oof_t2_p"].tolist(),
        }

    print("Generating 6 publication-grade figures (PNG + PDF)...")
    plot_pareto_frontiers(curves_all, out_bench, cascade_prefix="nli->minicheck", stem="fig1_pareto_frontiers")
    plot_signed_advantage_mechanism(audit_df, summary_df, out_bench, cascade_label="nli->minicheck")
    plot_ablations(ab_df, out_bench)
    plot_ood_transfer_heatmap(ood_df, out_bench)
    plot_calibration_and_audit(audit_df, rel_data, out_bench, cascade_label="nli->minicheck")
    plot_beta_asymmetry(beta_df, out_bench)

    stems = [
        "fig1_pareto_frontiers",
        "fig2_signed_advantage_mechanism",
        "fig3_ablations",
        "fig4_ood_transfer_heatmap",
        "fig5_calibration_and_audit",
        "fig6_beta_asymmetry",
    ]
    for st in stems:
        for ext in (".png", ".pdf"):
            shutil.copy2(os.path.join(out_bench, st + ext), os.path.join(out_paper, st + ext))
    print(f"Done! Copied {len(stems) * 2} files to {out_paper}")


if __name__ == "__main__":
    main()
