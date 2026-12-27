"""Generate CSV summary tables from experiment JSON results.

Audit fix: Wrapped previously top-level code (which raised `NameError: name 'results'
is not defined`) into `generate_tables(input_json, output_dir)` defaulting to
`results/corrected_full_results.json` -> `results/tables/` so historical root
`table_*.csv` files are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

import pandas as pd


def generate_tables(
    results: List[Dict[str, Any]],
    output_dir: str = "results/tables",
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(results)
    df["method"] = df["method"].str.lower()

    main_df = df[df["method"] == "best_config"].copy().sort_values("lambda")
    if len(main_df) > 0:
        main_df[["lambda", "accuracy", "cost"]].to_csv(
            os.path.join(output_dir, "table_lambda.csv"), index=False
        )
        metrics_cols = [c for c in ["lambda", "accuracy", "cost", "recall", "precision", "gap"] if c in main_df.columns]
        main_df[metrics_cols].to_csv(
            os.path.join(output_dir, "table_lambda_metrics.csv"), index=False
        )
        eff_df = main_df.copy()
        eff_df["efficiency"] = eff_df["accuracy"] / (eff_df["cost"] + 1e-8)
        eff_df[["lambda", "accuracy", "cost", "efficiency"]].to_csv(
            os.path.join(output_dir, "table_efficiency.csv"), index=False
        )

    baseline_methods = ["slm", "llm", "random", "uncertainty", "threshold"]
    baseline_df = df[df["method"].isin(baseline_methods)].copy()
    if len(baseline_df) > 0:
        baseline_df["Method"] = baseline_df["method"].str.upper()
        b_cols = [c for c in ["Method", "accuracy", "cost", "recall", "precision"] if c in baseline_df.columns]
        baseline_df[b_cols].to_csv(
            os.path.join(output_dir, "table_baselines.csv"), index=False
        )

    best_df = df[df["method"] == "best_final"].copy()
    if len(best_df) > 0:
        s_cols = [c for c in ["lambda", "accuracy", "cost", "recall", "precision", "gap"] if c in best_df.columns]
        best_df[s_cols].to_csv(
            os.path.join(output_dir, "table_summary_best.csv"), index=False
        )

    comp_rows = []
    if len(best_df) > 0:
        best = best_df.iloc[0]
        comp_rows.append({"Method": "OURS", "Accuracy": best["accuracy"], "Cost": best["cost"]})
    for _, row in baseline_df.iterrows():
        comp_rows.append({"Method": row["Method"], "Accuracy": row["accuracy"], "Cost": row["cost"]})
    if comp_rows:
        pd.DataFrame(comp_rows).to_csv(
            os.path.join(output_dir, "table_comparison.csv"), index=False
        )

    ablation_df = df[df["method"].isin(["best_config", "no_uncertainty", "slm_only"])]
    if len(ablation_df) > 0:
        a_cols = [c for c in ["method", "lambda", "accuracy", "cost", "gap"] if c in ablation_df.columns]
        ablation_df[a_cols].to_csv(
            os.path.join(output_dir, "table_ablation.csv"), index=False
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/corrected_full_results.json")
    parser.add_argument("--output-dir", default="results/tables")
    args = parser.parse_args()
    with open(args.input, "r", encoding="utf-8") as f:
        results = json.load(f)
    generate_tables(results, output_dir=args.output_dir)
    print(f"Tables generated in {args.output_dir}")


if __name__ == "__main__":
    main()
