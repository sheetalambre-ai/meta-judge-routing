"""Legacy plotting script (safe, non-overwriting wrapper).

Audit fixes applied:
- Wrapped previously top-level execution in `main()` under `if __name__ == "__main__":`.
- Reads from `results/corrected_full_results.json` and writes strictly into
  `results/figures_legacy/` and `results/tables_legacy/` so ALL historical root
  `fig_*.png/pdf` and `table_*.csv` files are strictly preserved.
- Uses canonical `predict_from_scores` and `is_answer_correct`.
"""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cache_utils import load_cache
from data import prepare_data
from judges import LLMJudge, NLIJudge, Router, predict_from_scores
from metrics import is_answer_correct
from rag import Generator, RAG, Retriever


COLORS = {
    "proposed": "#4C72B0",
    "llm": "#55A868",
    "slm": "#DD8452",
    "neutral": "#999999",
    "dark": "#222222",
}


def main(
    input_json: str = "results/corrected_full_results.json",
    out_dir: str = "results/figures_legacy",
    table_dir: str = "results/tables_legacy",
    seed: int = 42,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(table_dir, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })

    def savefig(name: str) -> None:
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, name + ".png"), bbox_inches="tight")
        plt.savefig(os.path.join(out_dir, name + ".pdf"), bbox_inches="tight")
        plt.close()

    with open(input_json, "r", encoding="utf-8") as f:
        df = pd.DataFrame(json.load(f))
    df["method"] = df["method"].str.lower()
    for c in ["accuracy", "cost", "gap", "lambda", "recall", "precision", "fpr", "latency", "token_cost"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "token_cost" not in df.columns:
        df["token_cost"] = df["cost"]
    if "latency" not in df.columns:
        df["latency"] = 0.0

    main_df = df[df["method"] == "best_config"].copy().sort_values("lambda")
    best_df = df[df["method"] == "best_final"].copy()
    baseline_df = df[df["method"].isin(["slm", "llm", "random", "uncertainty", "threshold"])].drop_duplicates("method")
    ablation_df = df[df["method"].isin(["best_config", "no_uncertainty", "slm_only"])].copy()
    best = best_df.iloc[0] if len(best_df) > 0 else None

    if len(main_df) > 0:
        x = main_df["token_cost"].fillna(main_df["cost"]).values
        y = main_df["accuracy"].values
        plt.figure(figsize=(7, 5))
        plt.plot(x, y, marker="o", linewidth=2, color=COLORS["proposed"], label="Proposed Frontier")
        for _, r in baseline_df.iterrows():
            bx = r["token_cost"] if pd.notna(r["token_cost"]) else r["cost"]
            plt.scatter(bx, r["accuracy"], s=65)
            plt.text(bx + 0.01, r["accuracy"], r["method"].upper(), fontsize=8)
        plt.xlabel("Normalized LLM Token Cost")
        plt.ylabel("Accuracy")
        plt.title("Pareto Frontier: Accuracy vs Cost (Corrected)")
        plt.legend()
        savefig("fig_pareto")

    train, val, test, corpus = prepare_data(seed)
    retriever = Retriever()
    retriever.build_index(corpus)
    rag = RAG(retriever, Generator())
    slm = NLIJudge()
    llm = LLMJudge("llm_cache.json")
    rag_cache = load_cache("rag_cache.json")
    slm_cache = load_cache("slm_cache.json")
    router = Router(mode="sadr", cost_penalty=0.0, random_state=seed)
    router.fit(train, rag, slm, llm, rag_cache, slm_cache)
    best_lambda = float(best["lambda"]) if best is not None else 0.0

    failure_rows, hard_rows = [], []
    for item in test:
        q, gt = item["question"], item["answer"]
        out = rag.forward(q)
        gt_label = is_answer_correct(out["ans"], gt)
        entail, unc = slm.score_batch([q], [out["ctx"]], [out["ans"]])
        entail, unc = float(entail[0]), float(unc[0])
        slm_pred = predict_from_scores(entail, unc)
        llm_pred = llm.judge_cached(q, out["ctx"], out["ans"])
        use_llm = router.route(router.feat(out["sims"], out["ans_len"], entail, unc), best_lambda)
        final_pred = llm_pred if use_llm else slm_pred
        if final_pred != gt_label:
            failure_rows.append({
                "question": q, "ground_truth": gt_label, "prediction": final_pred,
                "slm_pred": slm_pred, "llm_pred": llm_pred, "used_llm": use_llm,
            })
        if slm_pred != llm_pred:
            hard_rows.append({
                "question": q, "slm_pred": slm_pred, "llm_pred": llm_pred,
                "router_used_llm": use_llm, "ground_truth": gt_label,
            })

    main_df.to_csv(os.path.join(table_dir, "table_lambda_metrics.csv"), index=False)
    baseline_df.to_csv(os.path.join(table_dir, "table_baselines.csv"), index=False)
    ablation_df.to_csv(os.path.join(table_dir, "table_ablation.csv"), index=False)
    pd.DataFrame(failure_rows).to_csv(os.path.join(table_dir, "table_failure_analysis.csv"), index=False)
    pd.DataFrame(hard_rows).to_csv(os.path.join(table_dir, "table_hard_cases.csv"), index=False)
    print(f"Saved corrected figures to {out_dir} and tables to {table_dir}")


if __name__ == "__main__":
    main()
