"""Qualitative case extraction (corrected thresholds, non-overwriting output path).

Audit fixes:
- Wrapped in `main()` under `if __name__ == "__main__":` (safe to import).
- Uses canonical `predict_from_scores` and `is_answer_correct` (removed divergent
  substring / `f1 >= 0.60` heuristic).
- Writes to `results/corrected_paper_final_cases.csv` to preserve historical CSVs.
"""

from __future__ import annotations

import csv
import json
import os

from cache_utils import load_cache
from data import prepare_data
from judges import LLMJudge, NLIJudge, Router, predict_from_scores
from metrics import is_answer_correct
from rag import Generator, RAG, Retriever


def main(
    input_json: str = "results/corrected_full_results.json",
    out_csv: str = "results/corrected_paper_final_cases.csv",
    seed: int = 42,
) -> None:
    train, val, test, corpus = prepare_data(seed)
    retriever = Retriever()
    retriever.build_index(corpus)
    rag = RAG(retriever, Generator())
    slm = NLIJudge()
    llm = LLMJudge("llm_cache.json")
    rag_cache = load_cache("rag_cache.json")
    slm_cache = load_cache("slm_cache.json")

    best_lambda = 0.0
    if os.path.exists(input_json):
        with open(input_json, "r", encoding="utf-8") as f:
            results = json.load(f)
        for r in results:
            if r.get("method") == "best_final":
                best_lambda = float(r["lambda"])
                break

    router = Router(mode="sadr", cost_penalty=0.0, random_state=seed)
    router.fit(train, rag, slm, llm, rag_cache, slm_cache)

    easy_accept = easy_reject = None
    router_rescue = []
    for item in test:
        q, gt = item["question"], item["answer"]
        out = rag.forward(q)
        gen = out["ans"]
        gt_label = is_answer_correct(gen, gt)
        entail, unc = slm.score_batch([q], [out["ctx"]], [gen])
        entail, unc = float(entail[0]), float(unc[0])
        slm_pred = predict_from_scores(entail, unc)
        llm_pred = llm.judge_cached(q, out["ctx"], gen)
        feat = router.feat(out["sims"], out["ans_len"], entail, unc)
        use_llm = router.route(feat, best_lambda)
        final_pred = llm_pred if use_llm else slm_pred
        row = {
            "Question": q, "Generated Answer": gen, "Ground Truth": gt,
            "SLM": slm_pred, "LLM": llm_pred, "Router Used LLM": int(use_llm), "Final": final_pred,
        }
        if easy_accept is None and gt_label == 1 and slm_pred == 1 and llm_pred == 1 and final_pred == 1:
            row["Case Type"] = "Easy Accept"
            easy_accept = row
        elif easy_reject is None and gt_label == 0 and slm_pred == 0 and llm_pred == 0 and final_pred == 0:
            row["Case Type"] = "Easy Reject"
            easy_reject = row
        elif len(router_rescue) < 2 and slm_pred != gt_label and llm_pred == gt_label and use_llm:
            row["Case Type"] = "Router Rescue"
            router_rescue.append(row)

    final_rows = [r for r in (easy_accept, easy_reject) if r is not None] + router_rescue
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["Case Type", "Question", "Generated Answer", "Ground Truth", "SLM", "LLM", "Router Used LLM", "Final"],
        )
        writer.writeheader()
        writer.writerows(final_rows)
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
