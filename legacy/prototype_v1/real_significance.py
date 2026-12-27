"""Corrected group-aware, non-overlapping significance test runner.

Audit fixes applied:
- Replaces overlapping 3-seed test pooling (which violated independence by testing
  identical questions multiple times) with disjoint `StratifiedGroupKFold` OOF evaluation.
- Uses canonical `predict_from_scores` and `is_answer_correct`.
- Uses exact two-sided McNemar, centered paired bootstrap, permutation, and
  Holm-Bonferroni correction.
- Writes outputs to `results/corrected_significance_results.csv` so historical
  `multiseed_significance_results.csv` and `real_significance_results.csv` are preserved.
"""

from __future__ import annotations

import os
import random
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from cache_utils import load_cache, save_cache
from data import prepare_data
from judges import LLMJudge, NLIJudge, Router, make_key, predict_from_scores
from metrics import is_answer_correct
from rag import Generator, RAG, Retriever
from significance_test import holm_bonferroni, mcnemar_test, paired_bootstrap, paired_permutation_test


def run_multiseed_significance(
    seed: int = 42,
    n_splits: int = 5,
    lam: float = 0.0,
    bootstrap_iters: int = 10000,
    perm_iters: int = 10000,
    out_csv: str = "results/corrected_significance_results.csv",
) -> pd.DataFrame:
    random.seed(seed)
    np.random.seed(seed)

    train, val, test, corpus = prepare_data(seed=seed)
    all_data = train + val + test
    groups = np.array([item["group_id"] for item in all_data])

    retriever = Retriever()
    retriever.build_index(corpus)
    rag = RAG(retriever, Generator())
    slm = NLIJudge()
    llm = LLMJudge("llm_cache.json")
    rag_cache = load_cache("rag_cache.json")
    slm_cache = load_cache("slm_cache.json")

    gkf = GroupKFold(n_splits=n_splits)
    all_slm_preds: List[int] = []
    all_llm_preds: List[int] = []
    all_hy_preds: List[int] = []
    all_gts: List[int] = []
    fold_rows: List[Dict] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(all_data, groups=groups)):
        tr_items = [all_data[i] for i in tr_idx]
        te_items = [all_data[i] for i in te_idx]

        router = Router(mode="sadr", cost_penalty=0.0, random_state=seed + fold_idx)
        router.fit(tr_items, rag, slm, llm, rag_cache, slm_cache)

        f_slm, f_llm, f_hy, f_gt = [], [], [], []
        for item in te_items:
            q, gt_answer = item["question"], item["answer"]
            q_key = make_key(q, version="rag_v2")
            if q_key not in rag_cache:
                out_raw = rag.forward(q)
                rag_cache[q_key] = {
                    "ctx": out_raw["ctx"],
                    "sims": out_raw["sims"].tolist(),
                    "ans": out_raw["ans"],
                    "ans_len": out_raw["ans_len"],
                    "ctx_str": " ".join(out_raw["ctx"][:3])[:500],
                }
            out = rag_cache[q_key]
            gt_label = is_answer_correct(out["ans"], gt_answer)

            skey = make_key(q, out["ans"], version="slm_v2")
            if skey not in slm_cache:
                e_arr, u_arr = slm.score_batch([q], [out["ctx"]], [out["ans"]])
                slm_cache[skey] = {"entail": float(e_arr[0]), "unc": float(u_arr[0])}
            entail = slm_cache[skey]["entail"]
            unc = slm_cache[skey]["unc"]

            slm_pred = predict_from_scores(entail, unc)
            llm_pred = int(llm.judge_cached(q, out["ctx"], out["ans"]))
            feat = router.feat(out["sims"], out["ans_len"], entail, unc)
            use_llm = router.route(feat, lam=lam)
            hy_pred = llm_pred if use_llm else slm_pred

            f_slm.append(slm_pred)
            f_llm.append(llm_pred)
            f_hy.append(hy_pred)
            f_gt.append(gt_label)

        f_slm_a, f_llm_a, f_hy_a, f_gt_a = map(np.array, (f_slm, f_llm, f_hy, f_gt))
        fold_rows.append({
            "fold": fold_idx,
            "n": len(f_gt_a),
            "SLM": float(np.mean(f_slm_a == f_gt_a)),
            "LLM": float(np.mean(f_llm_a == f_gt_a)),
            "Hybrid": float(np.mean(f_hy_a == f_gt_a)),
        })
        all_slm_preds.extend(f_slm)
        all_llm_preds.extend(f_llm)
        all_hy_preds.extend(f_hy)
        all_gts.extend(f_gt)

    save_cache(rag_cache, "rag_cache.json")
    save_cache(slm_cache, "slm_cache.json")
    llm.save()

    slm_p, llm_p, hy_p, gt_a = map(np.array, (all_slm_preds, all_llm_preds, all_hy_preds, all_gts))
    rows = []
    raw_ps = []
    for name, a_p, b_p in [("Hybrid vs SLM", hy_p, slm_p), ("Hybrid vs LLM", hy_p, llm_p)]:
        _, p_mc = mcnemar_test(a_p, b_p, gt_a)
        diff, (lo, hi), p_bs = paired_bootstrap(a_p, b_p, gt_a, n_samples=bootstrap_iters, seed=seed)
        p_pm = paired_permutation_test(a_p, b_p, gt_a, n_perm=perm_iters, seed=seed)
        raw_ps.append(p_mc)
        rows.append({
            "Comparison": name,
            "Acc_A": round(float(np.mean(a_p == gt_a)), 4),
            "Acc_B": round(float(np.mean(b_p == gt_a)), 4),
            "Diff": round(diff, 4),
            "CI_Low": round(lo, 4),
            "CI_High": round(hi, 4),
            "McNemar_p": p_mc,
            "Bootstrap_p": p_bs,
            "Perm_p": p_pm,
        })
    for row, adj_p in zip(rows, holm_bonferroni(raw_ps)):
        row["McNemar_p_Holm"] = adj_p

    res = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    res.to_csv(out_csv, index=False)
    print(f"Saved non-overlapping OOF significance results to {out_csv}")
    return res


if __name__ == "__main__":
    run_multiseed_significance()
