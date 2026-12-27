"""Generate corrected routing behavior figure without overwriting historical PNGs.

Audit fix: Wrapped in `main()`, uses canonical `predict_from_scores`, and saves
into `results/figures/corrected_fig_routing_behavior.png`.
"""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cache_utils import load_cache
from data import prepare_data
from judges import LLMJudge, NLIJudge, Router
from rag import Generator, RAG, Retriever


def main(
    input_json: str = "results/corrected_full_results.json",
    out_png: str = "results/figures/corrected_fig_routing_behavior.png",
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

    with open(input_json, "r", encoding="utf-8") as f:
        df = pd.DataFrame(json.load(f))
    best_lambda = float(df[df["method"] == "best_final"].iloc[0]["lambda"])

    router = Router(mode="sadr", cost_penalty=0.0, random_state=seed)
    router.fit(train, rag, slm, llm, rag_cache, slm_cache)

    entails, uncerts, routes = [], [], []
    for item in test:
        q = item["question"]
        out = rag.forward(q)
        e, u = slm.score_batch([q], [out["ctx"]], [out["ans"]])
        e, u = float(e[0]), float(u[0])
        feat = router.feat(out["sims"], out["ans_len"], e, u)
        routes.append(int(router.route(feat, best_lambda)))
        entails.append(e)
        uncerts.append(u)

    entails_a, uncerts_a, routes_a = map(np.array, (entails, uncerts, routes))
    rng = np.random.default_rng(seed)
    ej = entails_a + rng.normal(0, 0.005, size=len(entails_a))
    uj = uncerts_a + rng.normal(0, 0.005, size=len(uncerts_a))

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.figure(figsize=(6, 5))
    plt.scatter(ej[routes_a == 0], uj[routes_a == 0], label="SLM Route", alpha=0.7, s=25)
    plt.scatter(ej[routes_a == 1], uj[routes_a == 1], label="LLM Route", alpha=0.8, s=30)
    plt.xlabel("Entailment Score (Corrected Index)")
    plt.ylabel("Uncertainty (1 - max prob)")
    plt.title("Routing Decisions (SADR Signed Advantage)")
    plt.legend(frameon=True)
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
