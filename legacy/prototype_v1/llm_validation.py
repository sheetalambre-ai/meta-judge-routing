import json
import os
import requests
import numpy as np
from data import prepare_data
from rag import Retriever, Generator, RAG
from metrics import f1_score, is_answer_correct

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "mistral"

# -------------------------
# REAL LLM (MISTRAL)
# -------------------------
def call_mistral(q, ctx, ans):
    prompt = f"""
You are an evaluator.

Question: {q}
Context: {" ".join(ctx[:3])[:500]}
Answer: {ans}

Is the answer correct? Reply ONLY with YES or NO.
"""

    try:
        res = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=30
        )
        res.raise_for_status()
        raw_text = res.json()["response"].strip().lower()
    except Exception as e:
        raise RuntimeError(f"Ollama call failed for model={MODEL}: {e}") from e

    if raw_text.startswith("yes"):
        return 1
    if raw_text.startswith("no"):
        return 0
    raise RuntimeError(f"Unparseable Ollama response (expected YES/NO): {raw_text!r}")


# -------------------------
# PROXY LLM (YOUR CURRENT)
# -------------------------
def proxy_llm(ans, ctx):
    return int(f1_score(ans, " ".join(ctx)) > 0.5)


# -------------------------
# MAIN VALIDATION
# -------------------------
def validate(num_samples=100, seed=42):

    print(f"\n🚀 Running LLM validation on {num_samples} samples\n")

    train, val, test, corpus = prepare_data(seed)

    retriever = Retriever()
    retriever.build_index(corpus)

    rag = RAG(retriever, Generator())

    data = test[:num_samples]

    proxy_preds = []
    real_preds = []
    gt_labels = []

    for i, item in enumerate(data):

        q = item["question"]
        gt = item["answer"]

        out = rag.forward(q)

        proxy = proxy_llm(out["ans"], out["ctx"])
        real = call_mistral(q, out["ctx"], out["ans"])

        gt_label = is_answer_correct(out["ans"], gt)

        proxy_preds.append(proxy)
        real_preds.append(real)
        gt_labels.append(gt_label)

        if (i+1) % 10 == 0:
            print(f"{i+1}/{num_samples} done")

    proxy_preds = np.array(proxy_preds)
    real_preds = np.array(real_preds)
    gt_labels = np.array(gt_labels)

    # -------------------------
    # METRICS
    # -------------------------
    agreement = np.mean(proxy_preds == real_preds)

    proxy_acc = np.mean(proxy_preds == gt_labels)
    real_acc = np.mean(real_preds == gt_labels)

    # -------------------------
    # PRINT TABLE
    # -------------------------
    print("\n===== VALIDATION RESULTS =====\n")

    print(f"Agreement (Proxy vs Mistral): {agreement:.3f}")
    print(f"Proxy Accuracy: {proxy_acc:.3f}")
    print(f"Mistral Accuracy: {real_acc:.3f}")

    # -------------------------
    # SAVE JSON (for paper)
    # -------------------------
    result = {
        "samples": num_samples,
        "agreement": float(agreement),
        "proxy_accuracy": float(proxy_acc),
        "mistral_accuracy": float(real_acc)
    }

    os.makedirs("results", exist_ok=True)
    out_path = "results/corrected_llm_validation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\nSaved to {out_path}\n")


if __name__ == "__main__":
    validate(num_samples=100)