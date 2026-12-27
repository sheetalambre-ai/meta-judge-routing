"""Score samples with identical, untruncated inputs for both judges.

Reads sample files (never modified) and writes raw per-pair logits, so any aggregation can be
re-run offline.

    python scripts/extract_symmetric.py --estimate          # workload only, no model scoring
    python scripts/extract_symmetric.py --judge nli
    python scripts/extract_symmetric.py --judge minicheck
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

import numpy as np

from meta_judge.validity import split_claim_sentences, token_window_chunks

# dataset name -> (sample file, claim conditions)
SOURCES = {
    "ragtruth_dev": ("ragtruth.json", ("sentence", "whole")),
    "halueval_qa": ("pilot_halueval_qa.json", ("whole",)),
    "fixed_rag_qa": ("pilot_fixed_rag_qa.json", ("whole",)),
}
SAMPLES_DIR = os.path.join(_ROOT, "cache", "extracted")
SCORES_DIR = os.path.join(_ROOT, "cache", "extracted_v3")
NLI_ID = "MoritzLaurer/deberta-v3-base-mnli-fever-anli"
LOGIT_ORDER = {"nli": ["entail", "neutral", "contra"], "minicheck": ["unsupported", "supported"]}
# Measured on an RTX 3050 Laptop 6GB with float16 autocast, batch size 8, sentence-level RAGTruth
PAIRS_PER_SECOND = {"nli": 34.0, "minicheck": 11.0}


def build_pairs(sample_path, conditions, tokenizer):
    """Return samples and (item index, condition, sentence index, chunk, claim) tuples."""
    with open(sample_path, encoding="utf-8") as f:
        raw = json.load(f)
    pairs = []
    for i, (sample, claim) in enumerate(zip(raw["samples"], raw["eval_claims"])):
        for condition in conditions:
            units = split_claim_sentences(claim) if condition == "sentence" else [claim]
            for k, unit in enumerate(units):
                for chunk in token_window_chunks(sample["document"], unit, tokenizer):
                    pairs.append((i, condition, k, chunk, unit))
    return raw["samples"], pairs


def load_judge(name):
    """Return the judge and the model's column order for `LOGIT_ORDER[name]`."""
    from meta_judge.judges import MiniCheckJudge, NLIJudge

    if name == "nli":
        judge = NLIJudge(local_files_only=True)
        idx = judge.label_indices
        return judge, [idx["entailment"], idx["neutral"], idx["contradiction"]]
    judge = MiniCheckJudge(local_files_only=True)
    return judge, [judge.neg_idx, judge.pos_idx]


def score_pairs(judge, columns, pairs, batch_size):
    """Return logits, token counts and the number of truncated pairs, in the order of `pairs`."""
    import torch

    use_amp = str(judge.device).startswith("cuda")
    by_length = sorted(range(len(pairs)), key=lambda j: len(pairs[j][3]) + len(pairs[j][4]))
    logits = np.zeros((len(pairs), len(columns)))
    tokens = np.zeros(len(pairs), dtype=int)
    n_truncated = 0
    for start in range(0, len(by_length), batch_size):
        idx = by_length[start:start + batch_size]
        chunks, claims = [pairs[j][3] for j in idx], [pairs[j][4] for j in idx]
        full = judge.tokenizer(chunks, claims, truncation=False)["input_ids"]
        n_truncated += sum(len(ids) > judge.max_length for ids in full)
        enc = judge.tokenizer(chunks, claims, return_tensors="pt", padding=True, truncation=True,
                              max_length=judge.max_length).to(judge.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            batch = judge.model(**enc).logits.float().cpu().numpy()
        if not np.isfinite(batch).all():
            raise RuntimeError(f"Non-finite logits in the batch starting at {start}")
        logits[idx] = batch[:, columns]
        tokens[idx] = enc["attention_mask"].sum(1).cpu().numpy()
    return logits, tokens, n_truncated


def write_json(path, obj, **kwargs):
    """Write atomically, so an interrupted run never leaves a partial file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, **kwargs)
    os.replace(path + ".tmp", path)


def main(argv=None, sources=None) -> None:
    sources = sources or SOURCES
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(sources), choices=list(sources))
    ap.add_argument("--judge", choices=tuple(LOGIT_ORDER))
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--samples-dir", default=SAMPLES_DIR)
    ap.add_argument("--scores-dir", default=SCORES_DIR)
    args = ap.parse_args(argv)
    if not args.judge and not args.estimate:
        ap.error("--judge is required unless --estimate is given")

    from transformers import AutoTokenizer
    from meta_judge.judges import resolve_model_path

    # One shared tokenizer decides the chunks, so both judges receive the same text.
    tokenizer = AutoTokenizer.from_pretrained(resolve_model_path(NLI_ID), local_files_only=True)
    work = {}
    for name in args.datasets:
        file_name, conditions = sources[name]
        samples, pairs = build_pairs(os.path.join(args.samples_dir, file_name), conditions, tokenizer)
        work[name] = samples, pairs
        eta = ", ".join(f"{j} ~{len(pairs) / r / 60:.1f} min" for j, r in PAIRS_PER_SECOND.items())
        print(f"{name}: {len(samples)} samples, {len(pairs)} pairs ({eta}; API cost $0)", flush=True)
    if args.estimate:
        return

    judge, columns = load_judge(args.judge)
    for name, (samples, pairs) in work.items():
        start = time.perf_counter()
        logits, tokens, n_truncated = score_pairs(judge, columns, pairs, args.batch_size)
        wall = time.perf_counter() - start
        write_json(os.path.join(args.scores_dir, f"{name}.{args.judge}.json"), {
            "dataset": name, "judge": args.judge, "model_path": judge.tokenizer.name_or_path,
            "logit_order": LOGIT_ORDER[args.judge],
            "wall_s": round(wall, 2), "n_pairs": len(pairs), "n_pairs_truncated": int(n_truncated),
            "sample_ids": [s["sample_id"] for s in samples],
            "pairs": [list(p[:3]) for p in pairs],
            "tokens": tokens.tolist(), "logits": np.round(logits, 5).tolist(),
        })
        print(f"{name}/{args.judge}: {len(pairs)} pairs in {wall:.0f}s, truncated pairs: {n_truncated}", flush=True)


if __name__ == "__main__":
    main()
