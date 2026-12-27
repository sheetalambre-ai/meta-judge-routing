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

from meta_judge.scoring import LOGIT_ORDER, load_judge, model_path, score_pairs
from meta_judge.validity import split_claim_sentences, token_window_chunks

# dataset name -> (sample file, claim conditions)
SOURCES = {
    "ragtruth_dev": ("ragtruth.json", ("sentence", "whole")),
    "halueval_qa": ("pilot_halueval_qa.json", ("whole",)),
    "fixed_rag_qa": ("pilot_fixed_rag_qa.json", ("whole",)),
}
SAMPLES_DIR = os.path.join(_ROOT, "cache", "extracted")
SCORES_DIR = os.path.join(_ROOT, "cache", "extracted_v3")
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

    # One shared tokenizer decides the chunks, so both judges receive the same text.
    tokenizer = AutoTokenizer.from_pretrained(model_path("nli"), local_files_only=True)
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
