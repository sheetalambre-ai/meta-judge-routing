"""Compute the two encoder features the routers use, exactly as the v2 pipeline did.

The cross-encoder logit and bi-encoder cosine compare the claim with the first 320 words of the
document. They are router inputs, not judges, and run on the CPU.

    python scripts/extract_encoders.py --datasets ragtruth_dev
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from extract_symmetric import SAMPLES_DIR, SCORES_DIR, SOURCES, write_json
from meta_judge.features import compute_bi_encoder_cosines, compute_cross_encoder_logits
from meta_judge.judges import resolve_model_path

MAX_WORDS = 320
MODELS = {"ce_logits": "cross-encoder/ms-marco-MiniLM-L-6-v2", "bi_cosines": "BAAI/bge-small-en-v1.5"}


def encoders_path(name, scores_dir=SCORES_DIR):
    return os.path.join(scores_dir, f"{name}.encoders.json")


def load_encoders(name, sample_ids, scores_dir=SCORES_DIR):
    """Return {"ce_logits", "bi_cosines"} arrays aligned with `sample_ids`."""
    with open(encoders_path(name, scores_dir), encoding="utf-8") as f:
        saved = json.load(f)
    if saved["sample_ids"] != list(sample_ids):
        raise ValueError(f"{name}: encoder features and samples list different items")
    return {feature: np.array(saved[feature], float) for feature in MODELS}


def score_encoders(documents, claims):
    """Both features, in input order. Sorting by length only saves padding."""
    documents = [" ".join(d.split()[:MAX_WORDS]) for d in documents]
    order = sorted(range(len(documents)), key=lambda i: len(documents[i]) + len(claims[i]))
    logits = np.zeros(len(documents))
    logits[order] = compute_cross_encoder_logits(
        [documents[i] for i in order], [claims[i] for i in order], model_id=MODELS["ce_logits"])
    cosines = compute_bi_encoder_cosines(documents, claims, model_id=MODELS["bi_cosines"])
    return {"ce_logits": logits.tolist(), "bi_cosines": [float(x) for x in cosines]}


def main(argv=None, sources=None) -> None:
    sources = sources or SOURCES
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(sources), choices=list(sources))
    ap.add_argument("--samples-dir", default=SAMPLES_DIR)
    ap.add_argument("--scores-dir", default=SCORES_DIR)
    args = ap.parse_args(argv)
    for name in args.datasets:
        with open(os.path.join(args.samples_dir, sources[name][0]), encoding="utf-8") as f:
            raw = json.load(f)
        start = time.perf_counter()
        features = score_encoders([s["document"] for s in raw["samples"]], raw["eval_claims"])
        wall = time.perf_counter() - start
        write_json(encoders_path(name, args.scores_dir), {
            "dataset": name, "max_words": MAX_WORDS, "wall_s": round(wall, 2),
            "model_paths": {feature: resolve_model_path(m) for feature, m in MODELS.items()},
            "sample_ids": [s["sample_id"] for s in raw["samples"]], **features,
        })
        print(f"{name}/encoders: {len(raw['samples'])} items in {wall:.0f}s", flush=True)


if __name__ == "__main__":
    main()
