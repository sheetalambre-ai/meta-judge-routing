"""How do the learned routers change with more training data? Development items only, exploratory.

    python scripts/learning_curve.py --samples-dir DIR --share 0.5

Only router training groups are dropped. The calibration part is unchanged, so both judges, the
baselines and the confidence rule are identical at every size.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

import run_validity_benchmark as benchmark
from extract_encoders import load_encoders
from extract_symmetric import SAMPLES_DIR, _ROOT, write_json
from meta_judge.data import VerificationSample, make_group_kfold_splits
from meta_judge.validity import cluster_bootstrap_ci

SCORES = os.path.join(_ROOT, "data", "dev_scores")
OUT = os.path.join(_ROOT, "data", "results", "learning_curve.json")
TIER2 = "static:tier2_tuned"


def shrink(folds, groups, share, rng):
    """Keep a random `share` of the training groups in every fold."""
    for fold in folds:
        train = np.asarray(fold["train"])
        names = rng.permutation(np.unique(groups[train]))
        kept = names[:max(1, round(share * len(names)))]
        yield {**fold, "train": train[np.isin(groups[train], kept)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-dir", default=SAMPLES_DIR)
    ap.add_argument("--share", type=float, required=True)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    raw, o1, o2 = benchmark.load_v3("ragtruth_dev", "sentence", samples_dir=args.samples_dir, scores_dir=SCORES)
    stages = load_encoders("ragtruth_dev", [s["sample_id"] for s in raw["samples"]], SCORES)
    samples = [VerificationSample(**s) for s in raw["samples"]]
    groups = np.array([s.group_id for s in samples])
    cfg = benchmark._read(os.path.join(_ROOT, "configs", "validity_protocol.json"))["evaluation"]
    sizes = []

    def folds(seed):
        full = make_group_kfold_splits(samples, cfg["cv"]["n_splits"], cfg["cv"]["cal_frac"], seed)
        for fold in shrink(full, groups, args.share, np.random.default_rng(1000 + seed)):
            sizes.append(len(fold["train"]))
            yield fold

    A = benchmark.evaluate(samples, raw["eval_claims"], o1, o2, cfg, stages, folds)["A"]
    budget = cfg["primary_budget"]
    row = {"train_items": round(float(np.mean(sizes))), "vs_tier2": {
        name: cluster_bootstrap_ci(A[f"{name}@{budget}"] - A[TIER2], groups, cfg["n_boot"])
        for name in benchmark.ROUTERS}}
    saved = benchmark._read(args.out) if os.path.exists(args.out) else {}
    write_json(args.out, {**saved, str(args.share): row}, indent=1)
    print(args.share, row["train_items"], {k: round(v["diff"], 4) for k, v in row["vs_tier2"].items()})


if __name__ == "__main__":
    main()
