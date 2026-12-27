"""Reproduce the main development result on a CPU, from saved judge scores.

    python scripts/reproduce.py

1. Downloads RAGTruth at the pinned revision (about 20 MB) and redraws the 450 development items.
2. Combines them with the judge logits in data/dev_scores/, which contain no dataset text.
3. Refits every router over 10 cross-validation seeds, then compares every accuracy, AUROC and interval
   with the committed result.

To recompute the judge logits as well, see "Rescore from scratch" in the README.
"""

from __future__ import annotations

import argparse
import os
import tempfile

os.environ.setdefault("HF_DATASETS_OFFLINE", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

import run_validity_benchmark as benchmark
from build_holdout import PROTOCOL, read_json
from extract_symmetric import _ROOT, write_json
from meta_judge.data import build_eval_claim
from ragtruth_source import development_samples

SCORES = os.path.join(_ROOT, "data", "dev_scores")
EXPECTED = os.path.join(_ROOT, "data", "results", "ragtruth_dev.sentence.encoders.json")
COMPARED = ("accuracy", "auroc", "vs_best_static", "primary_vs_routers")


def write_samples(folder):
    """Write the development samples in the layout the benchmark reads."""
    samples = development_samples(read_json(PROTOCOL)["sampling"]["dataset_revision"])
    write_json(os.path.join(folder, "ragtruth.json"), {
        "samples": [vars(s) for s in samples], "eval_claims": [build_eval_claim(s) for s in samples]})
    return len(samples)


def differences(expected, actual, name=""):
    """Yield (name, absolute difference) for every number in `expected`."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            yield from differences(value, actual[key], f"{name}/{key}")
    else:
        yield name, abs(expected - actual)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-out", help="only write the development samples to this folder")
    ap.add_argument("--tolerance", type=float, default=0.005, help="largest allowed difference")
    args = ap.parse_args()
    if args.samples_out:
        print(write_samples(args.samples_out), "development samples written")
        return
    with tempfile.TemporaryDirectory() as folder:
        print(write_samples(folder), "development samples rebuilt from the dataset", flush=True)
        result = benchmark.run("sentence", True, folder, SCORES, folder)
    expected = read_json(EXPECTED)
    gaps = [gap for part in COMPARED for gap in differences(expected[part], result[part], part)]
    name, gap = max(gaps, key=lambda g: g[1])
    print(f"{len(gaps)} numbers compared with the committed result. Largest difference: {gap:.6f} ({name})")
    if not gap <= args.tolerance:
        raise SystemExit("DOES NOT REPRODUCE")


if __name__ == "__main__":
    main()
