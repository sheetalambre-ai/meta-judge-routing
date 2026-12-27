"""Reproduce the main development result on a CPU, from saved judge scores.

    python scripts/reproduce.py

1. Downloads RAGTruth at the pinned revision (about 20 MB) and redraws the 450 development items.
2. Combines them with the judge logits in data/dev_scores/, which contain no dataset text.
3. Refits every router over 10 cross-validation seeds and compares with the committed result.

To recompute the judge logits as well, see "Rescore from scratch" in the README.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

os.environ.setdefault("HF_DATASETS_OFFLINE", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

from extract_features import build_eval_claim
from extract_symmetric import _ROOT, write_json
from run_validity_benchmark import _read
from verify_caches import FIELDS, rebuild_ragtruth

SCORES = os.path.join(_ROOT, "data", "dev_scores")
EXPECTED = os.path.join(_ROOT, "data", "results", "ragtruth_dev.sentence.encoders.json")


def write_samples(folder):
    """Write the development samples in the layout the benchmark reads."""
    samples = rebuild_ragtruth()
    rows = [{**{f: getattr(s, f) for f in FIELDS}, "dataset": s.dataset, "meta": s.meta} for s in samples]
    write_json(os.path.join(folder, "ragtruth.json"), {
        "dataset": "ragtruth_dev", "samples": rows, "stages": {},
        "eval_claims": [build_eval_claim(s) for s in samples]})
    return len(rows)


def largest_gap(a, b):
    return max(abs(a["accuracy"][k] - v) for k, v in b["accuracy"].items())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-out", help="only write the development samples to this folder")
    ap.add_argument("--tolerance", type=float, default=0.005, help="allowed accuracy difference")
    args = ap.parse_args()
    if args.samples_out:
        print(write_samples(args.samples_out), "development samples written")
        return
    with tempfile.TemporaryDirectory() as folder:
        print(write_samples(folder), "development samples rebuilt from the dataset", flush=True)
        script = os.path.join(_ROOT, "scripts", "run_validity_benchmark.py")
        subprocess.run([sys.executable, script, "ragtruth_dev", "--inputs", "sentence", "--encoders", "--samples-dir",
                        folder, "--scores-dir", SCORES, "--results-dir", folder], check=True)
        gap = largest_gap(_read(os.path.join(folder, os.path.basename(EXPECTED))), _read(EXPECTED))
    print(f"largest accuracy difference from the committed result: {gap:.6f}")
    if gap > args.tolerance:
        raise SystemExit("DOES NOT REPRODUCE")


if __name__ == "__main__":
    main()
