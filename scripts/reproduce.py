"""Reproduce the development results on a CPU, from saved judge scores.

    python scripts/reproduce.py

1. Downloads RAGTruth at the pinned revision (about 20 MB) and redraws the 450 development items.
2. Combines them with the judge logits in data/dev_scores/, which contain no dataset text.
3. Refits every router over 10 cross-validation seeds, for both threshold objectives, and every version of
   the live tool's decision rule. Also re-evaluates the saved stress-test scores.
4. Compares every number with the committed results.

To recompute the judge logits as well, see "Rescore from scratch" in the README.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("HF_DATASETS_OFFLINE", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

import run_validity_benchmark as benchmark
import evaluate_judgments
import stress_test
from build_holdout import PROTOCOL, read_json
from extract_symmetric import _ROOT, write_json
from meta_judge.data import build_eval_claim
from ragtruth_source import development_samples

SCORES = os.path.join(_ROOT, "data", "dev_scores")
RESULTS = os.path.join(_ROOT, "data", "results")
ROUTING = ("accuracy", "auroc", "vs_best_static", "primary_vs_routers")


def routing(folder, objective):
    return benchmark.run("sentence", True, folder, SCORES, folder, objective=objective)


def saved_stress_test():
    return stress_test.evaluate(read_json(stress_test.SCORES))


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
    elif isinstance(expected, (int, float)):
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
        with ProcessPoolExecutor(3) as pool:
            jobs = {
                "ragtruth_dev.sentence.encoders": (ROUTING, pool.submit(routing, folder, "accuracy")),
                "ragtruth_dev.sentence.encoders.balanced": (ROUTING + ("balanced",),
                                                            pool.submit(routing, folder, "balanced_accuracy")),
                "judgment_semantics": (None, pool.submit(evaluate_judgments.run, folder)),
                "stress_test": (None, pool.submit(saved_stress_test)),
            }
            results = {name: (parts, job.result()) for name, (parts, job) in jobs.items()}
    failed = False
    for file, (parts, result) in results.items():
        expected = read_json(os.path.join(RESULTS, file + ".json"))
        gaps = [gap for part in parts or expected for gap in differences(expected[part], result[part], part)]
        name, gap = max(gaps, key=lambda g: g[1])
        print(f"{file}: {len(gaps)} numbers compared. Largest difference: {gap:.6f} ({name})")
        failed |= not gap <= args.tolerance
    if failed:
        raise SystemExit("DOES NOT REPRODUCE")


if __name__ == "__main__":
    main()
