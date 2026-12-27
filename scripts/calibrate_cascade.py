"""Fit the live cascade's thresholds on the 450 RAGTruth development items.

    python scripts/calibrate_cascade.py --samples-dir DIR --scores-dir DIR

Cross-validated estimates of the resulting decisions come from scripts/evaluate_judgments.py.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

import run_validity_benchmark as benchmark
from extract_symmetric import SAMPLES_DIR, SCORES_DIR, write_json
from meta_judge.calibration import OBJECTIVES, fit_log_odds_threshold

SETTINGS = os.path.join(benchmark._ROOT, "src", "meta_judge", "cascade_settings.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-dir", default=SAMPLES_DIR)
    ap.add_argument("--scores-dir", default=SCORES_DIR)
    ap.add_argument("--escalate", type=float, default=0.30, help="share of development items to treat as close calls")
    ap.add_argument("--objective", choices=OBJECTIVES, default="balanced_accuracy")
    ap.add_argument("--out", default=SETTINGS)
    args = ap.parse_args()
    raw, o1, o2 = benchmark.load("ragtruth_dev", "sentence", samples_dir=args.samples_dir,
                                    scores_dir=args.scores_dir)
    y = np.array([s["label"] for s in raw["samples"]])
    l1, l2 = (np.array([benchmark.log_odds(o) for o in outs]) for outs in (o1, o2))
    t1, t2 = (fit_log_odds_threshold(l, y, args.objective) for l in (l1, l2))
    margin = float(np.quantile(np.abs(l1 - t1), args.escalate))
    write_json(args.out, {
        "tier1_threshold": round(t1, 4), "tier2_threshold": round(t2, 4), "escalation_margin": round(margin, 4),
        "objective": args.objective, "close_calls_share": args.escalate,
        "calibrated_on": "RAGTruth development sample, 450 items, sentence-level input",
    }, indent=2)
    print(f"tier1 {t1:.3f}, tier2 {t2:.3f}, margin {margin:.3f}")


if __name__ == "__main__":
    main()
