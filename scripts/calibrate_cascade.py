"""Fit the live cascade's thresholds on the 450 RAGTruth development items.

    python scripts/calibrate_cascade.py --samples-dir DIR --scores-dir DIR

The held-out estimate of this rule is the `confidence_thr_centred` row of the benchmark. The agreement
printed here is measured on the calibration data itself, so it is optimistic and is not a result.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

import run_validity_benchmark as benchmark
from extract_symmetric import SAMPLES_DIR, SCORES_DIR, write_json
from meta_judge.calibration import OptimalThresholdCalibrator, TemperatureScaler
from meta_judge.pipeline import _binary_logits_from_out

SETTINGS = os.path.join(benchmark._ROOT, "src", "meta_judge", "cascade_settings.json")


def fit_threshold(log_odds, y):
    scaler = TemperatureScaler().fit(log_odds, y)
    t = OptimalThresholdCalibrator("accuracy").fit(scaler.transform(log_odds), y).threshold
    return float(scaler.temperature * np.log(t / (1 - t)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-dir", default=SAMPLES_DIR)
    ap.add_argument("--scores-dir", default=SCORES_DIR)
    ap.add_argument("--escalate", type=float, default=0.30, help="share of development items to escalate")
    ap.add_argument("--out", default=SETTINGS)
    args = ap.parse_args()
    raw, o1, o2 = benchmark.load_v3("ragtruth_dev", "sentence", samples_dir=args.samples_dir,
                                    scores_dir=args.scores_dir)
    y = np.array([s["label"] for s in raw["samples"]])
    l1, l2 = (np.array([_binary_logits_from_out(o) for o in outs]) for outs in (o1, o2))
    t1, t2 = fit_threshold(l1, y), fit_threshold(l2, y)
    margin = float(np.quantile(np.abs(l1 - t1), args.escalate))
    escalated = np.abs(l1 - t1) < margin
    verdict = np.where(escalated, l2 >= t2, l1 >= t1)
    write_json(args.out, {
        "tier1_threshold": round(t1, 4), "tier2_threshold": round(t2, 4), "escalation_margin": round(margin, 4),
        "calibrated_on": "RAGTruth development sample, 450 items, sentence-level input",
        "escalated_share": round(float(escalated.mean()), 3),
    }, indent=2)
    print(f"tier1 {t1:.3f}, tier2 {t2:.3f}, margin {margin:.3f}, escalated {escalated.mean():.1%}, "
          f"in-sample accuracy {(verdict == y).mean():.4f} (optimistic)")


if __name__ == "__main__":
    main()
