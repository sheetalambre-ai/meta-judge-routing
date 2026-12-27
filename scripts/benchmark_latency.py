"""Measure real single-request latency: Tier 1 alone, Tier 2 alone and the cascade.

    python scripts/benchmark_latency.py --samples-dir DIR --items 45

Each item is checked on its own after a warm-up, as a service would see it. Modes are interleaved so
that heat or background load affects all of them. Development items only; labels are not used.
"""

from __future__ import annotations

import argparse
import os
import platform

import numpy as np
import torch

from extract_symmetric import SAMPLES_DIR, _ROOT, write_json
from meta_judge.cascade import MODES, Cascade
from run_validity_benchmark import _read


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples-dir", default=SAMPLES_DIR)
    ap.add_argument("--items", type=int, default=45)
    ap.add_argument("--out", default=os.path.join(_ROOT, "data", "results", "latency.json"))
    args = ap.parse_args()
    samples = _read(os.path.join(args.samples_dir, "ragtruth.json"))["samples"]
    rng = np.random.default_rng(0)
    chosen = [samples[i] for i in rng.choice(len(samples), args.items, replace=False)]
    cascade = Cascade(download=False)
    for mode in MODES[1:] * 3:
        cascade.check(chosen[0]["document"], chosen[0]["claim"], mode)
    runs = {mode: [] for mode in MODES}
    for k, sample in enumerate(chosen):
        for mode in np.roll(MODES, k):
            runs[mode].append(cascade.check(sample["document"], sample["claim"], str(mode)))
    ms = {mode: np.array([v.latency_ms for v in verdicts]) for mode, verdicts in runs.items()}
    out = {
        "n_items": args.items, "escalated_share": float(np.mean([v.escalated for v in runs["cascade"]])),
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else platform.processor(),
        "latency_ms": {m: {"mean": round(float(v.mean()), 1), "median": round(float(np.median(v)), 1),
                           "p95": round(float(np.quantile(v, 0.95)), 1)} for m, v in ms.items()},
        "cascade_mean_over_tier2_mean": round(float(ms["cascade"].mean() / ms["tier2"].mean()), 3),
    }
    write_json(args.out, out, indent=2)
    print(out)


if __name__ == "__main__":
    main()
