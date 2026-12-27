"""Draw docs/images/results.png from the committed result files. Run: python scripts/make_figure.py"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from extract_symmetric import _ROOT
from run_validity_benchmark import _read

RESULTS = os.path.join(_ROOT, "data", "results")
OUT = os.path.join(_ROOT, "docs", "images", "results.png")
INK, MUTED, GRID, AXIS = "#191919", "#5f5f5f", "#e7e7e7", "#c2c2c2"
SERIES = {  # router -> (label, color, marker)
    "cascade_routing": ("Cascade Routing", "#257de0", "o"),
    "sadr_gbdt": ("SADR", "#f47230", "s"),
    "confidence_thr_centred": ("Confidence", "#00b894", "^"),
}


def style(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=12)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)


def main() -> None:
    accuracy = _read(os.path.join(RESULTS, "ragtruth_dev.sentence.encoders.json"))["accuracy"]
    curve = _read(os.path.join(RESULTS, "learning_curve.json"))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), facecolor="white")

    shares = [0, 10, 20, 30, 50, 100]
    tier1, tier2 = accuracy["static:tier1_tuned"], accuracy["static:tier2_tuned"]
    for key, (label, color, marker) in SERIES.items():
        ys = [tier1] + [accuracy[f"{key}@{b}"] for b in (0.1, 0.2, 0.3, 0.5)] + [tier2]
        left.plot(shares, [100 * y for y in ys], color=color, marker=marker, markersize=7, linewidth=2,
                  markeredgecolor="white", markeredgewidth=1.2, label=label)
    ys = [tier1] + [accuracy[f"random@{b}"] for b in (0.1, 0.2, 0.3, 0.5)] + [tier2]
    left.plot(shares, [100 * y for y in ys], color="#9c9c9c", linewidth=2, linestyle="--", label="Random")
    left.axhline(100 * tier2, color=INK, linewidth=1)
    left.text(1, 100 * tier2 + 0.15, "Tier 2 on everything", color=INK, fontsize=9, va="bottom")
    style(left, "Accuracy (%) by share of items sent to Tier 2")
    left.set_xlabel("Items escalated (%)", color=MUTED)
    left.set_xticks(shares)
    left.set_ylim(66, 74.2)
    left.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")

    points = sorted(curve.values(), key=lambda row: row["train_items"])
    for offset, (key, (label, color, marker)) in zip((-5, 0, 5), SERIES.items()):
        ci = [row["vs_tier2"][key] for row in points]
        mid = [100 * c["diff"] for c in ci]
        error = [[m - 100 * c["ci_low"] for m, c in zip(mid, ci)], [100 * c["ci_high"] - m for m, c in zip(mid, ci)]]
        right.errorbar([row["train_items"] + offset for row in points], mid, yerr=error, color=color, marker=marker,
                       markersize=7, linewidth=2, elinewidth=1.2, markeredgecolor="white", label=label)
    right.axhline(0, color=INK, linewidth=1)
    right.text(points[1]["train_items"] + 22, 0.15, "Tier 2 on everything", color=INK, fontsize=9, va="bottom")
    style(right, "Accuracy minus Tier 2 alone (points), 30% escalated")
    right.set_xlabel("Router training items (bars: 95% interval)", color=MUTED)
    right.set_xticks([row["train_items"] for row in points])
    fig.tight_layout(w_pad=3)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
