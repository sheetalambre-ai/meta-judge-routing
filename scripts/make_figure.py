"""Draw docs/images/results.png from the committed result. Run: python scripts/make_figure.py"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from extract_symmetric import _ROOT
from run_validity_benchmark import _read

EXPECTED = os.path.join(_ROOT, "data", "results", "ragtruth_dev.sentence.encoders.json")
OUT = os.path.join(_ROOT, "docs", "images", "results.png")
INK, MUTED, GRID, AXIS = "#191919", "#5f5f5f", "#e7e7e7", "#c2c2c2"
SERIES = {  # router -> (label, color, marker)
    "cascade_routing": ("Cascade Routing", "#257de0", "o"),
    "sadr_gbdt": ("SADR", "#f47230", "s"),
    "confidence_thr_centred": ("Confidence", "#00b894", "^"),
}


def main() -> None:
    accuracy = _read(EXPECTED)["accuracy"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor="white")
    shares = [0, 10, 20, 30, 50, 100]
    tier1, tier2 = accuracy["static:tier1_tuned"], accuracy["static:tier2_tuned"]

    def curve(router):
        return [100 * a for a in (tier1, *(accuracy[f"{router}@{b}"] for b in (0.1, 0.2, 0.3, 0.5)), tier2)]

    for router, (label, color, marker) in SERIES.items():
        ax.plot(shares, curve(router), color=color, marker=marker, markersize=7, linewidth=2,
                markeredgecolor="white", markeredgewidth=1.2, label=label)
    ax.plot(shares, curve("random"), color="#9c9c9c", linewidth=2, linestyle="--", label="Random")
    ax.axhline(100 * tier2, color=INK, linewidth=1)
    ax.text(1, 100 * tier2 + 0.15, "Tier 2 on everything", color=INK, fontsize=9, va="bottom")
    ax.set_title("Accuracy (%) by share of answers sent to Tier 2", loc="left", color=INK, fontsize=11, pad=12)
    ax.set_xlabel("Answers escalated (%)", color=MUTED)
    ax.set_xticks(shares)
    ax.set_ylim(66, 74.2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT, dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
