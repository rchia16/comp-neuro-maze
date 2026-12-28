"""Plot observed recovery counts without rerunning the pilot."""

from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    report = json.loads((root / "report.json").read_text())
    recovery = report["pcm"]["recovery"]
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 5.9))
    names = ["Current", "Hold", "Additive", "Nearest", "Lookup", "GRU", "Update"]
    for ax, key, title in zip(
        axes,
        ["primary_side", "primary_xy"],
        ["Left or right", "Forward and lateral position"],
    ):
        counts = np.array(recovery[key]["seven"]["counts"])
        n = counts[0].sum()
        ax.imshow(counts, cmap="Blues", vmin=0, vmax=n)
        for (i, j), v in np.ndenumerate(counts):
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                fontsize=11,
                color="white" if v > n * 0.56 else "#113955",
            )
        ax.set_xticks(range(8), names + ["Tie"], rotation=38, ha="right")
        ax.set_yticks(range(7), names)
        ax.set_title(title, pad=12, fontweight="bold")
        ax.set_xlabel("Recovered strategy")
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Generating strategy")
    fig.suptitle(
        "Doorway judgements   /   Synthetic strategy recovery",
        fontsize=17,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.026,
        f"{report['panel'].title()}   •   {n} panels per row   •   24 trials per panel   •   AudioMaze PCM   •   Diagonal cells are correct",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(root / "recovery.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
