"""Figures from saved observations and predictions only."""

import argparse
from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(out: Path):
    c = json.loads((out / "effective.json").read_text())
    seed = c[c["panel"]][1][0]
    b = np.load(out / "trials.npz")
    p = np.load(out / f"predictions_{seed}.npz")
    m = pd.read_csv(out / "metrics.csv")
    m["k"] = m.condition.str[-2:].astype(int)
    fig, axes = plt.subplots(3, 3, figsize=(14, 11), layout="constrained")
    a = axes.flatten()
    for i in np.where((b["split"] == "curve") & (b["k"] == 5))[0][:4]:
        q = b["pose"][i]
        a[0].plot(q[:, 1], q[:, 0], ".-", color="#be5226")
        a[0].scatter(0, 0, c="teal", zorder=5)
        a[0].quiver(
            q[-1, 1], q[-1, 0], np.sin(q[-1, 2]), np.cos(q[-1, 2]), scale=7
        )
    a[0].set(
        title="Visible start • occluded path",
        xlabel="Left (m)",
        ylabel="Forward (m)",
        ylim=(-0.115, 0.15),
    )
    for i in np.where((b["split"] == "opening") & (b["k"] == 2))[0][:2]:
        y = b["y"][i]
        a[1].plot([0, y[1]], [0, y[0]], "o--")
        a[1].plot(b["edges"][i], [y[0]] * 2, lw=6)
    a[1].set(
        title="Same endpoint • two openings",
        xlabel="Left (m)",
        ylabel="Forward (m)",
    )
    ids = (b["split"] == "rotation") & (b["k"] == 4)
    a[2].scatter(b["y"][ids, 1], p["gru"][ids, 1], s=8)
    a[2].plot([-2, 2], [-2, 2], "k--")
    a[2].set(
        title=f"Unseen turn • GRU seed {seed}",
        xlabel="True left (m)",
        ylabel="Predicted left (m)",
    )
    for name in ["held", "geometry", "cache", "gru", "window", "anchor"]:
        v = m[m.model == name]
        a[3].plot(v.groupby("k").error_m.mean(), "o-", label=name)
        for delay, ls in zip(c["delays"], ["-", "--"]):
            if name in ["geometry", "held", "gru"]:
                a[4].plot(
                    v[(v.delay == delay) & v.k.between(2, 5)]
                    .groupby("k")
                    .error_m.mean(),
                    ls,
                    marker="o",
                    label=f"{name} {delay}",
                )
    a[3].set(
        title="All held-out families", xlabel="Condition", ylabel="Error (m)"
    )
    a[4].set(
        title="Motion by delay (frames)",
        xticks=[2, 3, 4, 5],
        xticklabels=["Still", "Shift", "Turn", "Both"],
        ylabel="Error (m)",
    )
    for i in [3, 4]:
        a[i].legend(fontsize=8, ncol=2)
    for name in ["gru", "window", "anchor"]:
        v = m[m.k.between(3, 5)].groupby("model").error_m.mean()
        a[5].plot(
            ["Intact", "Removed", "Shuffle", "Swap motion"],
            [
                v[name + s]
                for s in ["", "_removed", "_shuffle", "_reverse_motion"]
            ],
            "o-",
            label=name,
        )
    a[5].set(title="Information interventions", ylabel="Error (m)")
    a[5].legend()
    learn = pd.read_csv(out / "learning.csv")
    cost = pd.read_csv(out / "costs.csv")
    for name in [
        "gru",
        "window",
        "anchor",
        "work_window",
        "sensory",
        "motion",
    ]:
        a[6].plot(
            learn[learn.model == name].groupby("exposure").validation_m.mean(),
            ".-",
            label=name,
        )
        a[7].plot(
            m[(m.model == name) & m.k.between(3, 5)]
            .groupby("split")
            .error_m.mean(),
            "o-",
            label=name,
        )
        a[8].scatter(cost[cost.model == name].mac.mean(), v[name], label=name)
    a[6].set(
        title="Validation • movement",
        xlabel="Examples seen",
        ylabel="Error (m)",
    )
    a[6].set_xticks(
        sorted(learn.exposure.unique()),
        rotation=25,
        labels=sorted(learn.exposure.unique()),
    )
    a[6].legend(fontsize=8, ncol=2)
    a[7].set(title="Frozen transfer", ylabel="Error (m)")
    a[7].tick_params(axis="x", rotation=32)
    a[8].set(
        title="Inference work",
        xlabel="Dense MACs / trial",
        xscale="log",
        ylabel="Movement error (m)",
    )
    a[8].legend(fontsize=8)
    fig.savefig(out / "doorway.png", dpi=145)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")
    for ax, r in zip(
        axes.flat, json.loads((out / "recovery.json").read_text())
    ):
        matrix = np.array(r["confusion"])
        ax.imshow(
            matrix / matrix.sum(1, keepdims=True), vmin=0, vmax=1, cmap="Blues"
        )
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                color="white" if value > matrix[i].sum() / 2 else "black",
            )
        ax.set(
            xticks=range(4),
            yticks=range(4),
            xticklabels=r["names"],
            yticklabels=r["names"],
            xlabel="Recovered",
            ylabel="Generating",
            title=f"{r['samples']} trials • SD {r['sd']} m",
        )
    fig.savefig(out / "recovery.png", dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)


if __name__ == "__main__":
    main()
