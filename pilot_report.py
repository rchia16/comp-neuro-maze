"""Summarise paired results without mixing training seeds and trial units."""

import argparse
from itertools import permutations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from analyse_recovery import classify
from recovery_batch import NAMES


def report(first, repeat, audit, dest):
    dest.mkdir(parents=True, exist_ok=True)
    orig = pd.read_csv(audit / "original_replay.csv")
    initial = (
        orig[orig.version == "original"]
        .pivot(
            index=["seed", "model"],
            columns=["stage", "probe_id", "template", "resource_role"],
            values="p",
        )
        .values.reshape(2, 6, -1)
    )
    counts = np.array(
        [
            classify(np.stack([initial[0], initial[1, list(p)]]))[1]
            for p in permutations(range(6))
        ]
    )
    (dest / "original_null.json").write_text(
        json.dumps(
            dict(
                n_permutations=len(counts),
                counts_by_correct=np.bincount(counts, minlength=13).tolist(),
            )
        )
    )
    groups = []
    for group, root in [("Pilot", first), ("Repeat", repeat)]:
        data = pd.read_csv(root / "report/cells.csv")
        d = data.query("version=='mixed' and stage!='acquisition'").copy()
        d["group"] = group
        groups.append(d)
    data = pd.concat(groups, ignore_index=True)
    local = data[data.template == 2]
    summary = local.groupby(["group", "model", "role"])[
        [
            "trajectory_change",
            "success_change",
            "p",
            "post",
            "mac",
            "refine2",
            "spatial",
            "other",
        ]
    ].mean()
    summary.to_csv(dest / "interventions.csv")
    byrun = local.pivot(
        index=["group", "model", "seed", "stage", "probe"],
        columns="role",
        values="p",
    )
    byrun["DR"] = 100 * (byrun.R - byrun.H)
    byrun = byrun.reset_index().pivot(
        index=["group", "model", "seed", "stage"],
        columns="probe",
        values=["R", "H", "DR"],
    )
    axes = byrun.copy()
    metrics = pd.DataFrame(index=axes.index)
    metrics["familiar"] = 100 * axes["R", 0]
    metrics["changed"] = 100 * axes["R", 2]
    metrics["dependence"] = axes["DR", 0]
    metrics["flexibility"] = 100 * (axes["H", 0] - axes["H", 2])
    cost = local[local.role == "R"].pivot(
        index=axes.index.names, columns="probe", values="post"
    )
    metrics["reengagement"] = cost[2] - cost[0]
    metrics.to_csv(dest / "paired.csv")
    # Fixed training and validation sets as a complementary check.
    records = []
    for label, features in [
        ("original", ["p"]),
        (
            "extended",
            [
                "p",
                "duration",
                "movement",
                "contacts",
                "back",
                "pause",
                "lateral",
                "new",
                "old",
            ],
        ),
    ]:
        s = data[data.template.isin([2, 7, 8]) & data.role.isin(["R", "H"])]
        if label == "extended":
            s = s[~((s.template == 8) & (s.probe == 0))]
        mat = s.pivot(
            index=["group", "model", "seed"],
            columns=["stage", "probe", "role", "template"],
            values=features,
        )
        centres = mat.loc["Pilot"].groupby(level="model").mean()
        for (name, seed), row in mat.loc["Repeat"].iterrows():
            dist = ((centres - row) ** 2).mean(axis=1)
            win = dist.index[
                np.isclose(dist, dist.min(), rtol=1e-10, atol=1e-15)
            ]
            records.append(
                dict(
                    method=label,
                    model=name,
                    seed=seed,
                    predicted=win[0] if len(win) == 1 else "tie",
                    correct=len(win) == 1 and win[0] == name,
                )
            )
    pd.DataFrame(records).to_csv(dest / "holdout.csv", index=False)
    print(pd.DataFrame(records).groupby("method").correct.sum())
    fig, panels = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.subplots_adjust(
        top=0.83, bottom=0.12, left=0.08, right=0.98, wspace=0.20, hspace=0.46
    )
    fig.suptitle(
        "Navigation improved more on unchanged routes",
        x=0.08,
        y=0.966,
        ha="left",
        weight="bold",
        fontsize=19,
        color="#162d42",
    )
    fig.text(
        0.08,
        0.905,
        "Early and late assessments after 256 and 768 episodes    /    16 seeds per model    /    128 starts per cell",
        fontsize=11,
        color="#425971",
    )
    for ax, (key, title, unit) in zip(
        panels.flat,
        [
            ("familiar", "1    Unchanged route, unrestricted", "Success (%)"),
            (
                "dependence",
                "2    Resource dependence on unchanged route",
                "Unrestricted − capped (pp)",
            ),
            (
                "flexibility",
                "3    Penalty for a shifted boundary under cap",
                "Unchanged − shifted (pp)",
            ),
            (
                "reengagement",
                "4    Extra work after the anchor, unrestricted",
                "Shifted − unchanged (MACs / decision)",
            ),
        ],
    ):
        names = NAMES if key == "familiar" else NAMES[-3:]
        ax.set_title(
            title,
            loc="left",
            fontsize=12,
            pad=11,
            fontweight="bold",
            color="#162d42",
        )
        for i, name in enumerate(names):
            pair = metrics.xs(name, level="model")[key].unstack()
            for j, (stage, color) in enumerate(
                [("early", "#596d88"), ("late", "#008577")]
            ):
                vals = pair[stage]
                pos = i + (j - 0.5) * 0.31
                ax.scatter(
                    pos + np.linspace(-0.06, 0.06, len(vals)),
                    vals,
                    color=color,
                    s=12,
                    alpha=0.32,
                    linewidth=0,
                )
                ax.scatter(
                    pos,
                    vals.mean(),
                    color=color,
                    s=63,
                    edgecolor="white",
                    zorder=3,
                    label=stage.title() if not i else None,
                )
        ax.set_xticks(
            range(len(names)),
            [
                {
                    "reactive": "Reactive",
                    "feedforward": "Feedfwd",
                    "recurrent": "Recurrent",
                }.get(n, n)
                for n in names
            ],
            fontsize=9,
        )
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_ylabel(unit, fontsize=9)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right", "left"]].set_visible(False)
        if key == "familiar":
            ax.set_ylim(0, 100)
            ax.legend(frameon=False, ncol=2, fontsize=9, loc="lower right")
        else:
            ax.axhline(0, color="#30485d", lw=0.9)
    fig.text(
        0.08,
        0.037,
        "Small points show individual runs. Large points show means. Fixed-cost policies had no binding resource challenge.  pp = percentage points.",
        fontsize=10,
        color="#425971",
    )
    fig.savefig(dest / "pilot.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["first", "repeat", "audit", "out"]:
        p.add_argument(k, type=Path)
    args = p.parse_args()
    report(args.first, args.repeat, args.audit, args.out)
