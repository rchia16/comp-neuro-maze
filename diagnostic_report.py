"""Seed-paired diagnostic summaries. No selection on verification seeds."""

import argparse
import json
from pathlib import Path

import pandas as pd


def tables(root: Path, name: str) -> pd.DataFrame:
    frames = []
    for path in sorted(root.glob(f"*/*/{name}.csv")):
        frame = pd.read_csv(path)
        frames.append(frame.assign(seed=int(path.parent.name),
                                   phase=path.parent.parent.name))
    return pd.concat(frames, ignore_index=True)


def matched(motion: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Compare native costs by seed at a fixed position or cost tolerance."""
    keys = ["phase", "seed", "panel", "penalty", "motion"]
    raw = motion.query("motion in ['shared','raw'] and intervention=='intact'")
    rows = []
    for index, group in raw.groupby(keys):
        by_family = group.set_index("family")
        if "C" not in by_family.index:
            continue
        c = by_family.loc["C"]
        for name in ("B", "C_general", "recurrent"):
            if name not in by_family.index:
                continue
            ref = by_family.loc[name]
            delta_m = c.pose_m - ref.pose_m
            delta_macs = c.macs - ref.macs
            ok_m = abs(delta_m) <= config["position_margin_m"]
            ok_cost = abs(delta_macs) <= config["cost_margin"] * ref.macs
            rows.append(dict(zip(keys, index), reference=name,
                             delta_m=delta_m, delta_macs=delta_macs,
                             matched_macs=delta_macs if ok_m else None,
                             matched_pose_m=delta_m if ok_cost else None))
    return pd.DataFrame(rows)


def contrasts(correction: pd.DataFrame, motion: pd.DataFrame) -> tuple:
    keys = ["phase", "seed", "family", "penalty", "cap", "time"]
    paired = correction.pivot(index=keys, columns=["mode", "condition"],
                              values="pose_m")
    effect = pd.DataFrame(index=paired.index)
    for mode in ("original", "coupled"):
        effect[mode] = (paired[mode, "missing"] - paired[mode, "restored"])
    effect["additional_m"] = effect.coupled - effect.original

    keys = ["phase", "seed", "panel", "motion", "penalty"]
    subset = motion.query("family=='C' and motion!='original'")
    ablated = subset.pivot(index=keys, columns="intervention", values="pose_m")
    ablated["prior_loss_m"] = ablated.remove_prior - ablated.intact
    ablated["unrelated_loss_m"] = ablated.remove_unrelated - ablated.intact
    return effect.reset_index(), ablated.reset_index()


def figure(root, learning, correction, interface):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    a, b, c, d = axes.flat
    curves = learning.query("phase=='pilot'")
    for name in ("B", "C"):
        for mode in ("shared", "raw"):
            fit = f"{name}_{mode}_0"
            values = curves[curves.fit == fit].groupby("percent").pose_m.mean()
            a.plot(values.index, values, marker=".", label=f"{name} {mode}")
    a.set(title="Learning on encoding B", ylabel="Position error (m)",
          xlabel="Training exposure (%)")
    a.legend(fontsize=8)
    for phase, ax in (("pilot", b), ("verification", d)):
        panel = correction.query(
            "phase==@phase and cap==16 and penalty==0 and family=='B'")
        if panel.empty:
            ax.set_visible(False)
            continue
        for mode, condition in (("original", "restored"),
                                ("coupled", "missing"),
                                ("coupled", "restored"),
                                ("coupled", "unfamiliar"),
                                ("coupled", "ambiguous")):
            sub = panel[(panel["mode"] == mode) &
                        (panel.condition == condition)]
            curve = sub.groupby("time").pose_m.mean()
            ax.plot(curve.index, curve, marker=".",
                    label=f"{mode}, {condition}")
        ax.set(title=f"Model B correction, {phase}", xticks=range(4),
               xlabel="Observations since restoration",
               ylabel="Position error (m)", ylim=(0, 1.55))
        ax.legend(fontsize=8, ncol=2, loc="upper left")
    stages = interface.query("phase=='pilot' and penalty==0")
    forced = stages.pivot_table(index="stage", columns="family",
                                values="module_boundary_m")
    forced.loc[["native", "ideal", "learned"]].plot.bar(ax=c, rot=0)
    c.set(title="Forced primary module", xlabel="", ylabel="Boundary MAE (m)")
    c.legend(fontsize=8)
    fig.suptitle("Targeted validation   /   zero penalty")
    fig.savefig(root / "diagnostics.png", dpi=150)
    plt.close(fig)


def summarize(root: Path) -> None:
    config = json.loads((root / "manifest.json").read_text())["config"]
    learning, motion, correction, interface = [
        tables(root, name) for name in ("learning", "motion", "correction",
                                        "interface")]
    gain, removal = contrasts(correction, motion)
    matches = matched(motion, config["diagnostic"])
    for name, frame in (("learning", learning), ("motion", motion),
                        ("correction", correction), ("interface", interface),
                        ("gain", gain), ("removal", removal),
                        ("matches", matches)):
        frame.to_csv(root / f"{name}.csv", index=False)
    figure(root, learning, correction, interface)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
