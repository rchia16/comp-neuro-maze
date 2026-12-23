"""Descriptive paired development analysis. No final-test selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summary(root: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(root.glob("*/*/complete.json")):
        run = json.loads(path.read_text())
        rows = json.loads((path.parent / "metrics.json").read_text())
        frame = pd.DataFrame(rows)
        for key in ("family", "penalty", "seed", "parameters", "trainable"):
            frame[key] = run[key]
        frame["file"] = str(path.parent.relative_to(root) / "windows.npz")
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    if table.duplicated(["family", "penalty", "seed", "key"]).any():
        raise ValueError("Duplicate run")
    table["sunk_macs"] = table.train_macs + table.adapt_macs + table.macs
    table["lifetime_macs"] = table.prior_macs + table.sunk_macs
    return table


def paired(root: Path, table: pd.DataFrame) -> pd.DataFrame:
    """Bootstrap paired seeds and nested parents, never individual frames."""
    outcomes = []
    rng = np.random.default_rng(687)
    for (penalty, probe), group in table.groupby(["penalty", "probe"]):
        if probe not in ("new_B", "shift", "paired", "new_unseen",
                         "missing", "motion", "blind", "sensor"):
            continue
        cubes = []
        for seed, rows in group.groupby("seed"):
            with np.load(root / str(seed) / f"{probe}.npz") as data:
                parent = data["parent"]
            vectors = {}
            for r in rows.itertuples():
                if (r.family not in ("A", "B", "C", "C_general")
                        or r.cap not in (0, 16) or r.intervention not in (
                            "intact", "remove_prior", "remove_unrelated")):
                    continue
                with np.load(root / r.file) as archive:
                    values = np.stack([
                        archive[r.key + "__" + field]
                        for field in ("boundary_m", "pose_m", "bearing_rad",
                                      "withheld_m", "macs")], -1)
                vectors[r.family, r.cap, r.intervention] = values
            a, b, c, g = [vectors[f, 16, "intact"]
                          for f in ("A", "B", "C", "C_general")]
            effects = {
                "A_gain_minus_B_gain": (vectors["A", 0, "intact"] - a)
                - (vectors["B", 0, "intact"] - b),
                "C_minus_general": c - g,
                "prior_minus_unrelated_removal":
                    vectors["C", 16, "remove_prior"]
                    - vectors["C", 16, "remove_unrelated"],
            }
            raw = np.stack(list(effects.values()), 1)
            cubes.append(np.stack([np.nanmean(raw[parent == i], axis=0)
                                   for i in np.unique(parent)]))
        cube = np.stack(cubes)
        runs, parents = cube.shape[:2]
        indices = rng.integers(runs, size=(1000, runs, 1))
        clusters = rng.integers(parents, size=(1000, runs, parents))
        samples = cube[indices, clusters].mean((1, 2))
        low, high = np.quantile(samples, [.025, .975], axis=0)
        for i, name in enumerate(effects):
            for j, metric in enumerate(("boundary_m", "pose_m", "bearing_rad",
                                        "withheld_m", "macs")):
                outcomes.append(dict(
                    penalty=penalty, probe=probe, contrast=name, metric=metric,
                    mean=cube[:, :, i, j].mean(), low=low[i, j],
                    high=high[i, j], seeds=runs, parents_per_seed=parents))
    return pd.DataFrame(outcomes)


def comparisons(curve, gates):
    """Criterion and native cost matches on development rows only."""
    rows = []
    for (seed, penalty), group in curve.groupby(["seed", "penalty"]):
        end = group[group.percent == 100]
        native = end[end.cap == 16].set_index("family")
        for family, points in group.groupby("family"):
            x = native.loc[family]
            ok = points[points.boundary_m <= gates["range_criterion_m"]]
            first = ok[ok.cap == 16].windows.min()
            feasible = ok[ok.percent == 100].macs.min()
            for ref in ("A", "B", "C_general", "recurrent"):
                y = native.loc[ref]
                saving = y.macs - x.macs
                gap_m = abs(x.boundary_m - y.boundary_m)
                match = gap_m <= gates["match_margin_m"]
                cost_match = abs(saving) <= gates["cost_margin"] * y.macs
                row = dict(seed=seed, penalty=penalty, family=family,
                           reference=ref, first_windows=first,
                           min_feasible_macs=feasible,
                           matched_saving=saving if match else None,
                           matched_delta_m=(x.boundary_m - y.boundary_m)
                           if cost_match else None)
                for key in ("sunk_macs", "lifetime_macs"):
                    gap = x[key] - y[key] + saving
                    row["break_even_" + key] = (
                        max(0, np.ceil(gap / saving))
                        if match and saving > 0 else None)
                rows.append(row)
    return pd.DataFrame(rows)


def figure(root: Path, curve, end, front) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    a, b, c, d, e, f = axes.flat
    families = ["current", "recurrent", "A", "B", "C", "C_general"]
    for family in families:
        sub = curve[(curve.family == family) & (curve.cap == 16)]
        mean = sub.groupby("percent").boundary_m.mean()
        a.plot(mean.index, mean, label=family)
        points = front[front.family == family]
        b.scatter(points.macs, points.boundary_m, s=15)
    a.set(xlabel="B exposure (%)", ylabel="Boundary MAE (m)")
    a.legend(fontsize=8)
    line = front[front.pareto].sort_values("macs")
    b.plot(line.macs, line.boundary_m, color="black", lw=1)
    b.set(xlabel="Dense MACs / window", ylabel="Boundary MAE (m)",
          xscale="log")
    base = end[(end.intervention == "intact") & end.family.isin(families)]
    for ax, probes, field, title in (
            (c, ["new_B", "motion", "blind"], "pose_m", "Drift (m)"),
            (d, ["missing", "new_B", "shift"], "boundary_m", "Correction (m)"),
            (e, ["seen_B", "new_B", "new_unseen"], "withheld_m",
             "Withheld ray MAE (m)")):
        data = base.pivot_table(index="family", columns="probe", values=field)
        data.loc[families, probes].plot.bar(ax=ax, rot=30)
        ax.set(xlabel="", ylabel=title)
        ax.legend(fontsize=8)
    interventions = end[(end.family == "C") & (end.probe == "new_B")]
    interventions.groupby("intervention").boundary_m.mean().plot.barh(ax=f)
    f.set(xlabel="C boundary MAE (m)", ylabel="")
    fig.suptitle("Development replay · means across seeds and penalties "
                 "· cost points retain penalty")
    fig.savefig(root / "pilot.png", dpi=140)
    plt.close(fig)


def analyze(root: Path) -> None:
    config = json.loads((root / "manifest.json").read_text())["config"]
    table = summary(root)
    table.to_csv(root / "metrics.csv", index=False)
    final = table[table.percent == 100]
    paired(root, final).to_csv(root / "contrasts.csv", index=False)
    curve = table[(table.probe == "new_B") & (table.intervention == "intact")]
    matches = comparisons(curve, config["gates"])
    matches.to_csv(root / "matches.csv", index=False)
    points = curve[curve.percent == 100]
    front = points.groupby(["family", "penalty", "cap"], as_index=False)[
        ["macs", "boundary_m"]].mean()
    front["pareto"] = [
        not (((front.macs <= row.macs) & (front.boundary_m <= row.boundary_m))
             & ((front.macs < row.macs) |
                (front.boundary_m < row.boundary_m))).any()
        for row in front.itertuples()]
    front.to_csv(root / "front.csv", index=False)
    figure(root, curve, final[final.cap == 16], front)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)
