"""Seed-held-out model recovery from behaviour only. No compute features."""

from pathlib import Path
import json
import argparse
import numpy as np
import pandas as pd
from flex_score import contrasts
from recovery_batch import NAMES


def read(root):
    c = json.loads((root / "design.json").read_text())["config"]
    rows = []
    for seed in c["seeds"]:
        for model in NAMES:
            folder = root / f"{model}-{seed}"
            if not folder.exists():
                raise ValueError(f"Missing {folder}")
            for path in sorted(folder.glob("*.npz")):
                stage, version = path.stem.split("-")
                with np.load(path) as data:
                    grid = data["grid"]
                    reference = data["R"]
                    for role in data.files:
                        if role == "grid":
                            continue
                        raw = data[role]
                        # Columns 1:15 mirror totals in recovery_batch.rollout.
                        if role == "H" and raw[:, 11].max() > c["H"]:
                            raise ValueError("cap")
                        if len(grid) != len(raw):
                            raise ValueError(path)
                        for k, ctrl in np.unique(grid[:, [0, 3]], axis=0):
                            mask = (grid[:, 0] == k) & (grid[:, 3] == ctrl)
                            part = raw[mask]
                            ref = reference[mask]
                            n = len(part)
                            if n != 8 * c["repeats_per_side_variant"]:
                                raise ValueError("unbalanced")
                            ticks = part[:, 1]
                            choice = part[:, 12]
                            committed = (choice != 0).sum()
                            actions = part[:, 15:]
                            assert np.all(ticks == (actions != -1).sum(1))
                            rows.append(
                                dict(
                                    model=model,
                                    seed=seed,
                                    version=version,
                                    stage=stage,
                                    role=role,
                                    template=k,
                                    probe=0 if ctrl else k,
                                    n=n,
                                    p=part[:, 0].mean(),
                                    duration=part[:, 1].mean() / 24,
                                    movement=part[:, 2].mean() / 24,
                                    contacts=part[:, 3].mean() / 24,
                                    back=part[:, 8].mean() / 24,
                                    pause=part[:, 9].mean() / 24,
                                    lateral=part[:, 10].mean() / 24,
                                    new=(choice == 2).mean(),
                                    old=(choice == 1).mean(),
                                    committed=committed,
                                    conditional_new=(
                                        (choice == 2).sum() / committed
                                        if committed
                                        else None
                                    ),
                                    peak=part[:, 11].max(),
                                    mac=part[:, 4].sum() / ticks.sum(),
                                    post=part[:, 13].mean() / 4,
                                    refine2=part[:, 14].sum() / ticks.sum(),
                                    spatial=part[:, 6].sum() / ticks.sum(),
                                    other=part[:, 7].sum() / ticks.sum(),
                                    trajectory_change=(actions != ref[:, 15:])
                                    .any(1)
                                    .mean(),
                                    success_change=(
                                        part[:, 0] != ref[:, 0]
                                    ).mean(),
                                )
                            )
    return pd.DataFrame(rows)


def classify(x):
    """Seed x architecture x behaviour. Disjoint seeds in each fold."""
    centres = (x.sum(0) - x) / (len(x) - 1)
    d = ((x[:, :, None, :] - centres[:, None, :, :]) ** 2).mean(-1)
    wins = np.isclose(d, d.min(-1, keepdims=True), rtol=1e-10, atol=1e-15)
    pred = np.where(wins.sum(2) == 1, d.argmin(2), -1)
    return pred, int((pred == np.arange(x.shape[1])).sum())


def panel(g, features, names, permutations=1999):
    data = g.pivot(
        index=["seed", "model"],
        columns=["stage", "role", "template", "probe"],
        values=features,
    )
    if data.isna().any().any():
        raise ValueError("missing measurements")
    seeds = sorted(g.seed.unique())
    x = np.stack([data.loc[s].loc[names].to_numpy() for s in seeds])
    pred, correct = classify(x)
    rng = np.random.default_rng(385)
    null = []
    for _ in range(permutations):
        # Preserve the complete signature and all paired trials. Refit every fold.
        permuted = np.stack([rng.permutation(block) for block in x])
        null.append(classify(permuted)[1])
    labels = names + ["tie"]
    matrix = pd.DataFrame(0, index=names, columns=labels)
    for i, name in enumerate(names):
        for label in pred[:, i]:
            matrix.loc[name, labels[label]] += 1
    return (
        dict(
            correct=correct,
            total=pred.size,
            ties=int((pred < 0).sum()),
            chance=1 / len(names),
            permutation_p=(1 + sum(v >= correct for v in null))
            / (1 + len(null)),
            null_mean=np.mean(null),
        ),
        matrix,
    )


def primary(g):
    rows = []
    for (version, name, seed), r in g[g.template == 2].groupby(
        ["version", "model", "seed"]
    ):
        cells = r.set_index(["stage", "probe", "role"]).p
        values = [
            [cells[t, p, b] for p in (0, 2) for b in ("R", "H")]
            for t in ["early", "late"]
        ]
        scores = contrasts(*values)
        rows.append(
            dict(
                version=version,
                model=name,
                seed=seed,
                binding=r[r.role == "R"].peak.max() > 334,
                **{
                    k: scores[k]
                    for k in (
                        "A",
                        "F",
                        "J",
                        "maintained",
                        "preserved",
                        "extreme",
                    )
                },
            )
        )
    return pd.DataFrame(rows)


def analyse(root):
    dest = root / "report"
    dest.mkdir(exist_ok=True)
    df = read(root)
    df.to_csv(dest / "cells.csv", index=False)
    core = df[df.role.isin(["R", "H"]) & df.stage.isin(["early", "late"])]
    primary(core).to_csv(dest / "contrasts.csv", index=False)
    stats = []
    for version, g in core.groupby("version"):
        shared = g[g.template.isin([2, 7, 8])]
        compact = shared[~((shared.template == 8) & (shared.probe == 0))]
        rich = [
            "p",
            "duration",
            "movement",
            "contacts",
            "back",
            "pause",
            "lateral",
            "new",
            "old",
        ]
        for label, sub, features, names in [
            ("original_score", shared, ["p"], NAMES),
            ("nonduplicated", compact, ["p"], NAMES),
            ("primary_only", g[g.template == 2], ["p"], NAMES),
            ("observable", compact, rich, NAMES),
            ("native_only", compact[compact.role == "R"], rich, NAMES),
            ("B_vs_C", compact, rich, ["B", "C"]),
        ]:
            score, cm = panel(sub, features, names)
            stats.append(dict(version=version, analysis=label, **score))
            cm.to_csv(dest / f"{version}_{label}.csv")
        d = g[g.template == 2]
        print(
            version,
            len(d),
            d.p.isin([0, 1]).sum(),
            ((d.p <= 0.05) | (d.p >= 0.95)).sum(),
            flush=True,
        )
        print(
            shared.groupby(["template", "probe"]).p.agg(["min", "mean", "max"])
        )
    print(pd.DataFrame(stats).to_string(index=False))
    pd.DataFrame(stats).to_csv(dest / "recovery.csv", index=False)
    interventions = df[
        (df.version == "mixed")
        & df.stage.isin(["early", "late"])
        & (df.template == 2)
    ]
    print(
        interventions.groupby(["model", "role"])[
            ["trajectory_change", "success_change", "mac"]
        ].mean()
    )
    outcomes = core[core.template.isin([2, 7, 8])].copy()
    outcomes["extreme"] = outcomes.p.isin([0, 1])
    outcomes["near"] = (outcomes.p <= 0.05) | (outcomes.p >= 0.95)
    outcomes.groupby(["version", "template", "probe"]).agg(
        cells=("p", "size"),
        extreme=("extreme", "sum"),
        near=("near", "sum"),
        success=("p", "mean"),
    ).to_csv(dest / "saturation.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyse(parser.parse_args().root)
