"""Matched per-run contrasts, decision windows and diagnostic plots."""

import argparse, gzip, json, itertools
from pathlib import Path
import numpy as np
import pandas as pd

from flex_score import contrasts, shortcut, minimum


def records(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def estimate(df, criterion):
    keys = [
        "job",
        "model",
        "seed",
        "pressure",
        "stage",
        "pct",
        "template",
        "probe_id",
        "resource_role",
    ]
    out = (
        df.groupby(keys)
        .agg(
            p=("outcome", "mean"),
            n=("outcome", "count"),
            assigned=("feasible", "size"),
            cost=("mean_mac", "mean"),
            peak=("max_mac", "max"),
            post=("post_mac", "mean"),
            pre=("pre_mac", "mean"),
            recovery=("recovery_mac", "mean"),
            cap=("model_budget", "first"),
            post_n=("post_n", "sum"),
            efficiency=("efficiency", "mean"),
            seconds=("duration_s", "mean"),
        )
        .reset_index()
    )
    out.loc[out.n != out.assigned, "p"] = np.nan
    out["budget_group"] = out.resource_role.map(
        lambda s: (
            "common"
            if s == "H" or s.startswith("common")
            else "within" if s.startswith("within") else s
        )
    )
    group = keys[:-1] + ["budget_group"]
    included = out.budget_group.isin(["common", "within"])
    out["B_star"] = out.cap.where(included & (out.p >= criterion))
    out["B_star"] = out.groupby(group)["B_star"].transform("min")
    ordered = (
        out.loc[included & out.p.notna()]
        .sort_values(["cost", "p"], ascending=[True, False])
        .copy()
    )
    ordered["best"] = ordered.groupby(group).p.cummax()
    prior = ordered.groupby(group).best.shift()
    out["frontier"] = False
    out.loc[ordered.index, "frontier"] = ordered.p > prior.fillna(-1)
    native = out[out.resource_role == "R"].set_index(keys[:-1])
    controls = out[out.probe_id == "FLEX0"].set_index(
        keys[:-2] + ["resource_role"]
    )
    out["DR_pp"] = 100 * (
        native.p.reindex(pd.MultiIndex.from_frame(out[keys[:-1]])).values
        - out.p
    )
    ix = pd.MultiIndex.from_frame(out[keys[:-2] + ["resource_role"]])
    out["DF_pp"] = 100 * (controls.p.reindex(ix).values - out.p)
    out["RC"] = (out.post - controls.post.reindex(ix).values).where(
        out.resource_role == "R"
    )
    return out


def primary(rows, h):
    results = []
    for (job, model, pressure, seed), g in rows[rows.template == 2].groupby(
        ["job", "model", "pressure", "seed"]
    ):
        cells = []
        for stage in ("early", "late"):
            v = []
            for probe, role in itertools.product(
                ("FLEX0", "FLEX2"), ("R", "H")
            ):
                s = g[
                    (g.stage == stage)
                    & (g.probe_id == probe)
                    & (g.resource_role == role)
                ].p.dropna()
                v.append(float(s.iloc[0]) if len(s) == 1 else None)
            cells.append(v)
        r = contrasts(*cells)
        binding = bool(g[g.resource_role == "R"].peak.max() > h)
        results.append(
            dict(
                job=int(job),
                model=model,
                pressure=float(pressure),
                seed=int(seed),
                cells=cells,
                binding=binding,
                eligible=bool(binding and r["available"]),
                **r,
            )
        )
    return results


def uncertainty(df, h):
    """Balanced saturated binary cell means. Crossed bootstrap runs × templates."""
    rng = np.random.default_rng(179)
    results = []
    for (model, pressure), g in df[
        (df.template == 2)
        & df.resource_role.isin(["R", "H"])
        & df.stage.isin(["early", "late"])
    ].groupby(["model", "pressure"]):
        panel = g.pivot(
            index=["seed", "pair_id"],
            columns=["stage", "probe_id", "resource_role"],
            values="outcome",
        )
        if (
            panel.isna().any().any()
            or panel.shape[1] != 8
            or g[g.resource_role == "R"].max_mac.max() <= h
        ):
            continue

        def column(s, p, r):
            return panel[(s, "FLEX" + str(p), r)].unstack().to_numpy()

        def delta(p, r):
            return column("late", p, r) - column("early", p, r)

        a = delta(0, "H") - delta(0, "R")
        f = delta(2, "H") - delta(0, "H")
        j = delta(2, "R") - delta(2, "H") + a
        n, m = a.shape
        if n < 2 or m < 2:
            continue
        draws = []
        for _ in range(2000):
            idx = np.ix_(rng.integers(n, size=n), rng.integers(m, size=m))
            draws.append([v[idx].mean() * 100 for v in (a, f, j)])
        # Pilot diagnostics only. Null-centred bootstrap for paired improvements.
        means = np.array([v.mean() * 100 for v in (a, f, j)])
        draws = np.asarray(draws)
        p = (1 + (draws[:, :2] - means[:2] >= means[:2]).sum(0)) / 2001
        p[np.ptp(draws[:, :2], axis=0) == 0] = 1
        order = p.argsort()
        adjusted = np.empty(2)
        adjusted[order] = np.minimum(
            1, np.maximum.accumulate(p[order] * [2, 1])
        )
        for i, label in enumerate(["A", "F", "J"]):
            lo, hi = np.percentile(draws[:, i], [2.5, 97.5])
            results.append(
                dict(
                    model=model,
                    pressure=pressure,
                    contrast=label,
                    estimate=means[i],
                    lo=lo,
                    hi=hi,
                    holm=adjusted[i] if i < 2 else None,
                    seeds=n,
                    templates=m,
                )
            )
    return results


def plot(table, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for num, (col, probe, role, title, unit) in enumerate(
        [
            ("p", "FLEX0", "R", "Learning", "Segment success"),
            ("DR_pp", "FLEX0", "H", "Resource dependence", "R minus H (pp)"),
            (
                "DF_pp",
                "FLEX2",
                "H",
                "Environmental flexibility",
                "FLEX0 minus FLEX2 (pp)",
            ),
            (
                "RC",
                "FLEX2",
                "R",
                "Computational re-engagement",
                "Post-anchor change (MACs / decision)",
            ),
        ],
        1,
    ):
        data = table[
            (table.template == 2)
            & (table.probe_id == probe)
            & (table.resource_role == role)
        ]
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        for (model, pressure), g in data.groupby(["model", "pressure"]):
            y = g.groupby("pct")[col].mean()
            if y.notna().any():
                ax.plot(
                    y.index,
                    y.values,
                    "o-",
                    label=f"{model} λ={pressure:g}",
                    alpha=0.8,
                )
        ax.set(
            xlabel="Training exposure (%)",
            ylabel=unit,
            title=f"{num}   {title}   ·   descriptive means",
        )
        if ax.lines:
            ax.legend(
                loc="upper left",
                bbox_to_anchor=(1, 1),
                fontsize=7,
                ncol=max(1, len(ax.lines) // 15),
            )
        ax.grid(alpha=0.15)
        fig.savefig(dest / f"figure{num}.png", dpi=140)
        plt.close(fig)


def recover(shared):
    """Leave one seed out across all models. Use only observable success."""
    scores = []
    for pressure, g in shared.groupby("pressure"):
        data = g.pivot(
            index=["seed", "model"],
            columns=["template", "probe_id", "stage", "resource_role"],
            values="p",
        ).dropna()
        for seed in data.index.get_level_values(0).unique():
            others = data.drop(index=seed, level=0)
            if others.empty:
                continue
            centres = others.groupby(level="model").mean()
            for model, row in data.loc[seed].iterrows():
                d = ((centres - row) ** 2).mean(axis=1)
                winners = d[d == d.min()].index.tolist()
                scores.append(
                    dict(
                        seed=int(seed),
                        pressure=pressure,
                        truth=model,
                        predicted=winners,
                        unique_correct=winners == [model],
                    )
                )
    return scores


def analyse(root):
    meta = json.loads((root / "manifest.json").read_text())
    c = meta["config"]
    frames = []
    for i in range(len(meta["jobs"])):
        job = root / f"job-{i:04}"
        if not (job / "done.json").exists():
            raise ValueError(f"Incomplete job {i}")
        for pct in c["checkpoints"]:
            path = job / f"p{pct:03}" / "trials.jsonl.gz"
            chunk = pd.DataFrame(records(path))
            if (
                not chunk.study_hash.eq(meta["study_hash"]).all()
                or not chunk.episode_id.is_unique
            ):
                raise ValueError(path)
            from experiment2 import restrictions

            expected = (
                32
                * c["variants"]
                * len(list(restrictions(meta["jobs"][i][0], c)))
            )
            if (
                len(chunk) != expected
                or not chunk.pct.eq(pct).all()
                or not chunk.job.eq(i).all()
            ):
                raise ValueError(path)
            if (chunk.max_mac > chunk.model_budget).any():
                raise ValueError("cap exceeded")
            frames.append(
                chunk[
                    [
                        "job",
                        "model",
                        "seed",
                        "pressure",
                        "stage",
                        "pct",
                        "template",
                        "probe_id",
                        "resource_role",
                        "outcome",
                        "feasible",
                        "mean_mac",
                        "max_mac",
                        "post_mac",
                        "pre_mac",
                        "recovery_mac",
                        "model_budget",
                        "post_n",
                        "efficiency",
                        "duration_s",
                        "choice",
                        "reached",
                        "departed",
                        "pair_id",
                    ]
                ]
            )
    df = pd.concat(frames, ignore_index=True)
    del frames
    dest = root / "analysis"
    dest.mkdir(exist_ok=True)
    table = estimate(df, c["criterion"])
    table.to_csv(dest / "curves.csv", index=False)
    primary_rows = primary(table, c["H"])
    (dest / "contrasts.json").write_text(json.dumps(primary_rows, indent=2))
    (dest / "intervals.json").write_text(
        json.dumps(uncertainty(df, c["H"]), indent=2)
    )
    fs = []
    for (job, pct, role), g in df[df.template.isin([7, 8])].groupby(
        ["job", "pct", "resource_role"]
    ):
        if not g.feasible.all():
            continue
        vals = [g[g.probe_id == k].choice.tolist() for k in ("FLEX7", "FLEX8")]
        fs.append(
            dict(
                job=int(job),
                pct=int(pct),
                role=role,
                reached=[
                    int(g[g.probe_id == k].reached.sum())
                    for k in ("FLEX7", "FLEX8")
                ],
                spontaneous=int(
                    (g[g.probe_id == "FLEX0"].departed == True).sum()
                ),
                **shortcut(*vals),
            )
        )
    (dest / "shortcuts.json").write_text(json.dumps(fs, indent=2))
    shared = table[
        table.stage.isin(["early", "late"])
        & table.template.isin([2, 7, 8])
        & table.resource_role.isin(["R", "H"])
    ].copy()
    shared["binding_observed"] = shared.job.map(
        {r["job"]: r["binding"] for r in primary_rows}
    )
    (dest / "model_recovery.json").write_text(
        json.dumps(recover(shared), indent=2)
    )
    shared.to_csv(dest / "predictions.csv", index=False)
    secondary = table[table.template != 2].copy()
    secondary["I_pp"] = secondary.DF_pp - secondary.groupby(
        ["job", "pct", "template", "probe_id"]
    ).DF_pp.transform(
        lambda s: s[secondary.loc[s.index, "resource_role"] == "R"].iloc[0]
    )
    secondary[secondary.resource_role == "H"].to_csv(
        dest / "secondary.csv", index=False
    )
    plot(table, dest)
    print(
        len(df),
        "records",
        int(df.feasible.sum()),
        "feasible",
        int(df.outcome.sum()),
        "successes",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyse(p.parse_args().root)


if __name__ == "__main__":
    main()
