"""Recompute paired effects, diagnostic recovery and local development gates."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from doorway_recovery import recovery


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def metrics(y, p):
    """Primary Euclidean loss, wrapped unsigned radians and radial error."""
    angle = lambda v: np.arctan2(v[:, 1], v[:, 0])
    delta = angle(p) - angle(y)
    angular = abs(np.arctan2(np.sin(delta), np.cos(delta)))
    r = np.linalg.norm(p, axis=1)
    d = np.linalg.norm(y, axis=1)
    angular[(r < 1e-9) | (d < 1e-9)] = np.nan
    return np.linalg.norm(y - p, axis=1), angular, abs(r - d)


def balanced(y, p):
    sign = np.where(abs(y[:, 1]) < 1e-9, 0, np.sign(y[:, 1]))
    pred = np.where(abs(p[:, 1]) < 1e-9, 0, np.sign(p[:, 1]))
    scores = [
        np.mean((pred[sign == s] == s) + 0.5 * (pred[sign == s] == 0))
        for s in [-1, 1]
        if (sign == s).any()
    ]
    return np.mean(scores) if len(scores) == 2 else np.nan


def interval(values, c, rng):
    """Resample crossed seed and parent axes, after within-parent pairing."""
    s, n = values.shape
    samples = c["bootstrap"]
    i = rng.integers(s, size=(samples, s, 1))
    j = rng.integers(n, size=(samples, 1, n))
    bounds = np.quantile(values[i, j].mean((1, 2)), [0.025, 0.975])
    return dict(
        mean=values.mean(),
        lo=bounds[0],
        hi=bounds[1],
        seeds=values.mean(1).tolist(),
        parents=n,
    )


def analyse(out: Path):
    config = json.loads((out / "effective.json").read_text())
    seed, seeds = config[config["panel"]]
    rng = np.random.default_rng(seed + 9000)
    with np.load(out / "trials.npz") as data:
        b = dict(data)
    with np.load(out / "references.npz") as data:
        refs = dict(data)
    checks = json.loads((out / "checks.json").read_text())
    y = b["y"]
    test = ~np.isin(b["split"], ["train", "validation"])
    k = b["k"]
    with np.load(out / f"predictions_{seeds[-1]}.npz") as last:
        alternate = last["current"]
    rows = []
    errors = {}
    for s in seeds:
        with np.load(out / f"predictions_{s}.npz") as data:
            predictions = dict(data)
        for name, p in {**refs, **predictions}.items():
            if p.ndim != 2:
                continue
            if not np.isfinite(p).all():
                raise ValueError(f"Nonfinite output {name}")
            err, angle, radial = metrics(y, p)
            errors.setdefault(name, []).append(err)
            if name in refs and s != seeds[0]:
                continue
            frame = pd.DataFrame(
                dict(
                    split=b["split"],
                    condition=k,
                    delay=b["delay"],
                    error_m=err,
                    angle_rad=angle,
                    radial_m=radial,
                    success=err <= config["error_m"],
                )
            )
            groups = frame[test].groupby(["split", "condition", "delay"])
            summary = groups.mean()
            summary["n"] = groups.size()
            summary["bearing_n"] = groups.angle_rad.count()
            summary["balanced"] = [
                balanced(y[ids], p[ids]) for ids in groups.groups.values()
            ]
            summary["model"] = name
            summary["seed"] = s if name not in refs else -1
            rows.append(summary.reset_index())
        if s == seeds[0]:
            current = predictions["current"].copy()
            new = ~np.isin(b["split"], ["train", "validation", "fresh"])
            current[new] = alternate[new]
            rec = recovery(
                b, {**refs, "current": current}, config, seed + 5000
            )
            write(out / "recovery.json", rec)
    table = pd.concat(rows)
    table["condition"] = table.condition.map(lambda i: f"CN-DSU-{i:02d}")
    table.to_csv(out / "metrics.csv", index=False)
    transfer = (
        table[table.condition.isin(["CN-DSU-03", "CN-DSU-04", "CN-DSU-05"])]
        .groupby(["model", "seed", "split"])
        .error_m.mean()
        .unstack()
    )
    transfer.sub(transfer.fresh, axis=0).to_csv(out / "transfer_loss.csv")
    e = {key: np.stack(value) for key, value in errors.items()}

    def cells(values, mask):
        ids = test & mask
        return np.stack(
            [
                values[:, ids & (b["parent"] == p)].mean(1)
                for p in np.unique(b["parent"][ids])
            ],
            1,
        )

    effects = {}

    def effect(name, v):
        effects[name] = interval(v, config, rng)
        return effects[name]

    gates = []

    def gate(
        i, metric, subset, criterion, estimate, uncertainty, path, ok, reason
    ):
        gates.append(
            dict(
                gate=i,
                metric=metric,
                subset=subset,
                criterion=criterion,
                estimate=estimate,
                uncertainty=uncertainty,
                evidence=path,
                decision="PASS" if ok else ("BLOCKED" if i < 2 else "REVISE"),
                reason=reason,
            )
        )

    gate(
        0,
        "invariants and regressions",
        "all",
        "all required checks pass",
        checks["validation"],
        "exhaustive generated pairs",
        "checks.json + regression.log",
        checks["regression"] and checks["replay"] and checks["independent"],
        "Requires external pytest record, deterministic replay and independent geometry.",
    )
    hist = test & (k == 2)
    ba = balanced(y[hist], refs["bayes"][hist])
    score = effect(
        "history_accuracy",
        cells(
            (np.sign(refs["bayes"][:, 1]) == np.sign(y[:, 1]))[None, :], k == 2
        ),
    )
    gate(
        1,
        "balanced accuracy",
        "02 paired",
        "endpoint and removed 0.50, history >=0.80 and gain >=0.25, noiseless <1e-5 m",
        [0.5, ba, checks["noiseless_m"]],
        score,
        "checks.json + effects.json",
        ba >= 0.8 and ba - 0.5 >= 0.25 and checks["noiseless_m"] < 1e-5,
        "Identical endpoint and motion within opposite-label pairs. Continuous error has no 50% bound.",
    )
    margin = config["margin_m"]
    stationary = effect("stationary", cells(e["held"], k == 2))
    adv = e["held"] - e["last_motion"]
    decisions = [stationary["hi"] < config["error_m"]]
    for i in [3, 4, 5]:
        for label, mask in [
            ("all", test),
            ("short", b["delay"] == min(config["delays"])),
            ("long", b["delay"] == max(config["delays"])),
        ]:
            gain = effect(
                f"gain_{i}_{label}",
                cells(adv, (k == i) & mask) - cells(adv, (k == 2) & mask),
            )
            drop = effect(
                f"drop_{i}_{label}",
                cells(e["held"], (k == i) & mask)
                - cells(e["held"], (k == 2) & mask),
            )
            if i in [3, 4]:
                decisions.extend([gain["lo"] > margin, drop["lo"] > margin])
    gate(
        2,
        "held deterioration and updater difference in differences (m)",
        "02 vs 03 and 04 both delays",
        "stationary upper <0.15 and both lower bounds >0.05",
        [
            stationary["mean"],
            effects["gain_3_all"]["mean"],
            effects["gain_4_all"]["mean"],
        ],
        dict(effects),
        "effects.json",
        all(decisions),
        "Paired by parent and delay. Combined cancellation is descriptive.",
    )
    effect("integration_first", cells(e["first"] - e["geometry"], k == 6))
    effect("integration_last", cells(e["last_motion"] - e["geometry"], k == 6))
    winners = []
    challenge = {}
    for model in ["window", "work_window", "gru", "anchor"]:
        passed = []
        for group, mask in [
            (
                "shift",
                np.isin(
                    b["split"],
                    [
                        "opening",
                        "translation",
                        "rotation",
                        "combination",
                        "curve",
                    ],
                )
                & np.isin(k, [3, 4, 5]),
            ),
            ("translate", (k == 3) & (b["split"] == "translation")),
            ("rotate", (k == 4) & (b["split"] == "rotation")),
        ]:
            for other in [
                "current",
                "motion",
                "mask",
                "sensory",
                "held",
                "cache",
                model + "_removed",
                model + "_reverse_motion",
                model + "_shuffle",
                model + "_decoy",
                "bayes",
                "geometry",
                "last_motion",
            ]:
                diff = effect(
                    f"{group}_{model}_vs_{other}",
                    cells(e[other] - e[model], mask),
                )
                if other not in [
                    "bayes",
                    "geometry",
                    "last_motion",
                    model + "_shuffle",
                ]:
                    passed.append(diff["lo"] > margin)
            if group == "shift":
                hit = effect(
                    model + "_success",
                    cells(e[model] <= config["error_m"], mask),
                )
                challenge[model] = hit["mean"]
                passed.append(0.15 < hit["mean"] < 0.85)
        if all(passed):
            winners.append(model)
    gate(
        3,
        "restricted minus learned error (m) and success",
        "shifted 03–05 plus isolated held-out translation and rotation",
        "all lower bounds >0.05 and pooled success within 0.15 m between 15 and 85%",
        dict(winners=winners, success=challenge),
        "paired 95% intervals and per-seed means in effects.json",
        "effects.json + metrics.csv",
        bool(winners),
        "Requires impairment with history removed, decoy and swapped motion. Exploratory multiple comparisons.",
    )
    primary = rec[0]
    gate(
        4,
        "per-strategy recall",
        "held-out parents at nominal sampling and noise",
        "each >=0.75 with lower bound >0.50 and global permutation p<0.05",
        primary["recall"],
        primary["interval"],
        "recovery.json",
        min(primary["recall"]) >= config["recall"]
        and min(primary["interval"][0]) > 0.5
        and primary["permutation_p"] < 0.05,
        "Response summaries only. Any unresolved class requires revision.",
    )
    write(out / "effects.json", effects)
    decision = next(
        (g["decision"] for g in gates if g["decision"] != "PASS"), "PASS"
    )
    write(out / "gates.json", dict(decision=decision, gates=gates))
    report = [
        f'# {decision} · {config["panel"]}',
        "",
        "|Gate|Decision|Estimate|Criterion|Evidence|",
        "|---|---|---|---|---|",
    ]
    for g in gates:
        report.append(
            "|{gate}|{decision}|{estimate}|{criterion}|{evidence}|".format(
                **json.loads(json.dumps(g))
            )
        )
    (out / "decision.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    analyse(parser.parse_args().directory)


if __name__ == "__main__":
    main()
