"""CN-DSU-R1. Frozen paired response diagnostic, no training changes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from analyse_doorway import write
from doorway_recovery import NAMES
from doorway_reference import references
from doorway_trials import SCALE, trajectory
from run_doorway import digest, execute

BASE = "b72fc5b6073d63f51cf7902d55243305f8332089"
PROBES = ["translation", "reinforcing", "opposing"]


def probes(b: dict, c: dict, dose: float) -> dict:
    """Re-use stationary scans and innovations, changing only hidden motion."""
    records = []
    for parent in np.unique(b["parent"][b["split"] != "train"]):
        group = b["parent"] == parent
        delay = c["delays"][int(parent // group.sum()) % 2]
        subset = group & (b["delay"] == delay)
        anchors = np.flatnonzero(subset & (b["k"] == 2))
        assert len(anchors) == 2
        assert b["y"][anchors[0], 1] < 0 < b["y"][anchors[1], 1]
        d = b["translation"][subset & (b["k"] == 3)].max()
        a = b["turn"][subset & (b["k"] == 4)].max()
        for mode in [0, 1, -1]:
            for i in anchors:
                for sign in [-1, 1]:
                    scale = dose if mode else 1
                    shift = sign * d * scale
                    turn = sign * a * mode * scale
                    pose, j = trajectory(c, delay, shift, turn, 0, False)
                    assert np.all(pose[:, 0] == 0) and j == b["anchor"][i]
                    # Closed form for lateral translation in previous body axes.
                    dy = np.diff(pose[:, 1])
                    h = pose[:-1, 2]
                    inc = np.column_stack(
                        [dy * np.sin(h), dy * np.cos(h), np.diff(pose[:, 2])]
                    )
                    x = b["x"][i].copy()
                    x[1:, -3:] += inc / SCALE
                    np.testing.assert_array_equal(
                        x[: j + 1], b["x"][i, : j + 1]
                    )
                    np.testing.assert_array_equal(x[-1], b["x"][i, -1])
                    target = (
                        b["y"][i, 0] + 1j * (b["y"][i, 1] - shift)
                    ) * np.exp(-1j * turn)
                    records.append(
                        dict(
                            parent=parent,
                            anchor_row=i,
                            x=x,
                            y=[target.real, target.imag],
                            motion=inc,
                            shift=shift,
                            turn=turn,
                            split=b["split"][i],
                            delay=delay,
                        )
                    )
    return {k: np.array([r[k] for r in records]) for k in records[0]}


def responses(b: dict, q: dict, c: dict, out: Path) -> np.ndarray:
    """Current-only endpoint unchanged. Query the original training bank only."""
    seeds = c[c["panel"]][1]
    with np.load(out / f"predictions_{seeds[0]}.npz") as fit:
        current = fit["current"][q["anchor_row"]]
    test = ~np.isin(q["split"], ["validation", "fresh"])
    with np.load(out / f"predictions_{seeds[-1]}.npz") as fit:
        current[test] = fit["current"][q["anchor_row"][test]]
    refs = references(q["x"], c)
    train = b["split"] == "train"
    bank = torch.tensor(b["x"][train]).flatten(1)
    query = torch.tensor(q["x"]).flatten(1)
    ids = torch.cat(
        [torch.cdist(chunk, bank).argmin(1) for chunk in query.split(256)]
    )
    retrieved = b["y"][train][ids.numpy()]
    return np.stack(
        [current, refs["held"], refs["geometry"], retrieved], axis=1
    )


def features(r: np.ndarray, y: np.ndarray, signed: bool) -> np.ndarray:
    """Axes: parent, strategy, probe, mirrored anchor, direction, coordinate."""
    if not signed:
        return np.linalg.norm(r - y, axis=-1).mean(axis=(3, 4))
    left = r[..., 1]
    change = (left[..., 0] - left[..., 1]).mean(axis=3) / 2
    # Recover retained side information independently of response gain.
    mid = left.mean(axis=4)
    contrast = (mid[..., 1] - mid[..., 0]) / 2
    return np.concatenate([change, contrast], axis=-1)


def classify(f: np.ndarray, cal: np.ndarray, c: dict, rng) -> dict:
    """One recovery decision per strategy per parent, independent of row order."""
    centre = f[cal].mean(0)
    dist = np.linalg.norm(f[~cal, :, None, :] - centre, axis=-1)
    guess = dist.argmin(2)
    truth = np.arange(len(NAMES))
    correct = guess == truth
    sample = rng.integers(len(guess), size=(c["bootstrap"], len(guess)))
    ci = np.quantile(correct[sample].mean(1), [0.025, 0.975], axis=0)
    null = rng.random((999, *guess.shape)).argsort(2)
    p = (1 + int(sum((null == guess).mean((1, 2)) >= correct.mean()))) / 1000
    matrix = np.eye(4, dtype=int)[guess].sum(0)
    passed = (
        correct.mean(0).min() >= c["recall"] and ci[0].min() > 0.5 and p < 0.05
    )
    return dict(
        confusion=matrix.tolist(),
        recall=correct.mean(0).tolist(),
        ci=ci.tolist(),
        permutation_p=p,
        centroids=centre.tolist(),
        guesses=guess.tolist(),
        decision="PASS" if passed else "REVISE",
    )


def paired(out: Path) -> dict:
    c = json.loads((out / "effective.json").read_text())
    m = json.loads((out / "manifest.json").read_text())
    assert digest(out / "trials.npz") == m["data"]
    with np.load(out / "trials.npz") as data:
        b = dict(data)
    seed = c[c["panel"]][0] + 6000
    reports = {}
    for scale in [1.0, 0.5]:
        q = probes(b, c, scale)
        raw = responses(b, q, c, out)
        assert np.isfinite(raw).all()
        r = raw.reshape(-1, 3, 2, 2, 4, 2).transpose(0, 4, 1, 2, 3, 5)
        y = q["y"].reshape(-1, 1, 3, 2, 2, 2)
        cal = np.isin(q["split"][::12], ["validation", "fresh"])
        assert cal.sum() == 32 and (~cal).sum() == 100
        rng = np.random.default_rng(seed)
        noise = rng.normal(size=r.shape)
        label = "full" if scale == 1 else "half"
        np.savez_compressed(
            out / f"{label}.npz",
            **q,
            prediction=raw,
            innovations=noise,
            calibration=cal,
        )
        for sd in c["response_sd_m"]:
            noisy = r + sd * noise
            for name, ids in [
                ("all", [0, 1, 2]),
                ("reinforce", [1]),
                ("cancel", [2]),
            ]:
                for signed in [True, False]:
                    f = features(noisy[:, :, ids], y[:, :, ids], signed)
                    suffix = "signed" if signed else "unsigned"
                    key = f"{label}_{name}_{suffix}_{sd}"
                    reports[key] = classify(
                        f, cal, c, np.random.default_rng(seed + 1)
                    )
    primary = reports["full_all_signed_0.16"]
    old = json.loads((out / "gates.json").read_text())
    gates = [g["decision"] for g in old["gates"][:4]] + [primary["decision"]]
    result = dict(
        names=NAMES,
        probes=PROBES,
        primary=primary,
        gates=gates,
        decision=next((g for g in gates if g != "PASS"), "PASS"),
        historical_method=old["gates"][4]["estimate"],
        panels=reports,
    )
    write(out / "paired.json", result)
    return result


def figure(out: Path, result: dict):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    old = json.loads((out / "recovery.json").read_text())[0]
    panels = [
        old,
        result["panels"]["full_all_unsigned_0.16"],
        result["primary"],
    ]
    for ax, r, title in zip(
        axes,
        panels,
        [
            "Original sampling",
            "Paired • unsigned error",
            "Paired • signed response",
        ],
    ):
        matrix = np.array(r["confusion"])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                color="white" if v > 55 else "black",
            )
        ax.set(
            xticks=range(4),
            yticks=range(4),
            xticklabels=NAMES,
            yticklabels=NAMES,
            xlabel="Recovered",
            ylabel="Generating",
            title=title,
        )
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle(
        "Strategy recovery   |   100 independent test parents   •   12 responses   •   SD 0.16 m"
    )
    fig.savefig(out / "paired.png", dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--panel", choices=["pilot", "verify"], default="pilot"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    start = perf_counter()
    args.config = Path("config/doorway_paired.json")
    execute(args)
    result = paired(args.out)
    figure(args.out, result)
    print(result["gates"], result["primary"]["recall"], result["decision"])
    write(
        args.out / "paired_manifest.json",
        dict(
            parent=BASE,
            seconds=perf_counter() - start,
            files={
                p.name: digest(p) for p in args.out.iterdir() if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    main()
