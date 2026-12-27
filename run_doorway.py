"""Run the local CN-DSU experiment in a fresh directory."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from analyse_doorway import analyse, balanced, write
from doorway_trials import generate, validate
from doorway_reference import references
from doorway_baselines import cache, fit
from plot_doorway import plot


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def independent(b, c):
    """Recompute ray intersections and increments independently for clean data."""
    p = b["pose"]
    h = p[:, :, 2]
    delta = np.diff(p, axis=1, prepend=p[:, :1])
    z = (delta[:, :, 0] + 1j * delta[:, :, 1]) * np.exp(
        -1j * np.roll(h, 1, axis=1)
    )
    expected = np.stack([z.real / 8, z.imag / 8, delta[:, :, 2] / np.pi], -1)
    for key, angles in [
        ("legacy", np.deg2rad([90, 0, -90])),
        ("x", np.arange(10, -11, -1) * c["step_rad"]),
    ]:
        v = b[key]
        np.testing.assert_allclose(v[:, :, -3:], expected, atol=1e-7)
        m = len(angles)
        visible = v[:, :, m : 2 * m].astype(bool)
        from observations import inverse

        r = inverse(v[:, :, :m].reshape(-1, 3)).reshape(visible.shape)
        a = h[:, :, None] + angles
        cos = np.cos(a)
        along = (b["depth"][:, None, None] - p[:, :, :1]) / np.where(
            cos > 1e-10, cos, 1
        )
        bearing = np.arctan2(
            b["edges"][:, None, :] - p[:, :, 1:2],
            b["depth"][:, None, None] - p[:, :, :1],
        )
        through = (a > bearing[:, :, :1]) & (a < bearing[:, :, 1:])
        ref = np.where(through | (cos <= 1e-10), 8, np.minimum(along, 8))
        np.testing.assert_allclose(r[visible], ref[visible], atol=1e-5)
    return True


def execute(args):
    start = perf_counter()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    c = json.loads(args.config.read_text())
    if c["views"] < 2 or min(c["delays"]) < 2 or c["dt_s"] <= 0:
        raise ValueError(
            "Need two views, positive sampling interval and stationary final sample"
        )
    c["panel"] = args.panel
    seed, seeds = c[args.panel]
    write(out / "effective.json", c)
    paths = sorted(
        [
            *Path(".").glob("*doorway*.py"),
            Path("observations.py"),
            Path("representation_data.py"),
            Path("tests/test_doorway.py"),
            args.config,
        ]
    )
    sources = {str(p): digest(p) for p in paths}
    manifest = dict(
        command=sys.argv,
        source=sources,
        config=digest(out / "effective.json"),
        platform=platform.platform(),
        python=sys.version,
        numpy=np.__version__,
        torch=torch.__version__,
        cpu=platform.processor(),
        threads=torch.get_num_threads(),
        base="6af9bc2f69cfa4de9781c73a5159be0a3e7b5fb2",
    )
    write(out / "manifest.json", manifest)
    with (out / "regression.log").open("w") as f:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError("BLOCKED: see regression.log")
    manifest["regression_s"] = perf_counter() - start
    prep = perf_counter()
    b = generate(c, seed)
    np.savez_compressed(out / "trials.npz", **b)
    replay = generate(c, seed)
    checks = dict(
        regression=True,
        validation=validate(b, c),
        replay=all(np.array_equal(b[key], replay[key]) for key in b),
    )
    del replay
    splits = pd.DataFrame(
        {
            k: b[k]
            for k in [
                "parent",
                "split",
                "k",
                "delay",
                "depth",
                "turn",
                "translation",
                "bend",
            ]
        }
    )
    splits.to_csv(out / "splits.csv", index_label="trial")
    manifest["data"] = digest(out / "trials.npz")
    manifest["splits"] = digest(out / "splits.csv")
    assert np.array_equal(b["x"][b["k"] == 7][::2], b["x"][b["k"] == 7][1::2])
    checks["noise"] = {}
    for factor in [0, 1, 3]:
        batch = b if factor == 1 else generate(c, seed, factor)
        if factor == 0:
            checks["independent"] = independent(batch, c)
        tic = perf_counter()
        obs = references(
            batch["x"],
            dict(
                c,
                sd=c["sd"] * factor,
                motion_sd=(np.array(c["motion_sd"]) * factor).tolist(),
            ),
        )
        elapsed = perf_counter() - tic
        if factor == 1:
            refs = obs
            manifest["reference_s"] = elapsed
        error = np.linalg.norm(obs["bayes"] - b["y"], axis=1)
        info = b["k"] != 7
        hist = b["k"] == 2
        if factor == 0:
            checks["noiseless_m"] = error[info].max()
            np.testing.assert_allclose(
                obs["width"][info],
                np.diff(b["edges"]).ravel()[info],
                atol=1e-5,
            )
        correct = np.isclose(obs["map_ratio"], b["edges"].mean(1) / b["depth"])
        checks["noise"][factor] = dict(
            history=balanced(b["y"][hist], obs["bayes"][hist]),
            error_m=error[info].mean(),
            width_mae_m=abs(obs["width"] - np.diff(b["edges"]).ravel())[
                info
            ].mean(),
            ratio_accuracy=correct[info].mean(),
            mean_max_probability=obs["confidence"][info].mean(),
            brier_top=((correct - obs["confidence"]) ** 2)[info].mean(),
        )
    write(out / "checks.json", checks)
    if (
        not checks["replay"]
        or checks["noiseless_m"] >= 1e-5
        or checks["noise"][1]["history"] < 0.8
    ):
        raise RuntimeError("BLOCKED: see checks.json")
    train = b["split"] == "train"
    refs["mean"] = np.broadcast_to(b["y"][train].mean(0), b["y"].shape)
    tic = perf_counter()
    refs["cache"] = cache(b["x"], b["y"], train)
    from doorway_baselines import interventions

    for label, v in interventions(b["x"], b, seed):
        if label in ("reverse_motion", "removed"):
            v[train] = b["x"][train]
            refs["cache_" + label] = cache(v, b["y"], train)
    manifest["cache_three_panels_s"] = perf_counter() - tic
    manifest["cache_bytes"] = b["x"][train].nbytes + b["y"][train].nbytes
    np.savez_compressed(out / "references.npz", **refs)
    manifest["preparation_including_checks_s"] = perf_counter() - prep
    costs = []
    curves = []
    for s in seeds:
        print("fit", s, flush=True)
        pred, cost, curve = fit(b, c, s, out)
        np.savez_compressed(out / f"predictions_{s}.npz", **pred)
        costs.extend(cost)
        curves.extend(curve)
        pd.DataFrame(costs).to_csv(out / "costs.csv", index=False)
        pd.DataFrame(curves).to_csv(out / "learning.csv", index=False)
    analyse(out)
    plot(out)
    manifest["runtime_s"] = perf_counter() - start
    if sys.platform.startswith("linux"):
        import resource

        manifest["peak_rss_kib"] = resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
    write(out / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--config", type=Path, default=Path("config/doorway_v01.json")
    )
    parser.add_argument(
        "--panel", choices=["pilot", "verify"], default="pilot"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    execute(args)


if __name__ == "__main__":
    main()
