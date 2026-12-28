"""CN-AM-ORDER-01. Standalone fit and recovery from frozen offline exports."""

import argparse
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np
import scipy
import torch
from export_order import CONFIG, digest
from flex_score import contrasts, shortcut
from order_models import predict
from order_recovery import report, simulate
from steering import arc


def preflight(root, cfg, panel):
    m = json.loads((root / "export.json").read_text())
    if (m["panel"], m["config"], m["audio"]) != (panel, digest(CONFIG), cfg["audio"]):
        raise ValueError("Mismatched export")
    names = {"motion.npz"} | {f"{s}.npz" for s in cfg["panels"][panel]}
    if set(m["files"]) != names or any(
        digest(root / n) != m["files"][n] for n in names
    ):
        raise ValueError("Invalid input hashes")
    f = json.loads(CONFIG.with_name("replay_v2.json").read_text())
    s = contrasts(*f["maze"])
    fs = shortcut(*[["new"] * n + ["old"] * (10 - n) for n in f["shortcut_new"]])
    expected = [s["A"], s["F"], s["early"]["I"], s["late"]["I"], s["J"], fs["FS"]]
    np.testing.assert_allclose(m["fixture_pp"], expected, atol=1e-8)
    motion = dict(np.load(root / "motion.npz"))
    for split in ("train", "test"):
        for bank, paths in zip(motion[split], motion[split + "_trace"]):
            for cmd, path in zip(bank, paths):
                pose = (0.0, 0.0, 0.0)
                replay = []
                for v, u in cmd:
                    for _ in range(5):
                        pose = arc(pose, u, v, 0.02)
                        replay.append(pose)
                np.testing.assert_allclose(replay, path[1::2], atol=1e-6, rtol=0)
            np.testing.assert_allclose(bank[[2, 4]].sum(1), bank[[3, 5]].sum(1))
    for seed in cfg["panels"][panel]:
        data = np.load(root / f"{seed}.npz")
        if (
            len(np.unique(data["layout"], axis=0))
            != 2 * cfg["train"] + 4 * cfg["groups"]
        ):
            raise ValueError("Duplicated or missing layout")
        np.testing.assert_allclose(data["rays"], data["pcm"], atol=0.005, rtol=0)
    return motion


def targets(layout, pose):
    """Evaluator only. Complex reference independent of model integrator."""
    z = layout[:, 0] + 1j * layout[:, 1]
    a = (z[:, None, None] - pose[..., 0] - 1j * pose[..., 1]) * np.exp(
        -1j * pose[..., 2]
    )
    return np.stack((a.real, a.imag), -1)


def fit_panel(cfg, motion, data, seed, mode):
    rng = np.random.default_rng(seed + 3000)
    n, g = cfg["train"], cfg["groups"]
    layout = data["layout"]
    assignment = np.concatenate([rng.permutation(4) for _ in range(g)])
    test_cmd = motion["test"][assignment]
    test_pose = motion["test_trace"][assignment, :, -1, :]
    truth = targets(layout[2 * n :], test_pose[:, None]).reshape(g, 24, 2)
    labels = targets(layout[: 2 * n], motion["train_trace"][:, :, -1, :])
    obs = data[mode]
    arrays = dict(truth=truth, assignment=assignment)
    logs = {}
    for i, key in enumerate(("templates", "generators")):
        rows = slice(i * n, (i + 1) * n)
        pred, ablation, logs[key] = predict(
            cfg,
            obs[rows],
            labels[rows],
            obs[2 * n :],
            motion["train"],
            test_cmd,
            seed + 1000 + i,
        )
        arrays[key] = pred.reshape(7, g, 24, 2).transpose(1, 0, 2, 3)
    arrays["motion_only"] = ablation.reshape(g, 24, 2)
    for k, sigma in (("responses", cfg["noise_m"]), ("stress", cfg["stress_m"])):
        arrays[k] = simulate(arrays["generators"], cfg, rng, sigma)
    return arrays, logs


def describe(a):
    truth = a["truth"].reshape(-1, 4, 6, 2)

    def stats(p):
        delta = p[:, :, 2::2] - p[:, :, 3::2]
        e = np.linalg.norm(p - truth, axis=-1)
        return dict(
            error_m=float(e.mean()),
            by_variant_m=e.mean((0, 1)).tolist(),
            order_shift_m=float(np.linalg.norm(delta, axis=-1).mean()),
        )

    return [
        stats(x.reshape(-1, 4, 6, 2))
        for x in [*a["generators"].swapaxes(0, 1), a["motion_only"], truth]
    ]


def run(root, panel, out):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = json.loads(CONFIG.read_text())
    motion = preflight(root, cfg, panel)
    out.mkdir(parents=True, exist_ok=False)
    sources = [
        "export_order",
        "order_motion",
        "run_order",
        "order_models",
        "order_recovery",
        "doorway_baselines",
        "steering",
        "representation_data",
        "flex_score",
    ]
    info = dict(
        config=digest(CONFIG),
        export=digest(root / "export.json"),
        panel=panel,
        argv=sys.argv,
        python=sys.version,
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        torch=torch.__version__,
        source={s: digest(Path(__file__).with_name(s + ".py")) for s in sources},
    )
    for mode in ("pcm", "rays"):
        all_rows = []
        logs = []
        for seed in cfg["panels"][panel]:
            data = np.load(root / f"{seed}.npz")
            rows, log = fit_panel(cfg, motion, data, seed, mode)
            logs.append(log)
            all_rows.append(rows)
        arrays = {k: np.concatenate([r[k] for r in all_rows]) for k in rows}
        file = out / (mode + ".npz")
        np.savez_compressed(file, **arrays)
        result = report(arrays, cfg, cfg["panels"][panel][0] + 4000)
        info[mode] = dict(
            fits=logs, recovery=result, stats=describe(arrays), sha256=digest(file)
        )
        print(
            mode,
            [
                (k, r["seven"]["recall"])
                for k, r in result.items()
                if k.startswith("primary")
            ],
            flush=True,
        )
    info["decision"] = (
        "PASS"
        if all(
            info["pcm"]["recovery"][k][name]["passed"]
            for k in ("primary_xy", "primary_side")
            for name in ("seven", "nearest", "lookup")
        )
        else "REVISE"
    )
    info["elapsed_s"] = time.monotonic() - start
    (out / "report.json").write_text(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("panel", choices=["dev", "verify"])
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.root, a.panel, a.out)
