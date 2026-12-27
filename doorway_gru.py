"""CN-DSU-R2. Frozen GRU response comparisons on matched movement pairs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from analyse_doorway import interval, write
from doorway_baselines import Direct, inputs
from doorway_paired import paired, figure, responses, classify, features
from doorway_trials import SCALE, trajectory
from representation_data import rotate
from run_doorway import digest, execute

BASE = "a46c7c441b14a0adf558c19e2f07e95ed5a5eefd"


def support(b: dict) -> dict:
    """Empirical ranges of each input and true lateral half-change."""
    bounds = {}
    for k in [3, 4, 5]:
        ids = (b["split"] == "train") & (b["k"] == k)
        y = b["y"][ids, 1].reshape(-1, 2)
        change = (y[:, 0] - y[:, 1]) / 2
        values = [abs(b["translation"][ids]), abs(b["turn"][ids]), change]
        vec = b["y"][ids].reshape(-1, 2, 2)
        values.append(np.linalg.norm(vec[:, 0] - vec[:, 1], axis=1) / 2)
        bounds[k] = [[v.min(), v.max()] for v in values]
    return bounds


def movements(
    depth: float, lateral: float, bounds: dict, quantile: float
) -> np.ndarray:
    """Choose from common feasible support before evaluating any model."""
    (t0, t1), (a0, a1) = bounds[5][:2]
    lo, hi = bounds[4][1]
    # Together h = t cos(a) + D sin(a). For yaw alone h = D sin(a).
    low = max(depth * np.sin(lo), *[bounds[k][2][0] for k in bounds])
    high = min(depth * np.sin(hi), *[bounds[k][2][1] for k in bounds])
    if not 0 < low < high:
        raise ValueError("No common movement support")
    h = np.linspace(low, high, 101)[:, None]
    a = np.linspace(a0, a1, 101)[None, :]
    t = (h - depth * np.sin(a)) / np.cos(a)
    valid = (t >= t0) & (t <= t1)
    for k, norm in [
        (4, h * np.hypot(1, lateral / depth)),
        (5, np.hypot(h, lateral * np.sin(a))),
    ]:
        minimum, maximum = bounds[k][3]
        valid &= (norm >= minimum) & (norm <= maximum)
    ii, jj = np.where(valid)
    if not len(ii):
        raise ValueError("No feasible joint trajectory")
    i = ii[int(quantile * len(ii))]
    j = int(np.median(jj[ii == i]))
    d = h[i, 0]
    return np.array([[d, 0], [0, np.arcsin(d / depth)], [t[i, j], a[0, j]]])


def matched(b: dict, full: dict, c: dict) -> dict:
    """Keep R1 parent, anchor, scan, delay and innovations, replace motion."""
    bounds = support(b)
    rng = np.random.default_rng(c[c["panel"]][0] + 7100)
    q = {
        k: full[k].copy()
        for k in (
            "x",
            "motion",
            "y",
            "turn",
            "shift",
            "anchor_row",
            "split",
            "parent",
            "delay",
            "calibration",
            "innovations",
        )
    }
    for start in range(0, len(q["x"]), 12):
        depth = b["depth"][q["anchor_row"][start]]
        plans = movements(
            depth, b["y"][q["anchor_row"][start], 1], bounds, rng.random()
        )
        for n, (shift, turn) in enumerate(plans):
            for i in range(start + n * 4, start + n * 4 + 4):
                sign = 2 * (i % 2) - 1
                t, a = sign * shift, sign * turn
                row = q["anchor_row"][i]
                pose, j = trajectory(c, q["delay"][i], t, a, 0, False)
                inc = np.diff(pose, axis=0)
                inc[:, :2] = rotate(inc[:, :2], -pose[:-1, 2])
                x = b["x"][row].copy()
                x[1:, -3:] += inc / SCALE
                np.testing.assert_array_equal(
                    x[: j + 1], full["x"][i, : j + 1]
                )
                np.testing.assert_array_equal(x[-1], full["x"][i, -1])
                q["x"][i] = x
                q["motion"][i] = inc
                q["shift"][i], q["turn"][i] = t, a
                q["y"][i] = rotate(b["y"][row] - [0, t], -a)
    h = changes(q["y"])[:, :, :, 1]
    np.testing.assert_allclose(
        h, np.broadcast_to(h[:, :1, :1], h.shape), atol=1e-10
    )
    for index, k in enumerate([3, 4, 5]):
        for v, (lo, hi) in zip(
            [
                abs(q["shift"].reshape(-1, 3, 4)[:, index]),
                abs(q["turn"].reshape(-1, 3, 4)[:, index]),
                h[:, index],
                np.linalg.norm(changes(q["y"])[:, index], axis=-1),
            ],
            bounds[k],
        ):
            assert v.min() >= lo - 1e-9 and v.max() <= hi + 1e-9
    return q


def changes(v: np.ndarray) -> np.ndarray:
    """Signed vector half-difference for each opposite-motion pair."""
    a = v.reshape(-1, 3, 2, 2, 2)
    return (a[:, :, :, 0] - a[:, :, :, 1]) / 2


def evaluate_gru(out: Path, s: int, q: dict, b: dict) -> np.ndarray:
    state = torch.load(
        out / f"{s}_gru.pt", map_location="cpu", weights_only=True
    )
    model = Direct(b["x"].shape[1:], state["width"], True)
    model.load_state_dict(state["weights"])
    model.eval()

    def predict(x):
        with torch.no_grad():
            return (
                np.concatenate(
                    [model(v).numpy() for v in inputs(x, "gru").split(512)]
                )
                + state["mean"]
            )

    with np.load(out / f"predictions_{s}.npz") as data:
        np.testing.assert_allclose(
            predict(b["x"][:512]), data["gru"][:512], atol=1e-6
        )
    return predict(q["x"])


def signature(q: dict, gru: np.ndarray, c: dict, gate: dict) -> dict:
    """Positive distance difference favours geometry. Never force a label."""
    rng = np.random.default_rng(c[c["panel"]][0] + 8200)
    test = ~q["calibration"]
    ref = q["prediction"]
    g = np.stack([changes(p)[test] for p in gru])
    delta = {}
    for i, name in enumerate(["current", "held", "geometry", "cache"]):
        delta[name] = np.linalg.norm(
            g - changes(ref[:, i])[test], axis=-1
        ).mean((2, 3))
    delta["cache_minus_geometry"] = delta["cache"] - delta["geometry"]
    scores = {k: interval(v, c, rng) for k, v in delta.items()}
    diff = scores["cache_minus_geometry"]
    verdict = "unresolved"
    if gate["decision"] == "PASS":
        for name, adv in [("geometry", diff["lo"]), ("cache", -diff["hi"])]:
            if (
                adv > c["margin_m"]
                and scores[name]["hi"] < c["error_m"]
                and (delta[name] < delta["held"]).mean(axis=1).min() > 0.5
                and (
                    np.sign(diff["seeds"]) == (1 if name == "geometry" else -1)
                ).all()
            ):
                verdict = name + "-like"
    gain = [
        changes(q["y"])[test],
        changes(ref[:, 2])[test],
        changes(ref[:, 3])[test],
        g.mean(0),
    ]
    return dict(
        label=verdict,
        distances=scores,
        held_win_fraction={
            name: (delta["held"] > delta[name]).mean(1).tolist()
            for name in ["geometry", "cache"]
        },
        per_probe_lateral_m={
            name: v[..., 1].mean((0, 2)).tolist()
            for name, v in zip(["target", "geometry", "cache", "gru"], gain)
        },
    )


def investigate(out: Path) -> dict:
    c = json.loads((out / "effective.json").read_text())
    seed, seeds = c[c["panel"]]
    b = dict(np.load(out / "trials.npz"))
    prior = json.loads((out / "paired.json").read_text())
    result = dict(support=support(b), original_gates=prior["gates"])
    for label in ("full", "half", "matched"):
        if label == "matched":
            q = matched(b, dict(np.load(out / "full.npz")), c)
            q["prediction"] = responses(b, q, c, out)
            np.savez_compressed(out / "matched.npz", **q)
        else:
            q = dict(np.load(out / f"{label}.npz"))
        r = (
            q["prediction"]
            .reshape(-1, 3, 2, 2, 4, 2)
            .transpose(0, 4, 1, 2, 3, 5)
        )
        f = features(r + 0.16 * q["innovations"], None, True)
        gate = classify(
            f, q["calibration"], c, np.random.default_rng(seed + 6001)
        )
        if label != "matched":
            assert (
                gate["confusion"]
                == prior["panels"][label + "_all_signed_0.16"]["confusion"]
            )
        gru = np.stack([evaluate_gru(out, s, q, b) for s in seeds])
        np.save(out / f"gru_{label}.npy", gru)
        result[label] = dict(recovery=gate, **signature(q, gru, c, gate))
    result["decision"] = (
        "PASS"
        if (
            all(g == "PASS" for g in prior["gates"])
            and all(
                result[k]["label"] == "geometry-like"
                for k in ["full", "matched"]
            )
        )
        else "REVISE"
    )
    write(out / "gru.json", result)
    return result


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
    args.config = Path("config/doorway_gru.json")
    execute(args)
    figure(args.out, paired(args.out))
    result = investigate(args.out)
    print(result["decision"], result["original_gates"])
    for k in ["full", "half", "matched"]:
        print(k, result[k]["label"], result[k]["recovery"]["recall"])
    write(
        args.out / "gru_manifest.json",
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
