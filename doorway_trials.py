"""Factorial doorway trials in wall coordinates. Last dimension is forward, left."""

from itertools import product
import numpy as np
from observations import encode
from representation_data import rotate

SCALE = np.array([8.0, 8.0, np.pi])
FAN = np.arange(10, -11, -1)


def ranges(pose, depth, edges, angles):
    """Intersect a cap-limited beam with an infinite perforated line."""
    x, y, h = pose.T
    a = h[:, None] + angles
    r = (depth - x[:, None]) / np.maximum(np.cos(a), 1e-12)
    hit = y[:, None] + r * np.sin(a)
    gap = (hit > edges[0]) & (hit < edges[1])
    return np.where(gap, 8, np.minimum(8, r))


def trajectory(c, delay, translation, turn, bend, partial):
    n = max(c["delays"]) + c["views"] + 1
    t = np.arange(n)
    anchor = n - 1 - delay
    u = np.clip((t - anchor) / (delay - 1), 0, 1)
    pose = np.column_stack(
        [bend * np.sin(np.pi * u), translation * u, turn * u]
    )
    pose[-1] = pose[-2]
    if partial:
        pose[:anchor, 2] = c["step_rad"]
    return pose, anchor


def variants(c, split, rng):
    near, far = rng.choice(c["new_edges" if split == "opening" else "edges"])
    d = rng.uniform(*c["translation_m"])
    a = rng.uniform(*c["turn_rad"])
    if split == "translation":
        d = c["new_translation_m"]
    if split == "rotation":
        a = c["new_turn_rad"]
    bend = rng.choice([-1, 1]) * c["bend_m"] if split == "curve" else 0
    for delay in c["delays"]:
        for side in [-1, 1]:
            edges = sorted([near * side, far * side])
            for k in (1, 2, 7):
                yield delay, k, edges, 0, 0, 0
            for sign in [-1, 1]:
                yield delay, 3, edges, sign * d, 0, 0
                yield delay, 4, edges, 0, sign * a, 0
                yield delay, 5, edges, sign * d / 2, sign * a * (
                    1 if split != "combination" else -1
                ) / 2, bend
        for edges in product(*c["partial"]):
            yield delay, 6, edges, 0, 0, 0


def generate(c: dict, seed: int, noise=1.0) -> dict:
    """Assign independent parents first. Couple all innovations within parent."""
    rows = []
    step = c["step_rad"]
    n = max(c["delays"]) + c["views"] + 1
    for split, count in c["parents"].items():
        for i in range(count):
            parent = len(rows)
            rng = np.random.default_rng(
                [seed, list(c["parents"]).index(split), i]
            )
            depth = rng.uniform(*c["depth_m"])
            origin = rng.uniform(-5, 5, 2)
            angle = rng.uniform(-np.pi, np.pi)
            eps = rng.normal(size=(n, 21)) * noise * c["sd"]
            eta = rng.normal(size=(n, 3)) * noise * c["motion_sd"]
            eta[0] = 0
            for delay, k, bins, d, a, bend in variants(c, split, rng):
                edges = depth * np.tan(step * np.asarray(bins))
                pose, j = trajectory(c, delay, d, a, bend, k == 6)
                delta = np.diff(pose, axis=0, prepend=pose[:1])
                delta[:, :2] = rotate(delta[:, :2], -np.roll(pose[:, 2], 1))
                motion = (delta + eta) / SCALE
                mask = np.zeros_like(eps)
                if k == 1:
                    mask[-c["views"] :] = 1
                elif k == 6:
                    mask[j - 1, -9:] = 1
                    mask[j, :9] = 1
                elif k != 7:
                    mask[j - c["views"] + 1 : j + 1] = 1

                def observe(angles, m):
                    r = ranges(pose, depth, edges, angles)
                    z = encode(r.reshape(-1, 3)).reshape(m.shape)
                    return np.column_stack(
                        ((z + eps[:, : m.shape[1]]) * m, m, motion)
                    ).astype("f")

                x = observe(FAN * step, mask)
                legacy = observe(
                    np.array([np.pi / 2, 0, -np.pi / 2]),
                    np.repeat(mask.max(1)[:, None], 3, 1),
                )
                centre = origin + rotate(
                    np.array([depth, edges.mean()]), angle
                )
                world = origin + rotate(pose[:, :2], angle)
                target = rotate(centre - world[-1], -angle - pose[-1, 2])
                rows.append(
                    dict(
                        parent=parent,
                        split=split,
                        k=k,
                        delay=delay,
                        anchor=j,
                        x=x,
                        legacy=legacy,
                        y=target,
                        edges=edges,
                        depth=depth,
                        pose=pose,
                        origin=origin,
                        angle=angle,
                        translation=d,
                        turn=a,
                        bend=bend,
                    )
                )
    return {key: np.array([r[key] for r in rows]) for key in rows[0]}


def validate(b: dict, c: dict) -> dict:
    """Independent complex arithmetic, inverse motion and pair checks."""
    p = b["pose"]
    z = p[:, :, 0] + 1j * p[:, :, 1]
    goal = b["depth"] + 1j * b["edges"].mean(1)
    truth = (goal - z[:, -1]) * np.exp(-1j * p[:, -1, 2])
    np.testing.assert_allclose(
        truth, b["y"][:, 0] + 1j * b["y"][:, 1], atol=1e-10
    )
    assert (p[:, :, 0] < b["depth"][:, None]).all()
    assert np.array_equal(p[:, -1], p[:, -2])
    assert len(np.unique(b["depth"])) == len(np.unique(b["parent"]))
    x = b["x"]
    assert (
        np.isfinite(x).all()
        and not (x[:, :, :21] * (1 - x[:, :, 21:42])).any()
    )
    for parent in np.unique(b["parent"]):
        group = b["parent"] == parent
        assert len(set(b["split"][group])) == 1
        for delay in c["delays"]:
            idx = np.where(group & (b["delay"] == delay))[0]
            for k in range(2, 6):
                ids = idx[b["k"][idx] == k]
                half = len(ids) // 2
                a, h = x[ids[:half]], x[ids[half:]]
                assert np.array_equal(a[:, :, -3:], h[:, :, -3:])
                assert np.array_equal(a[:, :, 21:], h[:, :, 21:])
                assert np.array_equal(a[:, [0, -1]], h[:, [0, -1]])
                assert np.all(
                    b["y"][ids[:half], 1] * b["y"][ids[half:], 1] < 0
                )
                assert np.all(np.any(a != h, axis=(1, 2)))
                assert np.array_equal(*np.split(b["legacy"][ids], 2))
                if k > 2:
                    j = b["anchor"][ids[0]]
                    for v in (a, h):
                        assert np.array_equal(v[0, : j + 1], v[1, : j + 1])
                        assert np.array_equal(v[0, -1], v[1, -1])
                    assert np.all(
                        np.linalg.norm(
                            np.diff(b["y"][ids].reshape(2, 2, 2), axis=1),
                            axis=-1,
                        )
                        > 1e-6
                    )
            v = x[idx[b["k"][idx] == 6]]
            j = b["anchor"][idx[0]]
            assert len(np.unique(v, axis=0)) == 4
            for t in [j - 1, j]:
                assert len(np.unique(v[:, t], axis=0)) == 2
    return dict(
        parents=len(np.unique(b["parent"])),
        trials=len(x),
        history_pairs=int(sum(b["k"] == 2) // 2),
        legacy_pairs_identical=True,
        integration_distinct=[2, 2, 4],
    )
