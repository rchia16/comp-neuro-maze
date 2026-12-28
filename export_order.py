"""Offline AudioMaze export. No model imports or participant data."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from order_motion import commands, grid, trace

CONFIG = Path(__file__).with_name("config") / "shared_order.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_audio(root, pins):
    for name, expected in pins.items():
        raw = (root / name).read_bytes()
        blob = f"blob {len(raw)}\0".encode() + raw
        if hashlib.sha1(blob).hexdigest() != expected:
            raise ValueError(f"AudioMaze source mismatch {name}")


def audit_mock(root):
    base = root / "examples/v042_synthetic_acquisition/beh"

    def read(name):
        with (base / (name + ".tsv")).open() as f:
            return list(csv.DictReader(f, delimiter="\t"))

    path, obs = read("trajectory"), read("spatial_observations")
    for r in obs:
        pose = json.loads(r["pose"])
        matches = [
            s
            for s in path
            if all(s[k] == r[k] for k in ("attempt_id", "map_id", "pose_revision"))
        ]
        if not any(
            np.allclose(
                pose,
                [float(s[k]) for k in ("x_m", "y_m", "heading_rad")],
                rtol=0,
                atol=1e-7,
            )
            for s in matches
        ):
            raise ValueError("Unmatched observation")
    return dict(
        poses=len(path),
        snapshots=len(obs),
        rays=[len(json.loads(r["rays"])) for r in obs],
    )


def fixtures(root):
    from longitudinal.score import contrasts, shortcut

    f = json.loads((root / "examples/longitudinal/expected.json").read_text())
    scores = contrasts(
        {
            (stage, *key.split("/")): n / 100
            for stage in ("early", "late")
            for key, n in zip(f["cells"], f[stage])
        }
    )
    short = shortcut(
        [
            dict(probe_id=k, first_choice="new" if i < n else "old")
            for k, (n, total) in f["committed"].items()
            for i in range(total)
        ]
    )
    return [
        scores["A"],
        scores["F"],
        scores["early"]["I"],
        scores["late"]["I"],
        scores["J"],
        short["F_S"],
    ]


def scene(x, y, w):
    def rect(a, b, c, d):
        return [[a, b], [c, b], [c, d], [a, d]]

    return dict(
        maze_id="AM-ORDER",
        polygon=rect(-1, -4, 6, 4),
        obstacles=[rect(x, -4, x + 0.08, y - w / 2), rect(x, y + w / 2, x + 0.08, 4)],
        centerline=[[0, 0], [x, y]],
    )


def decode_pcm(raw, p):
    """Fixed matched windows. No geometry, events, range or pitch labels."""
    b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
    a = b[:, 0] + 256 * b[:, 1] + 65536 * b[:, 2]
    signal = np.where(a >= 2**23, a - 2**24, a).reshape(-1, 2).mean(1)
    result = []
    for az in p["angles_deg"]:
        offset = round(48000 * np.interp(az, [-50, 50], [0.49, 0.01]))
        window = signal[offset : offset + 960]
        if len(window) != 960 or not np.any(window):
            raise ValueError("Incomplete tone")
        hz = np.argmax(np.abs(np.fft.rfft(window, n=8192))) * 48000 / 8192
        result.append(np.clip(np.log10(5000 / hz), 0, 1))
    return result


def render(engine, layout, seed):
    from longitudinal.stimuli import Scanner, pcm24

    scan = Scanner(
        dict(engine=engine),
        dict(contact=engine["boundary_contact"]),
        scene(*layout),
        seed,
        "identity",
    )
    blocks = []
    for i in range(11):
        audio, info, _ = scan.block([0.0, 0.0, 0.0])
        if not i:
            rays = info["observations"][0]["rays"]
        if info["sample"] != 2400 * i or np.max(np.abs(audio)) >= 1:
            raise ValueError("Invalid clock or peak")
        blocks.append(audio)
    # Stop exactly before scan two's first onset. Preserve scan one's final tone.
    raw = pcm24(np.concatenate(blocks)[:24480])
    pcm = decode_pcm(raw, engine["C_scan"])
    abstract = np.clip((np.array([r["range_m"] for r in rays]) - 0.4) / 3.1, 0, 1)
    return pcm, abstract, hashlib.sha256(raw).hexdigest()


def layouts(cfg, seed):
    rng = np.random.default_rng(seed)
    n = 2 * cfg["train"] + 4 * cfg["groups"]
    x = rng.uniform(2.25, 2.95, n)
    y = rng.uniform(0.18, 0.92, n) * rng.choice([-1, 1], n)
    w = rng.uniform(0.76, 1.14, n)
    # Balanced test quartets, independent widths and unseen depth bands.
    for i in range(2 * cfg["train"], n, 4):
        x[i : i + 4] = [2.12, 2.12, 3.03, 3.03] + rng.uniform(-0.06, 0.06, 4)
        y[i : i + 4] = np.abs(y[i : i + 4]) * [-1, 1, -1, 1]
    return np.stack([x, y, w], axis=1)


def export(root, panel, out):
    cfg = json.loads(CONFIG.read_text())
    check_audio(root, cfg["pins"])
    sys.path.insert(0, str(root.resolve()))
    engine = json.loads((root / "config/default.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    from maze import Maze

    # The earliest possible front wall bounds every trajectory.
    envelope = Maze(scene(2.06, 0, 0.76))
    motion = {}
    for split in ("train", "test"):
        movement = np.array([commands(*g) for g in grid(cfg, split)])
        paths = np.array([[trace(c) for c in bank] for bank in movement])
        for point in paths.reshape(-1, 3)[::10]:
            if not envelope.valid(point[:2], 0.15):
                raise ValueError("Body contact")
        if paths[..., 0].max() + 0.15 >= 2.06 or abs(paths[..., 1]).max() + 0.15 >= 4:
            raise ValueError("Outside common free space")
        motion[split] = movement
        motion[split + "_trace"] = paths
    np.savez_compressed(out / "motion.npz", **motion)
    manifest = dict(
        id=cfg["id"],
        panel=panel,
        audio=cfg["audio"],
        config=digest(CONFIG),
        mock=audit_mock(root),
        fixture_pp=fixtures(root),
        engine=engine["audio"],
        scan=engine["C_scan"],
        contact=engine["boundary_contact"],
        files={"motion.npz": digest(out / "motion.npz")},
    )
    for seed in cfg["panels"][panel]:
        layout = layouts(cfg, seed)
        rows = [render(engine, row, seed + i) for i, row in enumerate(layout)]
        if render(engine, layout[0], seed)[2] != rows[0][2]:
            raise ValueError("PCM replay mismatch")
        pcm, rays, hashes = map(np.array, zip(*rows))
        file = out / f"{seed}.npz"
        np.savez_compressed(file, layout=layout, pcm=pcm, rays=rays, hashes=hashes)
        manifest["files"][file.name] = digest(file)
    (out / "export.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("panel", choices=["dev", "verify"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.root, args.panel, args.out)
