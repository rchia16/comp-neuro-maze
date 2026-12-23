"""Local diagnostic pilot, independent of the locked PBS campaign."""

from pathlib import Path
import argparse
import json
import itertools
import time
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from flex_policy import Agent
from recovery_batch import NAMES, paired_panel, rollout, fit_step, layout


@torch.no_grad()
def assess(a, c, seed, stage, path, version):
    templates = c["templates"] if version == "mixed" else [2, 7, 8]
    reps = c["repeats_per_side_variant"] * (1 if version == "mixed" else 4)
    keys, u = paired_panel(
        version, reps, templates, c["panel_seed"] + 100 * seed
    )
    # Common schedules for each paired model comparison, disjoint across folds.
    grid = np.array(
        [
            (k, s, v, int(ctrl), j % reps)
            for j, (k, s, v, ctrl, _) in enumerate(keys)
        ]
    )
    roles = {"R": {}, "H": {"cap": c["H"]}}
    if version == "mixed" and stage != "acquisition":
        if a.name in ["A", "B", "C"]:
            roles["K0"] = {"limit": 0}
        if a.name == "C":
            roles.update(no_spatial={"remove": 0}, no_other={"remove": 1})
    save = dict(grid=grid)
    for role, restriction in roles.items():
        done, t, actions, _ = rollout(a, keys, u, **restriction)
        if role == "H" and np.max(t[:, 10]) > c["H"]:
            raise ValueError("budget")
        save[role] = np.column_stack((done, t, actions)).astype(np.int32)
    np.savez_compressed(path / f"{stage}-{version}.npz", **save)


def worker(args):
    root, c, name, seed = args
    torch.set_num_threads(1)
    start = time.monotonic()
    path = root / f"{name}-{seed}"
    if path.exists():
        return
    tmp = root / f".{name}-{seed}-{os.getpid()}"
    tmp.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    a = Agent(name)
    with torch.no_grad():
        a.read.bias[0] += c["bias_change"]
    opt = torch.optim.Adam(a.parameters(), lr=c["lr"])
    history = []
    prev = 0
    for stage, b in zip(
        ("acquisition", "early", "late"), c["batch_checkpoints"]
    ):
        for i in range(prev, b):
            history.append(fit_step(a, opt, seed, i, c["pressure"]))
        torch.save(a.state_dict(), tmp / f"{stage}.pt")
        a.eval()
        assess(a, c, seed, stage, tmp, c["version"])
        if stage != "acquisition":
            assess(a, c, seed, stage, tmp, "legacy")
        a.train()
        prev = b
    (tmp / "train.json").write_text(json.dumps(history))
    tmp.rename(path)
    print(name, seed, round(time.monotonic() - start, 2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/recovery"))
    p.add_argument("--config", type=Path, default=Path("config/recovery.json"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--index", type=int)
    args = p.parse_args()
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    c = json.loads(args.config.read_text())
    assert c["reference"] == 1338 and c["version"] == "mixed"
    tasks = [
        (root, c, m, s)
        for s, m in itertools.product(c["seeds"], ["A", "C", "B", *NAMES[:3]])
    ]
    files = [
        "flex_policy.py",
        "flex_world.py",
        "model_a.py",
        "recovery_batch.py",
        "recovery_pilot.py",
    ]
    info = dict(
        config=c,
        source={
            f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files
        },
        models=NAMES,
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    manifest = root / "design.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != info:
            raise ValueError("use new output directory")
    else:
        temp = root / f".design-{os.getpid()}"
        temp.write_text(json.dumps(info, indent=2))
        temp.replace(manifest)
        with (root / "geometry.jsonl").open("w") as out:
            for k, v, s, ctrl in itertools.product(
                c["templates"], range(4), [1, -1], [True, False]
            ):
                out.write(
                    json.dumps(layout(k, s, v, ctrl, c["version"])[0]) + "\n"
                )
    if args.index is not None:
        worker(tasks[args.index])
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(worker, tasks))


if __name__ == "__main__":
    main()
