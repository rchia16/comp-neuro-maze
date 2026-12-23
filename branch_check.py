"""Paired test of a connected, longer opening versus a blind alley."""

from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import torch
from recovery_batch import layout, rollout, paired_panel, NAMES
from recovery_batch import diversion
from flex_policy import Agent


@torch.no_grad()
def check(root):
    torch.set_num_threads(1)
    cfg = json.loads((root / "design.json").read_text())["config"]
    dest = root / "branch"
    dest.mkdir(exist_ok=True)
    with (dest / "geometry.jsonl").open("w") as out:
        for v in range(4):
            for s in (1, -1):
                out.write(json.dumps(diversion(s, v, False)[0]) + "\n")
    stats = []
    for name in NAMES:
        a = Agent(name, 0)
        for seed in cfg["seeds"]:
            keys, u = paired_panel("mixed", 32, [8], seed=827001 + seed * 100)
            keys = keys[len(keys) // 2 :]
            u = u[len(keys) :]
            connected = [
                (8, s, v, False, "diversion") for _, s, v, _, _ in keys
            ]
            true = [(7, s, v, False, "mixed") for _, s, v, _, _ in keys]
            for stage in ("early", "late"):
                a.load_state_dict(
                    torch.load(
                        root / f"{name}-{seed}" / f"{stage}.pt",
                        weights_only=True,
                    )
                )
                save = {}
                for role, cap in [("R", None), ("H", cfg["H"])]:
                    done, t, acts, _ = rollout(
                        a, keys + connected + true, np.tile(u, (3, 1, 1)), cap
                    )
                    save[role] = np.column_stack((done, t, acts))
                    for j, kind in enumerate(
                        ("dead_end", "longer", "shorter")
                    ):
                        subset = slice(j * len(keys), (j + 1) * len(keys))
                        choice = t[subset, 11]
                        commit = (choice != 0).sum()
                        stats.append(
                            dict(
                                model=name,
                                seed=seed,
                                stage=stage,
                                role=role,
                                kind=kind,
                                n=len(keys),
                                success=done[subset].mean(),
                                committed=commit,
                                new=int((choice == 2).sum()),
                                conditional_new=(
                                    (choice == 2).sum() / commit
                                    if commit
                                    else None
                                ),
                            )
                        )
                    if not np.array_equal(
                        t[: len(keys), 11], t[len(keys) : 2 * len(keys), 11]
                    ):
                        raise ValueError(
                            "first choice changed across identical cues"
                        )
                np.savez_compressed(
                    dest / f"{name}-{seed}-{stage}.npz", **save
                )
    df = pd.DataFrame(stats)
    df.to_csv(dest / "results.csv", index=False)
    print(
        df.groupby("kind").agg(
            {"success": ["min", "mean", "max"], "conditional_new": "mean"}
        )
    )
    print(
        df.groupby("kind").success.apply(
            lambda s: ((s <= 0.05) | (s >= 0.95)).sum()
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    check(parser.parse_args().root)
