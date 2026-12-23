"""Check saved predictions and probe earlier C checkpoints without fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate_representation import measure
from pretrain_spatial import Prior
from representation_data import Replay
from run_representation import archive, digest, save
from train_representation import CHECKPOINTS, Estimator


def audit(root: Path, out: Path) -> None:
    """Replay each native checkpoint and compare acute effects during learning."""
    torch.set_num_threads(1)
    manifest = json.loads((root / "manifest.json").read_text())
    for name, expected in manifest["source"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Source changed since fitting {name}")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    count = 0
    panels = {}
    for path in sorted(root.glob("*/*/complete.json")):
        info = json.loads(path.read_text())
        seed, family, penalty = info["seed"], info["family"], info["penalty"]
        if seed not in panels:
            source = root / str(seed) / "new_B.npz"
            with np.load(source) as z:
                panels[seed] = Replay(torch.from_numpy(z["x"]),
                                      torch.from_numpy(z["y"]), z["parent"],
                                      z["distance_m"], z["censored"])
        panel = panels[seed]
        banks = {k: Prior(k == "general").requires_grad_(False)
                 for k in ("spatial", "random", "unrelated", "general")}
        model = Estimator(family, banks).eval()
        traces = {}
        with np.load(path.parent / "windows.npz") as raw:
            for percent in CHECKPOINTS:
                file = path.parent / f"checkpoint_{percent}.pt"
                if digest(file) != info["hashes"][file.name]:
                    raise ValueError(f"Checkpoint hash mismatch {file}")
                model.load_state_dict(torch.load(file, weights_only=True))
                intact, predictions = measure(model, panel, "new_B")
                for field, values in predictions.items():
                    key = f"{percent}_new_B_16_intact__{field}"
                    np.testing.assert_array_equal(values, raw[key])
                count += 1
                if family != "C":
                    continue
                for mode in ("remove_prior", "remove_unrelated", "bypass"):
                    score, changed = measure(model, panel, "new_B", 16, mode)
                    key = f"{percent}_{mode}"
                    rows.append(dict(
                        seed=seed, penalty=penalty, percent=percent,
                        intervention=mode, primary=intact["primary"],
                        unrelated=intact["unrelated"],
                        delta_boundary_m=(score["boundary_m"]
                                          - intact["boundary_m"]),
                        delta_pose_m=score["pose_m"] - intact["pose_m"],
                        delta_macs=score["macs"] - intact["macs"]))
                    for field, values in changed.items():
                        traces[key + "__" + field] = values
        if traces:
            archive(out / f"{seed}_{penalty}.npz", traces)
    pd.DataFrame(rows).to_csv(out / "acute.csv", index=False)
    save(out / "audit.json", dict(checkpoints=count,
                                  source=digest(Path(__file__)),
                                  manifest=digest(root / "manifest.json")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root, args.out)


if __name__ == "__main__":
    main()
