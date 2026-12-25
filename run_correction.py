"""First-return development pilot. Requires a fresh output directory."""

import argparse
from datetime import datetime, timezone
import json
from math import nan
from pathlib import Path
import sys
from time import perf_counter
import traceback

import pandas as pd
import torch
from torch import Tensor

from correction_models import CorrectionModel, calibration
from correction_report import summarize
from diagnostic_correction import blackout, reference
from diagnostic_models import ROTATION_MACS
from diagnostic_probes import analytical_gate
from pretrain_spatial import odometry
from representation_data import SCALE_M, Replay, layouts
from run_representation import archive, atomic, digest, learn, manifest, save
from train_representation import CAPS

CONDITIONS = {"continuous": "continuous", "missing": "missing",
              "restored": "restored", "misleading": "ambiguous",
              "remapped": "unfamiliar"}


def validate(config: dict) -> None:
    """Reserve disjoint parent and noise streams before generating data."""
    pairs = config["seed_pairs"]
    seeds = [s for pair in pairs for s in pair]
    widths = config["gru_widths"]
    counts = [config[k] for k in ("windows", "batch", "updates")]
    if (config["version"] != "aligned-correction-v0.1" or not pairs
            or any(len(pair) != 2 for pair in pairs)
            or len(set(seeds)) != len(seeds)
            or not widths or len(set(widths)) != len(widths)
            or any(type(i) != int or i <= 0 for i in seeds + counts + widths)
            or config["penalty"] != 0
            or not {0, 16} <= set(config["caps"]) <= set(CAPS)
            or config["caps"] != sorted(set(config["caps"]))
            or any(not 0 < config[k] < 1 for k in (
                "sensor_sd", "blackout_sd_m", "capacity_margin",
                "cost_margin", "position_margin_m"))):
        raise ValueError("Invalid version, paired seeds, dimensions or costs")


def training_data(base: dict, config: dict, seed: int) -> Replay:
    """One valid or absent endpoint per independent training trajectory."""
    n = config["batch"] * config["updates"]
    panels = blackout(base, dict(config, windows=n), seed)
    data = panels["restored", 6]
    data.x[1::3] = panels["continuous", 6].x[1::3]
    data.x[2::3] = panels["missing", 6].x[2::3]
    return data


def cache_features(x: Tensor) -> Tensor:
    """Flatten the masked history and append integrated displacement."""
    return torch.cat((x.flatten(1), odometry(x)[:, :2]), -1)


def lookup(keys: Tensor, targets: Tensor, x: Tensor) -> dict:
    """One nearest training window, first index breaks ties."""
    query = cache_features(x)
    distances = (query[:, None] - keys).square().sum(-1)
    return dict(output=targets[distances.argmin(1)],
                preparation=ROTATION_MACS, estimator=keys.numel(),
                macs=ROTATION_MACS + keys.numel())


def score(data: Replay, record: dict, **labels) -> pd.DataFrame:
    """Keep all attempts and pairing keys. Undefined errors stay missing."""
    output = record["output"]
    dimensions = min(output.shape[1], data.y.shape[1])
    error = output[:, :dimensions] - data.y[:, :dimensions]
    position = error[:, :2].norm(dim=1)
    boundary = torch.full_like(position, nan)
    if error.shape[1] >= 7:
        boundary = SCALE_M * error[:, 3:7].abs().mean(1)
    valid = torch.isfinite(output).all(1)
    return pd.DataFrame(dict(
        labels, window=range(len(position)), success=valid.numpy(),
        x_m=output[:, 0], y_m=output[:, 1], pose_m=position,
        boundary_m=boundary, macs=record["macs"],
        **{key: record.get(key, 0) for key in (
            "iterations", "corrections", "preparation", "estimator",
            "stopping", "routing", "refinement", "correction")}))


def run_pair(folder: Path, config: dict, base: dict, seed: int,
             development: int) -> list:
    """Save the split before calibration. Reuse each fit at every cap."""
    folder.mkdir()
    training = training_data(base, config, seed)
    panels = blackout(base, config, development)
    tests = {key: panels[name, 6] for key, name in CONDITIONS.items()}
    arrays = {"train_x": training.x, "train_y": training.y}
    for name, panel in tests.items():
        arrays[name + "_x"] = panel.x
        arrays[name + "_y"] = panel.y
    archive(folder / "windows.npz", arrays)
    save(folder / "split.json", dict(
        train_seed=seed, development_seed=development,
        side_m=[layouts(i, 3, base["parents"])[0]
                for i in (seed, development)],
        sha256=digest(folder / "windows.npz")))

    start = perf_counter()
    j, gain = calibration(training, config)
    keys = cache_features(training.x)
    costs = dict(setup_seconds=perf_counter() - start,
                 cache_preparation_macs=len(keys) * ROTATION_MACS,
                 calibration_macs=None, pretraining_macs=0)
    gate, _ = analytical_gate(panels, j, config)
    save(folder / "gate.json", dict(gate, gain=gain.tolist()))
    if not gate["passed"]:
        raise RuntimeError(f"Information gate failed for seed {seed}")

    rows = []
    for condition, data in tests.items():
        labels = dict(seed=seed, condition=condition, mode="none", cap=nan,
                      parameters=nan)
        analytic = reference(data.x, j, config)
        result = dict(output=analytic["xy"], preparation=ROTATION_MACS,
                      correction=16, macs=analytic["macs"])
        rows.append(score(data, result, model="analytic", **labels))
        rows.append(score(data, lookup(keys, training.y, data.x),
                          model="cache", **labels))

    fits = [("A", 0), ("B", 0)]
    fits.extend(("recurrent", w) for w in config["gru_widths"])
    for family, width in fits:
        torch.manual_seed(seed)
        model = CorrectionModel(family, width, config, j, gain)
        name = f"GRU{width}" if width else family
        parameters = sum(p.numel() for p in model.parameters())
        start = perf_counter()
        fit = learn(model, training, {**base, **config}, config["penalty"],
                    lambda step, work: None)
        fit.update(parameters=parameters, seconds=perf_counter() - start)
        costs[name] = fit
        save(folder / "training.json", costs)
        model.eval().requires_grad_(False)
        atomic(folder / (name + ".pt"), torch.save, model.state_dict())
        caps = [16] if model.direct else config["caps"]
        modes = ["none", "fixed"]
        if not model.direct:
            modes.append("loop")
        for condition, data in tests.items():
            for cap in caps:
                for mode in modes:
                    record = model.infer(data.x, cap, mode)
                    rows.append(score(
                        data, record, seed=seed, condition=condition,
                        model=name, parameters=parameters,
                        cap=nan if model.direct else cap, mode=mode))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("config/correction_v01.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    validate(config)
    path = Path(config["base_config"])
    base = json.loads(path.read_text())
    torch.set_num_threads(1)
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    metadata = manifest(dict(pilot=config, base=base))
    for code in [Path(__file__), *Path(".").glob("correction_*.py"),
                 *Path(".").glob("diagnostic_*.py"), args.config, path]:
        metadata["source"][str(code)] = digest(code)
    metadata.update(command=[sys.executable, *sys.argv], state="running",
                    utc=datetime.now(timezone.utc).isoformat())
    save(root / "manifest.json", metadata)
    try:
        rows = []
        for seed, dev in config["seed_pairs"]:
            rows.extend(run_pair(root / str(seed), config, base, seed, dev))
        windows = pd.concat(rows, ignore_index=True)
        windows.to_csv(root / "windows.csv", index=False)
        summarize(root, windows, config)
        metadata.update(state="complete",
                        failures=int((~windows.success).sum()))
    except Exception:
        metadata.update(state="failed", error=traceback.format_exc())
        raise
    finally:
        metadata.update(seconds=perf_counter() - start, files={
            p.relative_to(root).as_posix(): digest(p)
            for p in root.rglob("*") if p.is_file() and
            p.name != "manifest.json"})
        save(root / "manifest.json", metadata)
    print(root)


if __name__ == "__main__":
    main()
