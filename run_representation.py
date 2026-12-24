"""Local development only. Atomic units are one seed/family/penalty fit."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from importlib.metadata import version
from pathlib import Path
import platform
import os
import subprocess
import sys
from time import perf_counter
import traceback
from uuid import uuid4

import numpy as np
import torch

from analyze_representation import analyze
from evaluate_representation import measure, panels, probes
from pretrain_spatial import Prior, competence, fit
from representation_data import identify, layouts, posterior, replay
from resource_cost import ForwardCounter
from train_representation import CHECKPOINTS, FAMILIES, Estimator


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def atomic(path: Path, writer, value) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as handle:
        writer(value, handle)
    temporary.replace(path)


def save(path: Path, value) -> None:
    raw = json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
    atomic(path, lambda text, f: f.write(text.encode()), raw + "\n")


def archive(path: Path, arrays: dict) -> None:
    atomic(path, lambda data, f: np.savez_compressed(f, **data), arrays)


def manifest(config: dict) -> dict:
    files = [*Path(".").glob("*representation*.py"),
             Path("pretrain_spatial.py"),
             Path("resource_cost.py"), Path("spatial_belief.py")]
    raw = json.dumps(config, sort_keys=True).encode()
    return dict(config=config, config_sha256=sha256(raw).hexdigest(),
                commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True).strip(),
                source={str(p): digest(p) for p in files},
                python=sys.version, platform=platform.platform(),
                processor=platform.processor(), cpus=os.cpu_count(),
                machine=platform.machine(),
                dependencies={p: version(p) for p in (
                    "torch", "numpy", "pandas", "matplotlib")},
                numpy=np.__version__, threads=torch.get_num_threads())


def prepare(root: Path, config: dict, seed: int):
    """Persist reproducible sensor/target data separately from model output."""
    directory = root / str(seed)
    directory.mkdir(exist_ok=True)
    data = panels(config, seed)
    for name, split, updates, code, stream in (
            ("prior", 1, config["pretrain_updates"], "A", 1),
            ("target", 3, config["updates"], "B", 1),
            ("adapt", 3, config["updates"] // 10, "unseen", 3)):
        data[name] = replay(config, seed, split, config["batch"] * updates,
                            code, "train", stream)
    for probe in ("clean", "missing", "blind"):
        data["competence_" + probe] = replay(
            config, seed, 2, config["validation_windows"], "A", probe)
    sizes = {str(i): layouts(seed, i, config["parents"]).tolist()
             for i in (1, 2, 3, 4, 90)}
    hashes = {}
    for key, panel in data.items():
        arrays = {k: np.asarray(v) for k, v in asdict(panel).items()}
        if key in ("paired", "null"):
            arrays["reference_p"] = posterior(panel.x).numpy()
        path = directory / (key + ".npz")
        if not path.exists():
            archive(path, arrays)
        with np.load(path) as saved:
            for k, v in arrays.items():
                if not np.array_equal(saved[k], v):
                    raise ValueError(f"Replay mismatch in {key} {k}")
        hashes[key] = digest(path)
    split = dict(side_m=sizes, files=hashes)
    split_path = directory / "splits.json"
    if split_path.exists() and json.loads(split_path.read_text()) != split:
        raise ValueError("Changed data or splits")
    if not split_path.exists():
        save(split_path, split)
    check = identify(data["paired"], data["null"], config["gates"])
    save(directory / "identifiability.json", check)
    return data, check["passed"]


def learn(model, data, config, penalty, checkpoint):
    """One equal-exposure pass. Forward counts exclude validation."""
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=config["learning_rate"])
    total = 0
    losses = []
    batch = config["batch"]
    for step, (x, y) in enumerate(zip(data.x.split(batch),
                                      data.y.split(batch)), 1):
        counter = ForwardCounter(model)
        loss, extra = model.objective(x, y, penalty, config["normalizer_macs"])
        counter.close()
        if not torch.isfinite(loss):
            raise ArithmeticError(f"Nonfinite loss at update {step}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += counter.macs + extra
        losses.append(loss.item())
        checkpoint(step, total)
    return dict(forward_macs=total, windows=len(data.x), losses=losses)


def run_fit(directory, config, seed, family, penalty, banks, costs, data):
    path = directory / f"{family}_{penalty}"
    path.mkdir(exist_ok=True)
    if (path / "complete.json").exists():
        return
    start = perf_counter()
    torch.manual_seed(seed)
    model = Estimator(family, banks)
    rows, traces = [], {}
    prior_cost = sum(costs[k]["forward_macs"] for k in banks
                     if any(banks[k] is b for b in model.bank.values()))

    def collect(percent, name, cap, mode, result, training, adaptation=0):
        means, arrays = result
        key = f"{percent}_{name}_{cap}_{mode}"
        rows.append(dict(percent=percent, probe=name, cap=cap,
                         intervention=mode, key=key, prior_macs=prior_cost,
                         train_macs=training, adapt_macs=adaptation,
                         windows=percent * len(data["target"].x) // 100,
                         **means))
        for field, array in arrays.items():
            traces[key + "__" + field] = array

    def checkpoint(step, total):
        percent = 100 * step / config["updates"]
        if percent not in CHECKPOINTS:
            return
        percent = int(percent)
        target = path / f"checkpoint_{percent}.pt"
        atomic(target, torch.save, model.state_dict())
        if percent != 100:
            for name in ("new_B", "paired", "shift"):
                for cap in ((16,) if model.direct else (0, 16)):
                    result = measure(model, data[name], name, cap)
                    collect(percent, name, cap, "intact", result, total)

    checkpoint(0, 0)
    training = learn(model, data["target"], config, penalty, checkpoint)
    model.eval()
    baseline = model.infer(data["new_B"].x)
    model.load_state_dict(torch.load(path / "checkpoint_100.pt",
                                     weights_only=True))
    restored = model.infer(data["new_B"].x)
    if not torch.equal(baseline["output"], restored["output"]):
        raise RuntimeError("Failed checkpoint replay")
    panels_only = {k: v for k, v in data.items()
                   if k not in ("target", "prior", "adapt")
                   and not k.startswith("competence_")}
    for name, cap, mode, result in probes(model, banks, panels_only):
        collect(100, name, cap, mode, result, training["forward_macs"])

    adapted = Estimator(family, banks)
    adapted.load_state_dict(model.state_dict())
    adaptation = learn(adapted, data["adapt"], config, penalty,
                       lambda step, total: None)
    atomic(path / "adapted.pt", torch.save, adapted.state_dict())
    for name in ("new_unseen", "new_B"):
        collect(100, name, 16, "adapted", measure(adapted, data[name], name),
                training["forward_macs"], adaptation["forward_macs"])
    archive(path / "windows.npz", traces)
    save(path / "metrics.json", rows)
    save(path / "complete.json", dict(
        family=family, penalty=penalty, seed=seed, training=training,
        adaptation=adaptation, seconds=perf_counter() - start,
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters()
                      if p.requires_grad),
        hashes={p.name: digest(p) for p in path.iterdir()
                if p.suffix in (".pt", ".npz", ".json")}))


def pilot(root: Path, config: dict) -> str:
    datasets = {}
    passed = []
    for seed in config["seeds"]:
        datasets[seed], valid = prepare(root, config, seed)
        passed.append(valid)
    if not all(passed):
        return "blocked_identifiability"
    priors = {}
    for seed, data in datasets.items():
        directory = root / str(seed)
        weights = directory / "priors.pt"
        record = directory / "prior_hashes.json"
        if record.exists():
            for name, value in json.loads(record.read_text()).items():
                if digest(directory / name) != value:
                    raise ValueError(f"Changed pretraining file {name}")
            banks = {}
            for key, state in torch.load(weights, weights_only=True).items():
                bank = Prior(key == "general")
                bank.load_state_dict(state)
                banks[key] = bank.eval().requires_grad_(False)
            costs = json.loads((directory / "costs.json").read_text())
            result = json.loads((directory / "competence.json").read_text())
        else:
            banks, costs = fit(config, seed, data["prior"])
            result = competence(config, seed, banks)
            atomic(weights, torch.save,
                   {k: b.state_dict() for k, b in banks.items()})
            save(directory / "costs.json", costs)
            save(directory / "competence.json", result)
            save(record, {name: digest(directory / name) for name in (
                "priors.pt", "costs.json", "competence.json")})
        priors[seed] = banks, costs
        passed.append(result["passed"])
    if not all(passed):
        return "blocked_competence"
    for seed, data in datasets.items():
        for penalty in config["penalties"]:
            for family in FAMILIES:
                run_fit(root / str(seed), config, seed, family, penalty,
                        *priors[seed], data)
    analyze(root)
    return "development_complete_review_required"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("config/representation.json"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = json.loads(args.config.read_text())
    if (config["updates"] % 20 or min(config["batch"], config["updates"],
            config["pretrain_updates"], config["parents"], config["pairs"],
            config["validation_windows"], config["normalizer_macs"]) <= 0
            or len(set(config["seeds"])) != len(config["seeds"])
            or not config["seeds"] or not config["penalties"]):
        parser.error("Require positive sizes, unique seeds and 20-step blocks")
    root = args.out or Path("results") / ("representation_" + uuid4().hex[:10])
    info = manifest(config)
    if args.resume:
        if (not args.out or
                json.loads((root / "manifest.json").read_text()) != info):
            parser.error("Resume requires identical code and configuration")
        for path in root.glob("*/*/complete.json"):
            for key, value in json.loads(path.read_text())["hashes"].items():
                if digest(path.parent / key) != value:
                    raise ValueError(f"Changed output {path.parent / key}")
    else:
        root.mkdir(parents=True, exist_ok=False)
        save(root / "manifest.json", info)
    print(root, flush=True)
    start = perf_counter()
    log = dict(command=sys.argv,
               started=datetime.now(timezone.utc).isoformat(),
               state="running")
    status = root / ("attempt_" + uuid4().hex[:10] + ".json")
    save(status, log)
    try:
        log["state"] = pilot(root, config)
        print(log["state"])
    except Exception:
        log.update(state="failed", error=traceback.format_exc())
        raise
    finally:
        peak = None
        if os.name == "posix":
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak *= 1 if sys.platform == "darwin" else 1024
        log.update(seconds=perf_counter() - start, peak_bytes=peak)
        save(status, log)
    if log["state"].startswith("blocked"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
