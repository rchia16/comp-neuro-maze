"""Local sequential diagnosis, with a separate limited verification phase."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
import traceback
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from diagnostic_correction import blackout, calibrate
from diagnostic_report import summarize
from diagnostic_models import (
    ROTATION_MACS, InterfaceControl, MotionControl, OriginalControl,
)
from diagnostic_probes import (
    analytic_motion, analytical_gate, correction, interfaces,
)
from evaluate_representation import measure
from pretrain_spatial import Prior, competence, fit
from representation_data import Replay, replay
from run_representation import archive, atomic, digest, learn, manifest, save
from train_representation import CAPS, CHECKPOINTS


def checked(path: Path, hashes: dict):
    if hashes[path.name] != digest(path):
        raise ValueError(f"Source hash mismatch {path}")
    return torch.load(path, weights_only=True)


def prepare(base, config, seed, folder, source):
    """Load paired archive or generate the same deterministic fresh draws."""
    data = {}
    n = config["windows"]
    source_hashes = {}
    for name, code, probe in (("target", "B", "train"),
                              ("new_B", "B", "clean"),
                              ("new_A", "A", "clean"),
                              ("blind", "B", "blind")):
        if source is None:
            if name == "target":
                panel = replay(base, seed, 3, base["batch"] * base["updates"],
                               "B", "train")
            else:
                panel = replay(base, seed, 4, base["validation_windows"],
                               code, probe, stream=2)
        else:
            path = source / f"{name}.npz"
            hashes = json.loads((source / "splits.json").read_text())["files"]
            if digest(path) != hashes[name]:
                raise ValueError(f"Changed replay {path}")
            source_hashes[name] = hashes[name]
            with np.load(path) as arrays:
                panel = Replay(torch.from_numpy(arrays["x"]),
                               torch.from_numpy(arrays["y"]), arrays["parent"],
                               arrays["distance_m"], arrays["censored"])
        if name != "target":
            panel = Replay(**{k: v[:n] for k, v in asdict(panel).items()})
        data[name] = panel
        archive(folder / f"{name}.npz", asdict(panel))
    if not torch.equal(data["new_A"].y, data["new_B"].y):
        raise ValueError("Unpaired validation targets")
    panels = blackout(base, config, seed)
    archive(folder / "blackout.npz", {
        f"{condition}_{time}_{k}": v
        for (condition, time), panel in panels.items()
        for k, v in asdict(panel).items()})
    jacobian = calibrate(data["target"])
    gate, traces = analytical_gate(panels, jacobian, config)
    save(folder / "gate.json", gate)
    archive(folder / "reference.npz", traces)
    save(folder / "data_hashes.json", dict(
        source=source_hashes, saved={p.name: digest(p)
                                    for p in folder.glob("*.npz")}))
    if not gate["passed"]:
        raise RuntimeError(f"Analytical validation failed on seed {seed}")
    return data, panels, jacobian


def priors(base, seed, folder, source):
    if source is not None:
        hashes = json.loads((source / "prior_hashes.json").read_text())
        states = checked(source / "priors.pt", hashes)
        banks = {}
        for name, state in states.items():
            bank = Prior(name == "general")
            bank.load_state_dict(state)
            banks[name] = bank.eval().requires_grad_(False)
        costs = json.loads((source / "costs.json").read_text())
        save(folder / "source_priors.json", hashes)
    else:
        n = base["batch"] * base["pretrain_updates"]
        banks, costs = fit(base, seed, replay(base, seed, 1, n, "A", "train"))
        atomic(folder / "priors.pt", torch.save,
               {k: v.state_dict() for k, v in banks.items()})
    scores = competence(base, seed, banks)
    save(folder / "competence.json", scores)
    save(folder / "pretraining.json", costs)
    if not scores["passed"]:
        raise RuntimeError("Prior failed the original competence gate")
    return banks


def train_or_load(model, data, base, penalty, path, source, curves):
    """Reuse unmodified fits. Save separate new weights and learning curves."""
    if source is not None:
        info = json.loads((source / "complete.json").read_text())
        weights = checked(source / "checkpoint_100.pt", info["hashes"])
        model.load_state_dict(weights)
        if isinstance(model, OriginalControl):
            training = info["training"]
            training["forward_macs"] += training["windows"] * ROTATION_MACS
        save(path.with_suffix(".json"), dict(
            source=str(source), sha256=info["hashes"]["checkpoint_100.pt"],
            training=info["training"]))
        return model.eval()

    def checkpoint(step, total):
        percent = 100 * step / base["updates"]
        if percent in CHECKPOINTS:
            row, _ = measure(model, data["new_B"], "new_B")
            curves.append(dict(fit=path.stem, percent=percent,
                               windows=step * base["batch"],
                               forward_macs=total,
                               **row))

    checkpoint(0, 0)
    costs = learn(model, data["target"], base, penalty, checkpoint)
    costs["parameters"] = sum(p.numel() for p in model.parameters())
    costs["trainable"] = sum(p.numel() for p in model.parameters()
                             if p.requires_grad)
    atomic(path, torch.save, model.state_dict())
    save(path.with_suffix(".json"), dict(training=costs, sha256=digest(path)))
    before = model.infer(data["new_B"].x)
    model.load_state_dict(torch.load(path, weights_only=True))
    after = model.infer(data["new_B"].x)
    if not all(torch.equal(before[k], after[k]) for k in before):
        raise RuntimeError("Checkpoint replay mismatch")
    return model.eval()


def motion_probes(model, data, family, mode, penalty, folder):
    rows, traces = [], {}
    for name in ("new_B", "blind"):
        modes = ["intact"]
        if family == "C":
            modes += ["remove_prior", "remove_unrelated", "fixed", "bypass"]
        for intervention in modes:
            scores, arrays = measure(model, data[name], name,
                                     intervention=intervention)
            rows.append(dict(family=family, motion=mode, penalty=penalty,
                             panel=name, intervention=intervention, **scores))
            for k, v in arrays.items():
                traces[f"{name}_{intervention}_{k}"] = v
    archive(folder / f"{family}_{mode}_{penalty}.npz", traces)
    return rows


def diagnose(base, config, seed, folder, source, prepared, verify):
    """Restrict replication to the contrasts selected for verification."""
    data, panels, jacobian = prepared
    banks = priors(base, seed, folder, source)
    curves, motion, spatial, stages = [], [], [], []
    for name in ("new_B", "blind"):
        motion.append(dict(family="analytic", motion="baseline", penalty=0,
                           panel=name, intervention="intact",
                           **analytic_motion(data[name])))
    penalties = config["penalties"] if not verify else [0]
    for penalty in penalties:
        # Fixed-cost objectives differ by a constant, so fit only once.
        for family in ("current", "recurrent", "A", "B", "C", "C_general"):
            if penalty and family in ("current", "recurrent", "A"):
                continue
            if verify and family not in config["verify_motion"]:
                continue
            for mode in ("raw", "shared"):
                torch.manual_seed(seed)
                model = MotionControl(family, banks, mode)
                path = folder / f"{family}_{mode}_{penalty}.pt"
                old = None
                if mode == "raw" and model.direct and source:
                    old = source / f"{family}_{penalty}"
                train_or_load(model, data, base, penalty, path, old, curves)
                motion.extend(motion_probes(model, data, family, mode,
                                            penalty, folder))
        for family in ("A", "B", "C", "C_general", "C_random"):
            if penalty and family == "A":
                continue
            if verify and family not in config["verify_frozen"]:
                continue
            torch.manual_seed(seed)
            cls = InterfaceControl if family.startswith("C") else OriginalControl
            model = cls(family, banks)
            key = f"{family}_{penalty}"
            old = source / key if source else None
            train_or_load(model, data, base, penalty,
                          folder / f"{key}.pt", old, curves)
            if family in ("A", "B", "C"):
                rows, raw = correction(model, panels, jacobian, config,
                                       config["caps"])
                spatial.extend(dict(family=family, penalty=penalty, **r)
                               for r in rows)
                archive(folder / f"correction_{key}.npz", raw)
                for name in ("new_B", "blind"):
                    scores, _ = measure(model, data[name], name)
                    motion.append(dict(family=family, motion="original",
                                       penalty=penalty, panel=name,
                                       intervention="intact", **scores))
            if family == "B":
                scores, raw = measure(model, data["new_B"], "new_B")
                stages.append(dict(family=family, penalty=penalty,
                                   stage="baseline", **scores))
                archive(folder / f"interface_{key}.npz", raw)
            elif family.startswith("C"):
                rows, raw = interfaces(model, data["new_A"], data["new_B"],
                                       base)
                stages.extend(dict(family=family, penalty=penalty, **r)
                              for r in rows)
                archive(folder / f"interface_{key}.npz", raw)
    for name, rows in (("learning", curves), ("motion", motion),
                       ("correction", spatial), ("interface", stages)):
        pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False)


def run(root: Path, config: dict, base: dict, pilot_only: bool) -> None:
    source = Path(config["source"])
    if source.exists():
        previous = json.loads((source / "manifest.json").read_text())
        if previous["config"] != base:
            raise ValueError("Incompatible source configuration")
        for name, value in previous["source"].items():
            if digest(Path(name)) != value:
                raise ValueError(f"Changed source {name}")
    phases = [("pilot", config["pilot"])]
    if not pilot_only:
        phases.append(("verification", config["verification"]))
    for phase, seeds in phases:
        print(phase, flush=True)
        runs = {}
        for seed in seeds:
            folder = root / phase / str(seed)
            folder.mkdir(parents=True)
            old = None
            if phase == "pilot" and source.exists():
                old = source / str(seed)
            runs[seed] = folder, old, prepare(base, config, seed, folder, old)
        for seed, inputs in runs.items():
            start = perf_counter()
            diagnose(base, config, seed, *inputs, phase == "verification")
            seconds = perf_counter() - start
            save(inputs[0] / "timing.json", dict(seconds=seconds))
            print(f"Completed {phase} seed {seed}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("config/mechanistic.json"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    base = json.loads(Path(config["base_config"]).read_text())
    seeds = config["pilot"] + config["verification"]
    if (len(seeds) != len(set(seeds)) or not config["pilot"]
            or set(config["verification"]) & set(base["seeds"])
            or not 0 < config["windows"] <= base["validation_windows"]
            or not 0 < config["coupling_rate"] <= 1
            or min(config["sensor_sd"], config["blackout_sd_m"]) <= 0
            or not 0 < config["recovery_fraction"] <= 1
            or 0 not in config["penalties"]
            or not {0, 16}.issubset(config["caps"])
            or not set(config["caps"]).issubset(CAPS)
            or not set(config["penalties"]).issubset(base["penalties"])
            or not set(config["verify_frozen"]) >= {"B", "C"}
            or not set(config["verify_motion"]) >= {"B", "C"}):
        parser.error("Invalid seeds, windows, noise, coupling or budgets")
    root = args.out or Path("results") / ("mechanistic_" + uuid4().hex[:10])
    root.mkdir(parents=True, exist_ok=False)
    print(root, flush=True)
    torch.set_num_threads(1)
    metadata = manifest(dict(diagnostic=config, base=base))
    for code in [Path(__file__), *Path(".").glob("diagnostic_*.py")]:
        metadata["source"][code.name] = digest(code)
    save(root / "manifest.json", metadata)
    start = perf_counter()
    status = dict(command=sys.argv, state="running")
    save(root / "status.json", status)
    try:
        run(root, config, base, args.pilot_only)
        summarize(root)
        status.update(state="complete")
    except Exception:
        status.update(state="failed", error=traceback.format_exc())
        raise
    finally:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = peak * (1 if sys.platform == "darwin" else 1024)
        status.update(seconds=perf_counter() - start, peak_bytes=peak_bytes)
        save(root / "status.json", status)


if __name__ == "__main__":
    main()
