"""Frozen Stage 3 probes. No scoring fields enter the model."""

from copy import deepcopy

import numpy as np
import torch

from pretrain_spatial import angle_error
from representation_data import SCALE_M, Replay, ambiguity, replay
from train_representation import CAPS, Estimator, spatial_loss


def panels(config: dict, seed: int) -> dict[str, Replay]:
    """New paths on training sizes and disjoint development sizes."""
    n = config["validation_windows"]
    result = {}
    for split, geometry in ((3, "seen"), (4, "new")):
        for code in ("A", "B", "unseen", "cosmetic"):
            result[f"{geometry}_{code}"] = replay(
                config, seed, split, n, code, stream=2)
    for probe in ("motion", "sensor", "missing", "shift", "blind"):
        result[probe] = replay(config, seed, 4, n, "B", probe, stream=2)
    result["paired"] = ambiguity(config, seed)
    result["null"] = ambiguity(config, seed, True)
    return result


def measure(model: Estimator, data: Replay, probe: str, cap: int = 16,
            intervention: str = "intact") -> tuple[dict, dict]:
    """Return population summaries and ordered per-window traces."""
    record = model.infer(data.x, cap, intervention)
    mu, lv = record["output"].chunk(2, -1)
    sd = (.5 * lv.clamp(-7, 3)).exp()
    delta = mu - data.y
    position = delta[:, :2].norm(dim=1)
    bearing = angle_error(delta[:, 8]).abs()
    eligible = data.y[:, :2].norm(dim=1) > .05
    bearing[~eligible] = torch.nan
    linear = [0, 1, 3, 4, 5, 6, 7]
    covered = delta[:, linear].abs() <= 1.96 * sd[:, linear]
    record.update(
        pose_m=position, bearing_rad=bearing,
        heading_rad=angle_error(delta[:, 2]).abs(),
        boundary_m=delta[:, 3:7].abs().mean(1) * SCALE_M,
        withheld_m=delta[:, 7].abs() * SCALE_M,
        coverage95=covered.float().mean(1),
        loss=spatial_loss(record["output"], data.y),
        primary=(record["route"] == 1).float(),
        unrelated=(record["route"] == 2).float())
    if probe in ("paired", "null"):
        forward = data.y[:, 0] > 0
        record["accuracy"] = ((mu[:, 0] >= 0) == forward).float()
        prob = torch.special.ndtr(mu[:, 0] / sd[:, 0])
        record["brier"] = (prob - forward.float()).square()
    arrays = {key: value.numpy() for key, value in record.items()}
    if not np.isfinite(arrays["output"]).all():
        raise ArithmeticError("Nonfinite prediction")
    means = {key: float(np.nanmean(value)) for key, value in arrays.items()
             if value.ndim == 1 and key != "route"}
    means["drift_per_m"] = float(position.sum()) / data.distance_m.sum()
    return means, arrays


def probes(model: Estimator, bank: dict, data: dict):
    """Yield all frozen comparisons and preserve the original parameters."""
    for name, panel in data.items():
        caps = (16,) if model.direct else CAPS
        for cap in caps:
            yield name, cap, "intact", measure(model, panel, name, cap)
        if model.family != "C":
            continue
        for mode in ("bypass", "remove_prior", "remove_unrelated",
                     "fixed", "perturb", "remove_path", "remove_boundary"):
            yield name, 16, mode, measure(model, panel, name, 16, mode)
        for key in ("general", "random", "unrelated"):
            swap = deepcopy(model)
            swap.bank["primary"] = bank[key]
            yield name, 16, "swap_" + key, measure(swap, panel, name)
