"""Controlled blackout with aligned square walls and no privileged map."""

import numpy as np
import torch
from torch import Tensor

from diagnostic_models import ROTATION_MACS
from pretrain_spatial import odometry
from representation_data import FRAMES, SCALE_M, Replay, layouts, mapping, rays

CONDITIONS = ("continuous", "missing", "restored", "ambiguous", "unfamiliar")
TIMES = (5, 6, 7, 8)


def blackout(base: dict, config: dict, seed: int) -> dict:
    """Paired prefixes in the first target-training square of this seed.

    Start at random positions facing a common wall. Translate without
    turning. The final three observations at rest do not add motion noise.
    """
    n = config["windows"]
    rng = np.random.default_rng([seed, 310])
    side = layouts(seed, 3, base["parents"])[0]
    start = rng.uniform(-.8, .8, (n, 1, 2))
    steps = np.zeros((n, FRAMES, 2))
    steps[:, 1:6] = rng.uniform(-.28, .28, (n, 5, 2))
    relative = steps.cumsum(1)
    xy = start + relative
    motion = np.zeros((n, FRAMES, 3))
    motion[:, :, :2] = steps
    motion[:, 1:3, :2] += rng.normal(0, .035, (n, 2, 2))
    motion[:, 3:6, :2] += rng.normal(
        0, config["blackout_sd_m"], (n, 3, 2))
    yaw = np.zeros((n, FRAMES))
    ranges = rays(xy, yaw, np.full_like(yaw, side)) / SCALE_M - .75
    noise = rng.normal(0, config["sensor_sd"], (n, FRAMES, 4))
    features = ranges[:, :, :4] @ mapping(base, "B") + noise
    decoy = rng.uniform(-1.5, 1.5, (n, 1, 2))
    false = rays(decoy, yaw[:, :1], np.full((n, 1), side))
    false = (false[..., :4] / SCALE_M - .75) @ mapping(base, "B")
    endpoints = relative[:, -1]
    bearing = np.arctan2(-endpoints[:, 1], -endpoints[:, 0])
    y = np.column_stack((endpoints, yaw[:, -1], ranges[:, -1], bearing))
    distance = np.linalg.norm(steps, axis=2).sum(1)
    panels = {}
    for condition in CONDITIONS:
        cues = features.copy()
        mask = np.ones_like(yaw)
        if condition != "continuous":
            mask[:, 3:6] = 0
        if condition == "missing":
            mask[:, 6:] = 0
        elif condition == "ambiguous":
            cues[:, 6:] = false + noise[:, 6:]
        elif condition == "unfamiliar":
            cues[:, 6:] = (ranges[:, 6:, :4] @ mapping(base, "unseen")
                           + noise[:, 6:])
        x = np.concatenate((cues * mask[..., None], mask[..., None], motion),
                           axis=-1)
        for t in TIMES:
            prefix = np.zeros_like(x)
            prefix[:, -(t + 1):] = x[:, :t + 1]
            panels[condition, t] = Replay(
                torch.Tensor(prefix), torch.Tensor(y), np.zeros(n, int),
                distance, np.zeros_like(ranges, dtype=bool))
    return panels


def calibrate(training: Replay) -> Tensor:
    """Fit the sensory displacement Jacobian [2,4] on target training only."""
    visible = training.x[:, -1, 4].bool()
    sensor = training.x[visible, -1, :4]
    rays_mixed = training.y[visible, 3:7]
    encoder = torch.linalg.lstsq(rays_mixed.double(), sensor.double(),
                                 driver="gels").solution.float()
    geometry = torch.tensor([[-1., 0., 1., 0.], [0., -1., 0., 1.]])
    return geometry @ encoder / SCALE_M


def innovation(x: Tensor, xy: Tensor, jacobian: Tensor) -> Tensor:
    """Measured minus predicted sensory displacement from the first cue."""
    first = x[:, :, 4].argmax(1)
    anchor = x[torch.arange(len(x)), first, :4]
    diff = x[:, -1, :4] - anchor
    return (diff - xy @ jacobian) * x[:, -1, 4:5]


def reference(x: Tensor, jacobian: Tensor, config: dict) -> dict:
    """Fuse two noisy views with motion, using the public task noise model."""
    xy = odometry(x)[:, :2]
    prior_var = 2 * .035**2 + 3 * config["blackout_sd_m"]**2
    sensory_var = 2 * config["sensor_sd"]**2
    precision = jacobian @ jacobian.T / sensory_var
    covariance = torch.linalg.inv(torch.eye(2) / prior_var + precision)
    gain = jacobian.T @ covariance / sensory_var
    corrected = xy + innovation(x, xy, jacobian) @ gain
    posterior = torch.where(x[:, -1, 4].bool(),
                            covariance.trace(), 2 * prior_var)
    return dict(xy=corrected, variance=posterior,
                macs=ROTATION_MACS + 16)


@torch.no_grad()
def couple(record: dict, x: Tensor, jacobian: Tensor, rate: float) -> dict:
    """Append one pose-gradient update per executed refinement step.

    Reuse the frozen estimator's state and budget. The new pose term uses
    only the anchor/current sensory difference. Head uncertainty
    describes the state before correction. It is not recalibrated.
    """
    output = record["output"].clone()
    xy = output[:, :2]
    steps = record["iterations"]
    calls = steps * x[:, -1, 4].long()
    gain = rate * jacobian.T / (jacobian.square().sum() / 2)
    for k in range(int(calls.max())):
        rows = torch.where(calls > k)[0]
        xy[rows] += innovation(x[rows], xy[rows], jacobian) @ gain
    return dict(record, output=output, corrections=calls,
                macs=record["macs"] + 16 * calls)
