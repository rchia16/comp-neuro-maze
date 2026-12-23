"""Paired continuous square replays. Only x crosses the inference boundary."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

FRAMES = 9
SCALE_M = 4.0
OFFSETS = np.array([0, np.pi / 2, np.pi, -np.pi / 2, np.pi / 4])


@dataclass
class Replay:
    """x [N,T,8], y [N,9], and simulator diagnostics for offline use."""

    x: Tensor
    y: Tensor
    parent: np.ndarray
    distance_m: np.ndarray
    censored: np.ndarray


def mapping(config: dict, name: str) -> np.ndarray:
    """Orthogonal mixtures preserve Euclidean discriminability."""
    if name == "cosmetic":
        return mapping(config, "B")[:, [1, 0, 2, 3]]
    rng = np.random.default_rng(config["mapping_seeds"][name])
    return np.linalg.qr(rng.normal(size=(4, 4)))[0]


def rays(xy: np.ndarray, yaw: np.ndarray, side: np.ndarray) -> np.ndarray:
    """Distances in metres from centred positions along five rays."""
    angle = yaw[..., None] + OFFSETS
    unit = np.stack((np.cos(angle), np.sin(angle)), -1)
    gap = side[..., None, None] / 2 - np.sign(unit) * xy[..., None, :]
    return (gap / np.maximum(abs(unit), 1e-12)).min(-1)


def rotate(xy: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotate planar vectors counterclockwise by angle radians."""
    x, y = xy[..., 0], xy[..., 1]
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((c * x - s * y, s * x + c * y), -1)


def layouts(seed: int, split: int, parents: int) -> np.ndarray:
    """Independent continuous side lengths per parent (metres)."""
    rng = np.random.default_rng([seed, split, 0])
    return rng.uniform(5, 7, parents)


def replay(config: dict, seed: int, split: int, n: int, code: str,
           probe: str = "clean", stream: int = 1) -> Replay:
    """Split controls parent, stream controls trajectory."""
    if probe not in ("clean", "motion", "sensor", "missing", "shift",
                     "train", "blind"):
        raise ValueError(probe)
    rng = np.random.default_rng([seed, split, stream])
    parent = np.arange(n) % config["parents"]
    side = layouts(seed, split, config["parents"])[parent, None]
    # Smooth arcs include closed loops and near revisits. Limit the whole
    # path to the interior even after a sudden 0.25 m inward wall shift.
    phase = np.linspace(0, 1, FRAMES)
    start = rng.uniform(-1, 1, (n, 1, 2)) * (side[..., None] / 2 - .45)
    delta = rng.uniform(-1.4, 1.4, (n, 1, 2))
    delta[::8] = 0
    arc = np.stack((np.sin(2 * np.pi * phase),
                    1 - np.cos(2 * np.pi * phase)), -1)
    bend = rng.uniform(-.45, .45, (n, 1, 2))
    xy = start + phase[:, None] * delta + bend * arc
    limit = side[..., None] / 2 - .3
    xy = np.clip(xy, -limit, limit)
    yaw = rng.uniform(-np.pi, np.pi, (n, 1))
    turns = rng.normal(0, .125, (n, FRAMES))
    turns[:, 0] = 0
    yaw = yaw + turns.cumsum(1)
    steps = np.diff(xy, axis=1, prepend=xy[:, :1])
    body = rotate(steps, -np.roll(yaw, 1, axis=1))
    motion = np.concatenate((body, turns[..., None]), -1)
    noise = rng.normal(size=motion.shape) * [.035, .035, .018]
    motion += noise * (4 if probe == "motion" else 1)
    motion[:, 0] = 0
    sides = np.broadcast_to(side, yaw.shape).copy()
    if probe == "shift":
        sides[:, -1] -= .5
    distances = rays(xy, yaw, sides)
    visible = np.ones_like(yaw)
    visible[:, -4:-1] = 0
    if probe == "train":
        visible[rng.random(n) < .25, -1] = 0
    elif probe == "missing":
        visible[:, -1] = 0
    elif probe == "blind":
        visible[:] = 0
    features = (distances[..., :4] / SCALE_M - .75) @ mapping(config, code)
    features += rng.normal(size=features.shape) * (
        .12 if probe == "sensor" else .025)
    mask = visible[..., None]
    x = np.concatenate((features * mask, mask, motion), -1)
    pose = rotate(xy[:, -1] - xy[:, 0], -yaw[:, 0])
    heading = yaw[:, -1] - yaw[:, 0]
    bearing = np.arctan2(-pose[:, 1], -pose[:, 0]) - heading
    local = distances[:, -1] / SCALE_M - .75
    y = np.column_stack((pose, heading, local, bearing))
    return Replay(torch.Tensor(x), torch.Tensor(y), parent,
                  np.linalg.norm(steps, axis=-1).sum(1),
                  np.zeros_like(distances, dtype=bool))


def ambiguity(config: dict, seed: int, blind: bool = False) -> Replay:
    """Opposite starts, common end, no cues before the last stationary row."""
    rng = np.random.default_rng([seed, 90])
    n = config["pairs"]
    parent = np.arange(n) % config["parents"]
    side = layouts(seed, 90, config["parents"])[parent]
    end = rng.uniform(-1, 1, (n, 2)) * (side[:, None] / 2 - .5)
    yaw = rng.uniform(-np.pi, np.pi, n)
    d = rays(end, yaw, side)
    features = (d[:, :4] / SCALE_M - .75) @ mapping(config, "B")
    features += rng.normal(0, .025, features.shape)
    count = rng.integers(3, FRAMES - 1, n)
    moving = np.arange(FRAMES) >= FRAMES - 1 - count[:, None]
    moving[:, -1] = False
    x = np.zeros((n, FRAMES, 8))
    x[:, -1, :4], x[:, -1, 4] = features, 1
    x[:, :, 5:] = rng.normal(0, .13, (n, FRAMES, 3)) * moving[..., None]
    x[:, -1, 5:] = rng.normal(0, .035, (n, 3))
    x = np.repeat(x, 2, axis=0)
    sign = np.tile([1, -1], n)
    if not blind:
        # Independent motion noise across alternatives avoids a paired
        # cancellation shortcut. The null has a complete motion blackout.
        x[1::2, :-1, 5:] = (
            rng.normal(0, .13, (n, FRAMES - 1, 3)) * moving[:, :-1, None])
        signal = .32 * moving / count[:, None]
        x[:, :, 5] += sign[:, None] * signal.repeat(2, axis=0)
    else:
        x[:, :-1, 5:] = 0
    y = np.column_stack((.32 * sign, np.zeros((2 * n, 2)),
                         (d / SCALE_M - .75).repeat(2, axis=0),
                         np.where(sign == 1, np.pi, 0)))
    order = rng.permutation(2 * n)
    return Replay(torch.Tensor(x[order]), torch.Tensor(y[order]),
                  parent.repeat(2)[order], np.full(2 * n, .32),
                  np.zeros((2 * n, FRAMES, 5), bool))


def posterior(x: Tensor) -> Tensor:
    """Equal-prior Gaussian P(forward displacement | observed history)."""
    motion = x[:, :-1, 5]
    count = motion.ne(0).sum(1).clamp_min(1)
    return (2 * .32 * motion.sum(1) / (count * .13**2)).sigmoid()


def identify(pair: Replay, null: Replay, gates: dict) -> dict:
    """Empirical ceiling for *any* current-only deterministic classifier."""
    def ceiling(features, labels):
        _, index = torch.unique(features, dim=0, return_inverse=True)
        size = int(index.max()) + 1
        positives = torch.bincount(index[labels], minlength=size)
        negatives = torch.bincount(index[~labels], minlength=size)
        return int(torch.maximum(positives, negatives).sum()) / len(index)

    truth = pair.y[:, 0] > 0
    current = ceiling(pair.x[:, -1], truth)
    unknown = ceiling(null.x.flatten(1), null.y[:, 0] > 0)
    p = posterior(pair.x)
    accuracy = ((p >= .5) == truth).float().mean().item()
    brier = (posterior(null.x) - (null.y[:, 0] > 0).float()).square()
    passed = (current == unknown == .5 and brier.mean() == .25
              and gates["reference_min"] <= accuracy <= gates["reference_max"])
    return dict(current_max=current, history=accuracy,
                brier=(p - truth.float()).square().mean().item(),
                null_max=unknown, null_brier=brier.mean().item(),
                passed=bool(passed))
