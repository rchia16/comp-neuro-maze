"""Evidence-only observers for the public wall and angular lattice."""

import numpy as np
from observations import MIX
from doorway_trials import SCALE, FAN
from representation_data import rotate


def posterior(log_likelihood: np.ndarray) -> np.ndarray:
    """Normalise log likelihood with a uniform discrete prior."""
    mass = np.exp(log_likelihood - log_likelihood.max(-1, keepdims=True))
    return mass / mass.sum(-1, keepdims=True)


def propagate(v, m, j, sd=0.0):
    """Mean under independent Gaussian increment errors and diffuse priors."""
    for t in range(m.shape[1]):
        updated = rotate(v - m[:, t, :2], -m[:, t, 2]) * np.exp(-(sd**2) / 2)
        v = np.where((t > j)[:, None], updated, v)
    return v


def references(x: np.ndarray, c: dict) -> dict:
    """Decode the gap between wall hits. No simulator metadata is consumed."""
    n, t, _ = x.shape
    mask = x[:, :, 21:42].astype(bool)
    seen = mask.any(-1)
    j = t - 1 - seen[:, ::-1].argmax(1)
    motion = x[:, :, -3:] * SCALE
    log_r = (x[:, :, :21].reshape(n, t, 7, 3) @ MIX).reshape(n, t, 21)
    step = c["step_rad"]
    # The negative half-scan is always one tick counterclockwise.
    shift = (mask[:, :, -1] & ~mask[:, :, 0]).astype(int)
    bins = FAN + shift[:, :, None]
    cos = np.cos(step * bins)
    # Outermost rays always strike the wall. Condition on their depth fit.
    outer = mask & (abs(bins) >= 9)
    wall = np.expm1(log_r * np.log(9)) * cos
    depth = np.sum(wall * outer, (1, 2)) / outer.sum((1, 2)).clip(1)
    blind = ~seen.any(1)
    depth[blind] = np.mean(c["depth_m"])
    expected = np.log1p(depth[:, None, None] / cos) / np.log(9)
    gap = (log_r > (1 + expected) / 2) & mask
    lower = np.where(gap, bins, 99).min((1, 2)) - 0.5
    upper = np.where(gap, bins, -99).max((1, 2)) + 0.5
    partial = (mask.sum(2) == 9).any(1)
    lower[~gap.any((1, 2))] = upper[~gap.any((1, 2))] = 0
    low, high = depth * np.tan(lower * step), depth * np.tan(upper * step)
    prior = [np.tan(np.array(a) * step).mean() for a in c["partial"]]

    def vector(y):
        return np.column_stack((depth, y))

    centre = vector((low + high) / 2)

    def single(index, negative):
        # Refit depth from one sample only, even for repeated full scans.
        rows = np.arange(n)
        side = outer[rows, index]
        distance = (wall[rows, index] * side).sum(1) / side.sum(1).clip(1)
        distance[blind] = np.mean(c["depth_m"])
        rays = bins[rows, index]
        threshold = (
            1 + np.log1p(distance[:, None] / cos[rows, index]) / np.log(9)
        ) / 2
        through = (log_r[rows, index] > threshold) & mask[rows, index]
        lo = np.where(through, rays, 99).min(1) - 0.5
        hi = np.where(through, rays, -99).max(1) + 0.5
        lo[~through.any(1)] = hi[~through.any(1)] = 0
        a, b = np.tan(lo * step), np.tan(hi * step)
        if negative:
            b[partial] = prior[1]
        else:
            a[partial] = prior[0]
        return np.column_stack((distance, distance * (a + b) / 2))

    held = single(j, False)
    first = single(seen.argmax(1), True)
    # Gaussian log odds of a through-ray vs wall in inverse mixed space.
    odds = ((log_r - expected) ** 2 - (log_r - 1) ** 2) / (
        2 * max(c["sd"], 1e-6) ** 2
    )
    mass = np.stack(
        [(odds * mask * (bins == i)).sum((1, 2)) for i in range(-8, 9)], 1
    )
    cum = np.column_stack((np.zeros(n), mass.cumsum(1)))
    left, right = np.triu_indices(17)
    score = cum[:, right + 1] - cum[:, left]
    valid = np.isin(left - 8.5, c["partial"][0]) & np.isin(
        right - 7.5, c["partial"][1]
    )
    score[partial[:, None] & ~valid] = -np.inf
    weights = posterior(score)
    candidates = (
        np.tan((left - 8.5) * step) + np.tan((right - 7.5) * step)
    ) / 2
    bayes = vector(depth * (weights @ candidates))
    return dict(
        held=held,
        first=propagate(first, motion, j),
        last_motion=propagate(held, motion, j),
        geometry=propagate(centre, motion, j),
        bayes=propagate(bayes, motion, j, c["motion_sd"][2]),
        width=high - low,
        confidence=weights.max(1),
        map_ratio=candidates[weights.argmax(1)],
    )
