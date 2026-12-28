"""Local matched probes in SP-02 coordinates. Time starts after the scan."""

import itertools
import numpy as np

VARIANTS = ("still", "straight", "left_first", "left_last", "right_first", "right_last")


def commands(angle_deg, ticks):
    """100 ms bins of held (m/s, normalised yaw rate), then zero padding."""
    a = np.zeros((6, 18, 2))
    a[1:, : ticks + 5, 0] = 1
    for i, sign in ((2, 1), (4, -1)):
        a[i, :5, 1] = a[i + 1, ticks : ticks + 5, 1] = sign * angle_deg / 45
    return a


def grid(cfg, split):
    return list(
        itertools.product(cfg[split + "_angles_deg"], cfg[split + "_straight_ticks"])
    )


def trace(cmd):
    """Offline export reference, 100 Hz closed-form circular arcs."""
    v, u = np.repeat(cmd, 10, axis=0).T
    w = u * np.pi / 2
    q = np.cumsum(w * 0.01)
    safe = np.where(w == 0, 1, w)
    dx = np.where(w == 0, 0.01 * np.cos(q), (np.sin(q) - np.sin(q - 0.01 * w)) / safe)
    dy = np.where(w == 0, 0.01 * np.sin(q), (np.cos(q - 0.01 * w) - np.cos(q)) / safe)
    return np.stack([np.cumsum(v * dx), np.cumsum(v * dy), q], axis=1)
