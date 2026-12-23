"""Frozen diagnostic readouts. No decoder gradient reaches a policy."""

import numpy as np
import torch
from flex_world import fixture, scan


def diagnostics(agent):
    # Independent mirrored routes for fit and validation. Hold the action
    # script fixed so movement preferences cannot select easier test states.
    data = []
    with torch.no_grad():
        for side in (1, -1):
            for v in range(4):
                for changed in (False, True):
                    world = fixture(2, side, v, not changed)
                    cells = world[2]
                    state = None
                    prev = (0, 0)
                    positions = [(0, 0), (1, 0), (2, 0), (2, side)] + [
                        (i, side) for i in range(3, 9)
                    ]
                    for i, p in enumerate(positions):
                        r = scan(cells, p)
                        dx, dy = p[0] - prev[0], p[1] - prev[1]
                        obs = [*r, dx, dy, 0]
                        _, _, state, _ = agent.decide(
                            obs, state, np.random.default_rng(i).random(22)
                        )
                        data.append(
                            (
                                side,
                                v,
                                changed,
                                i,
                                state[0].numpy(),
                                [
                                    r[0] * 4,
                                    r[2] * 4,
                                    (r[0] + r[2]) * 4,
                                    (r[2] - r[0]) * 2,
                                    dx,
                                    dy,
                                    p[0] * 0.5,
                                    p[1] * 0.5,
                                    float(changed),
                                ],
                            )
                        )
                        prev = p
        # Identical final sensory input after different landmark cues.
        # Cue side determines which return action would be appropriate.
        choices = []
        hidden = []
        for cue in (1, -1):
            state = None
            for i, obs in enumerate(
                [
                    [0.5 + 0.3 * cue, 0.5, 0.5 - 0.3 * cue, 0, 0, 0],
                    [0.5, 0.5, 0.5, 1, 0, 0],
                ]
            ):
                a, _, state, _ = agent.decide(
                    obs, state, np.random.default_rng(9 + i).random(22)
                )
            choices.append(a)
            hidden.append(state[0].numpy())
    x = np.stack([r[4] for r in data])
    y = np.stack([r[5] for r in data])
    train = np.array([r[1] < 2 for r in data])
    X = np.column_stack((x, np.ones(len(x))))
    coef = np.linalg.solve(
        X[train].T @ X[train] + 0.01 * np.eye(X.shape[1]),
        X[train].T @ y[train],
    )
    err = abs(X[~train] @ coef - y[~train]).mean(0)
    null = abs(y[train].mean(0) - y[~train]).mean(0)
    keys = [
        "left_m",
        "right_m",
        "span_m",
        "offset_m",
        "move_x",
        "move_y",
        "x_m",
        "y_m",
        "changed",
    ]
    pairs = x.reshape(2, 4, 2, -1, x.shape[-1])
    return dict(
        mae=dict(zip(keys, err)),
        mean_baseline=dict(zip(keys, null)),
        paired_shift=float(
            np.linalg.norm(pairs[:, :, 0] - pairs[:, :, 1], axis=-1).mean()
        ),
        identical_obs_actions=choices,
        correct_actions=[1, 2],
        history_separation=float(np.linalg.norm(hidden[0] - hidden[1])),
    )
