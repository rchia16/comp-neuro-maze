"""Regression and independence checks for the diagnostic runner."""

import numpy as np
import pytest
import torch

from audit_recovery import legacy_streams
from analyse_recovery import classify
from flex_episode import play
from flex_policy import Agent
from recovery_batch import (
    NAMES,
    layout,
    policy,
    rollout,
    training_panel,
    paired_panel,
    diversion,
)
from flex_world import scan


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("cap", [334, None])
def test_original_actions_costs_and_contacts(name, cap):
    torch.manual_seed(113)
    agent = Agent(name, 5)
    keys = [
        (k, side, 0, False, "legacy") for k in [2, 7, 8] for side in [-1, 1]
    ]
    streams = np.stack([legacy_streams(key, 14) for key in keys])
    with torch.no_grad():
        done, t, actions, _ = rollout(agent, keys, streams, cap)
        for i, key in enumerate(keys):
            seed = 1407000 + 10 * (key[1] + 1) + min(key[0], 7)
            _, _, row, trace = play(
                agent, layout(*key), seed, 0, 1338, dict(cap=cap)
            )
            assert done[i] == row["outcome"]
            assert t[i, 2] == row["contacts"]
            assert t[i, 3] == row["mac"]
            assert t[i, 10] == row["max_mac"]
            assert list(actions[i, : len(trace)]) == [
                v["action"] for v in trace
            ]
            assert (
                t[i, 11]
                == {None: 0, "old": 1, "new": 2, "detour": 3}[row["choice"]]
            )


@pytest.mark.parametrize("name", NAMES)
def test_active_row_accounting(name):
    torch.manual_seed(288)
    a = Agent(name, 4)
    calls = []
    for layer in a.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.register_forward_hook(
                lambda m, x, y: calls.append(x[0].shape[0] * m.weight.numel())
            )
    for cap in (None, 334):
        calls.clear()
        _, _, _, _, _, cost, steps, _ = policy(
            a,
            torch.rand(37, 6),
            torch.rand(37, 12),
            torch.rand(37, 3),
            torch.rand(37, 22),
            cap,
        )
        assert cost.sum().item() == sum(calls) + 36 * steps.sum().item()
        if cap:
            assert cost.max().item() <= cap


def test_acquisition_and_pairs():
    for i in range(24):
        for key in training_panel(i):
            _, before, after, _, _ = layout(*key)
            assert before == after
    keys, u = paired_panel()
    assert len(keys) == 384
    assert np.array_equal(u[:64], u[64:128])
    assert np.array_equal(u[128:256], u[256:])
    assert not np.array_equal(u[0], u[1])
    for side in (-1, 1):
        for v in range(4):
            m, _, longer, _, gates = diversion(side, v, False)
            false = layout(8, side, v, False, "mixed")[2]
            true = layout(7, side, v, False, "mixed")[2]
            p = (gates["old"][0], 0)
            assert np.allclose(scan(longer, p), scan(false, p))
            assert not np.allclose(scan(longer, p), scan(true, p))
            lengths = m["scoring"]["branch_steps"]
            assert lengths["new"] > lengths["old"]


def test_fold_recovery_and_ties():
    positive = np.tile(np.eye(6)[None, :, :], (8, 1, 1))
    assert classify(positive)[1] == 48
    identical = np.ones_like(positive)
    pred, n = classify(identical)
    assert n == 0 and np.all(pred == -1)
    # If a seed leaked into its own centroid these would be recoverable.
    disjoint = np.eye(48).reshape(8, 6, 48)
    assert classify(disjoint)[1] == 0
