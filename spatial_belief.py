"""Shared episode state and odometric prediction, without oracle pose.

Pose is relative to the first observation, not the arbitrary world frame.
The local warm-start is approximate and deliberately loses confidence at
turns. State is reset between replay windows or episodes.
"""
from dataclasses import dataclass

import torch


@dataclass
class Belief:
    ranges: torch.Tensor
    pose: torch.Tensor
    seen: torch.Tensor
    hidden: torch.Tensor | None = None


def initial_belief(rows, device, dtype=torch.float32):
    return Belief(torch.full((rows, 3), .3, device=device, dtype=dtype),
                  torch.zeros((rows, 3), device=device, dtype=dtype),
                  torch.zeros((rows, 1), device=device, dtype=dtype))


def advance_pose(pose, motion):
    """Motion is expressed in the PREVIOUS body frame; heading / pi."""
    forward, left, turn = motion.unbind(-1)
    theta = pose[:, 2] * torch.pi
    dx = forward * theta.cos() - left * theta.sin()
    dy = forward * theta.sin() + left * theta.cos()
    heading = (pose[:, 2] + turn + 1).remainder(2) - 1
    return torch.stack([pose[:, 0] + dx, pose[:, 1] + dy, heading], -1)


def predicted_ranges(belief, x):
    forward, left, turn = x[:, 6:9].unbind(-1)
    delta = torch.stack([-left, -forward, left], -1)
    prior = (belief.ranges + delta).clamp(0, 1)
    reliability = belief.seen * (1 - 2 * turn.abs()[:, None]).clamp(0, 1)
    return reliability * prior + (1 - reliability) * .3, reliability


def context(x, belief):
    prior, reliability = predicted_ranges(belief, x)
    pose = advance_pose(belief.pose, x[:, 6:9])
    return torch.cat([x, prior, pose, reliability], -1), prior, reliability


def update_belief(belief, x, ranges, hidden=None, detach_hidden=True):
    pose = advance_pose(belief.pose, x[:, 6:9])
    return Belief(ranges.detach(), pose.detach(),
                  torch.ones_like(belief.seen),
                  None if hidden is None else
                  (hidden.detach() if detach_hidden else hidden))
