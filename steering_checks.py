"""Offline feasibility checks. No policy has access to these scripts."""

from itertools import accumulate
import numpy as np

from steering import DT, YAW, advance
from steering_transfer import navigate, variant


def validate_course(w) -> dict:
    """Round cumulative reference yaw to full key pulses and replay."""
    headings = [round(a) for a in accumulate(w.commands)]
    keys = [a-b for a, b in zip(headings, [0]+headings)]
    speed = w.meta["speed_m_s"]
    for label, commands in [("bounded", keys), ("straight", [0]*600)]:
        pose = tuple(w.meta["start_pose"])
        end = None
        for key in (commands + [0]*8)[:600]:
            pose, _, _, end = advance(w, pose, key, speed)
            if end:
                break
        required = w.meta["turn_angle_rad"] != 0
        if (end == "exit") != (label == "bounded" or not required):
            raise ValueError(f"Failed {label} validation: {w.meta['course_seed']}")
    return dict(key_commands=keys, straight=end, yaw_step_rad=DT*YAW)


class Script:
    """Feed an offline control sequence through the actual movement rules."""

    def __init__(self, actions):
        self.actions = iter(actions)

    def decide(self, *args, **kwargs):
        return next(self.actions, 4), None, (np.zeros(1),), dict(mac=0)


def branch_check(maze, side: int) -> dict:
    """Check the three predefined route alternatives under native movement."""
    left, right = (1, 2) if side == 1 else (2, 1)
    actions = dict(
        old=[0]*3 + [right]*2 + [0]*3 + [left]*2 + [0]*4
        + [left]*2 + [0]*3,
        detour=[0]*3 + [left]*2 + [0]*4 + [right]*2 + [0]*3
        + [right]*2 + [0]*4,
        new=[0]*10,
    )
    costs = {}
    for k in (6, 7, 8):
        world = variant(maze, side, k, True)
        lengths = {}
        for name, commands in actions.items():
            r, _, _ = navigate(Script(commands), world, 0, {}, side, probe=k)
            if r["outcome"] and r["choice"] == name and not r["contacts"]:
                lengths[name] = r["distance_m"]
        costs[f"FLEX{k}"] = lengths
    if (set(costs["FLEX6"]) != {"detour"} or
            set(costs["FLEX8"]) != {"old", "detour"} or
            set(costs["FLEX7"]) != set(actions) or
            costs["FLEX7"]["new"] + .5 > costs["FLEX7"]["old"]):
        raise ValueError(f"Invalid branch opportunities {costs}")
    return costs
