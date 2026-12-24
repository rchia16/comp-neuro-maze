"""Deterministic protocol 2 acceptance fixtures."""

import json
from math import pi
from pathlib import Path

import pytest
import numpy as np
import torch

from analyse_steering import difference, matched
from flex_policy import Infeasible
from flex_score import contrasts, shortcut
from flex_world import fixture
from run_steering import SteeringAgent, schedule
from steering import arc, course, objective, replay, sense, times, wrap
from steering_checks import branch_check, validate_course
from steering_transfer import library, navigate, practice, segment


def test_shared_scores():
    f = json.loads(Path("config/replay_v2.json").read_text())
    assert difference(f["continuous"]) == pytest.approx(20)
    assert difference([None, .1, .2, .3]) is None
    for u, *expected in f["arc"]:
        for hz in (25, 50, 100):
            p = (0, 0, 0)
            for _ in range(hz):
                p = arc(p, u, 1, 1 / hz)
            assert p == pytest.approx(expected, abs=1e-6)
    r = times(*f["timing"])
    assert (r["latency_s"], r["lead_s"]) == pytest.approx((.25, .45))
    assert times(.4, None, 1)["latency_s"] is None
    assert times(.4, .1, None)["pre_evidence"]
    assert wrap(3 * pi) == pytest.approx(-pi)
    r = contrasts(*f["maze"])
    assert [r["A"], r["F"], r["early"]["I"], r["late"]["I"],
            r["J"]] == pytest.approx([20, 15, 15, 5, -10])
    arms = [["new"] * n + ["old"] * (10-n) for n in f["shortcut_new"]]
    assert shortcut(*arms)["FS"] == pytest.approx(60)
    for k in f["probes"]:
        assert fixture(k)[0]["probe_id"] == f"FLEX{k}"


@pytest.mark.parametrize("angle", [0, -45, 45, -90, 90, 30, 60, 120])
def test_traversal(angle):
    w = course(18, angle)
    r, trace = replay(w, lambda o, i: (w.commands[i], True, {}))
    assert r["outcome"] and r["clearance_m"] > 0
    if angle:
        assert r["crossing_s"] == pytest.approx(w.meta["approach_m"], abs=.01)
    assert (r["latency_s"] is None) == (angle == 0)
    assert len(trace[0]["obs"]) == 6
    straight, _ = replay(w, lambda o, i: (0, True, {}))
    assert straight["outcome"] == (angle == 0)
    if angle:
        wrong, _ = replay(w, lambda o, i: (-angle, True, {}))
        assert wrong["wrong_way"] and wrong["termination"] == "contact"


def test_pacing_and_cost():
    w = course(18, 0)
    idle, trace = replay(w, lambda o, i: (1, False, {}), True)
    assert idle["termination"] == "timeout"
    assert trace[-1]["end_pose"] == (0, 0, 0)
    assert idle["stopped_s"] == pytest.approx(12)
    for u in (0, 1):
        row, _ = replay(w, lambda o, i: (u, False, {"mac": 500}))
        assert (objective(row, 1, 1000) < 5) == (u == 0)
        assert (row["imputed_mac"] > 0) == (u == 1)
    assert sense(w.area, (1, -.2, 0))[0] > sense(w.area, (1, .2, 0))[0]
    with pytest.raises(ValueError):
        course(12, 60, split="train")


@pytest.mark.parametrize("field", ["task", "family_group", "training_arm",
                                  "speed_m_s", "controller_id"])
def test_strata(field):
    rows = [dict(task="continuous", stage=stage, resource_role=role,
                 probe_id=None, max_mac=400 if role == "R" else 200,
                 model_budget=300, outcome=1)
            for stage in ("early", "late") for role in ("R", "H")]
    assert matched(rows)["available"]
    assert not matched(rows[:-1])["available"]
    rows[0][field] = "other"
    with pytest.raises(ValueError):
        matched(rows)


def test_controls_and_frozen_practice():
    agent = SteeringAgent("reactive")
    obs = [0.] * 6
    u = np.full(22, .5)
    before = {k: v.clone() for k, v in agent.state_dict().items()}
    with torch.no_grad():
        practice(agent)
    for k, v in agent.state_dict().items():
        torch.testing.assert_close(before[k], v)
    work = agent.decide(obs, None, u, cap=139)[3]
    assert sum(work["parts"].values()) == work["mac"] == 139
    with pytest.raises(Infeasible):
        agent.decide(obs, None, u, cap=138)
    a = SteeringAgent("A")
    assert a.decide(obs, None, u, cap=336)[3]["steps"] == 1
    assert a.decide(obs, None, u)[3]["steps"] == 16


def test_curriculum_and_mirrors():
    c = json.loads(Path("config/steering.json").read_text())
    plan = schedule(c, 11)
    assert set(w.meta["level"] for w in plan) == set(range(1, 7))
    assert [w.meta["fingerprint"] for w in plan] == [
        w.meta["fingerprint"] for w in schedule(c, 11)]
    for w in plan:
        row, _ = replay(w, lambda o, i: (w.commands[i], True, {}),
                        assess=False)
        assert row["outcome"]


def test_shift_requires_correction():
    class Script:
        def __init__(self, actions):
            self.actions = iter(actions)

        def decide(self, *args):
            return next(self.actions, 0), 0, (torch.zeros(1),), dict(mac=1)

    maze = library()["L", 11]
    for side in (1, -1):
        original = segment(maze, side, False)
        changed = segment(maze, side, True)
        assert navigate(Script([]), original, 1, {}, side)[0]["outcome"]
        assert not navigate(Script([]), changed, 1, {}, side)[0]["outcome"]
        left, right = (1, 2) if side == 1 else (2, 1)
        actions = ([0]*3 + [left] + [0]*3 + [right] + [0]*5 +
                   [right] + [0]*3 + [left])
        assert navigate(Script(actions), changed, 1, {}, side)[0]["outcome"]


def test_branches_and_key_limits():
    maps = library()
    for side in (-1, 1):
        lengths = branch_check(maps["U", 11], side)
        assert "new" not in lengths["FLEX8"]
        assert "old" not in lengths["FLEX6"]
        for speed in (.8, 1., 1.2):
            check = validate_course(course(32, side*60, speed=speed))
            assert set(check["key_commands"]) == {0, side}
            assert check["straight"] == "contact"


def test_causal_replay_and_hidden_metadata():
    world = course(4, 90)
    def fixed(obs, tick):
        return 0, True, {}
    result = replay(world, fixed)
    world.meta.update(split="unknown", family_group="unknown", course_seed=21)
    assert replay(world, fixed) == result
    assert result[0]["direction_available_s"] < world.meta["approach_m"]
