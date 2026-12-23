"""Shared v1 scoring fixtures and mechanism invariants."""

from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from flex_world import fixture, rays, shortest, scan, move
from flex_episode import play
from flex_policy import Agent, Infeasible
from flex_score import contrasts, shortcut, minimum, loss
from experiment2 import design, restrictions, update


def test_reference():
    r = contrasts([0.8, 0.5, 0.7, 0.25], [0.9, 0.8, 0.85, 0.7])
    assert [
        r["A"],
        r["F"],
        r["early"]["I"],
        r["late"]["I"],
        r["J"],
    ] == pytest.approx([20, 15, 15, 5, -10])
    assert contrasts([0.8, None, 0.7, 0.25], [])["A"] is None
    assert shortcut(["new"] * 8 + ["old"] * 2, ["old"] * 8 + ["new"] * 2)[
        "FS"
    ] == pytest.approx(60)
    for value in ("old", "new"):
        assert shortcut([value], [value])["FS"] == 0
    assert shortcut([None], [None]) == dict(
        seven=dict(assigned=1, committed=0, missed=1, p=None, lo=0, hi=1),
        eight=dict(assigned=1, committed=0, missed=1, p=None, lo=0, hi=1),
        FS=None,
        bounds=[-100, 100],
    )
    assert minimum([(1, None), (2, 0.6)], 0.7) is None
    assert minimum([(1, None), (2, 0.9), (3, 0.7)], 0.7) == 2


def test_geometry_and_manifest():
    for name in ("pilot", "development", "campaign"):
        c = json.loads(Path("config/" + name + ".json").read_text())
        for k, s, v, ctrl, (m, b, a, g, gates) in design(c):
            assert m["probe_id"] == f"FLEX{0 if ctrl else k}"
            assert shortest(a, (-2, 0), g) <= 24
            assert ctrl == (a == b)
            if k == 2 and not ctrl:
                assert not shortest({p for p in a if p[1] == 0}, (0, 0), g)
                assert all(y == s for x, y in a if x == 4 + v % 2)
            if k == 7 and not ctrl:
                false = fixture(8, s, v + c["offset"])[2]
                assert shortest(a, (0, 0), g) < shortest(false, (0, 0), g)
                assert not np.allclose(
                    scan(a, (3 + v % 2, 0)), scan(false, (3 + v % 2, 0))
                )
    assert move((0, 0), 0, {(1, 0)}, "smooth")[2][-1] == [1, 0]
    rows = [
        dict(azimuth_deg=a, range_m=x)
        for a, x in [(-90, 3), (90, 1), (0, None)]
    ]
    assert np.allclose(rays(rows), [0.25, 1, 0.75])


@pytest.mark.parametrize(
    "model",
    list(json.loads(Path("config/development.json").read_text())["native"]),
)
def test_cost_and_replay(model):
    torch.manual_seed(21)
    a = Agent(model, 2)
    u = np.full(22, 0.99999)

    def run(**kw):
        return a.decide(np.full(6, 0.5), None, u, **kw)[3]

    native = run()
    assert native["mac"] == sum(native["parts"].values())
    if model.startswith("C"):
        assert run(bank=0)["route"] == []
        assert run(remove=0)["route"] == [1]
        assert len(run(bank=1)["route"]) == 1
    if a.pc:
        assert run(k=0)["steps"] == 0 and native["steps"] == 16
    with pytest.raises(Infeasible):
        run(cap=1)
    for cap in (334, 669, 1003):
        assert run(cap=cap)["mac"] <= cap
    if model in ("feedforward", "reactive", "recurrent"):
        with pytest.raises(Infeasible):
            run(cap=native["mac"] - 1)
    before = deepcopy(a.state_dict())
    with torch.no_grad():
        r = play(a, fixture(2), 4, 0, 1338, dict(cap=334))
        assert r[2:] == play(a, fixture(2), 4, 0, 1338, dict(cap=334))[2:]
    assert all(torch.equal(v, a.state_dict()[k]) for k, v in before.items())


def test_no_failure_exploit():
    assert loss(0, 12, 24, 24, 24 * 2400, 1, 1338) < loss(
        1, 0, 24, 0, 0, 1, 1338
    )
    assert loss(1, 1, 24, 3, 1, 0, 1) == loss(1, 1, 24, 3, 900, 0, 1)


def test_actual_dense_macs():
    # Linear hooks cover all learned dense operations except the two
    # explicit transpose products per predictive update.
    for name in ("reactive", "feedforward", "recurrent", "A", "B", "C", "C+"):
        a = Agent(name, 2)
        sizes = []
        for layer in a.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.register_forward_hook(
                    lambda mod, x, y: sizes.append(mod.weight.numel())
                )
        for cap in (None, 334, 669):
            sizes.clear()
            w = a.decide([0.1] * 6, None, np.full(22, 0.9999), cap=cap)[3]
            assert sum(sizes) + 36 * w["steps"] == w["mac"]


class Replay:
    """A test-only actor returning a prerecorded movement script."""

    def __init__(self, actions):
        self.actions = iter([0, 0] + actions)

    def decide(self, obs, state, u, **kwargs):
        return next(self.actions, 4), 0, (torch.zeros(2), None), dict(mac=1)


@pytest.mark.parametrize("side", [1, -1])
def test_known_actions(side):
    toward = 1 if side == 1 else 2
    away = 3 - toward
    for k, actions, choice in [
        (1, [0] * 9, None),
        (2, [0] * 3 + [toward] + [0] * 6 + [away], None),
        (6, [0] * 3 + [toward] * 3 + [0] * 6 + [away] * 3, "detour"),
        (7, [0] * 9, "new"),
        (8, [0] * 3 + [away] * 2 + [0] * 6 + [toward] * 2, "old"),
    ]:
        _, _, row, _ = play(Replay(actions), fixture(k, side), 3, 0, 1, {})
        assert row["outcome"] == 1 and row["choice"] == choice
        assert row["efficiency"] == 1
        if k == 1:
            assert (
                row["adaptation_s"] is None and not row["correction_required"]
            )
        else:
            assert row["adaptation_s"] > 0
    _, _, failed, _ = play(Replay([0] * 22), fixture(2, side), 3, 0, 1, {})
    assert failed["outcome"] == 0 and failed["contacts"] == 1
    assert failed["termination"] == "timeout" and failed["censored_s"] > 0


def test_dynamic_and_frozen():
    w = fixture(2)
    _, _, row, _ = play(
        Replay([0] * 3 + [1] + [0] * 6 + [2]), w, 1, 0, 1, {}, dynamic=True
    )
    assert row["efficiency"] == 1 and row["evidence_s"] >= 1
    assert ["layout_change", 1.0] in row["events"]
    _, _, row, _ = play(Replay([]), fixture(2, control=True), 1, 0, 1, {})
    assert row["evidence_s"] is None and row["adaptation_s"] is None
    _, _, row, _ = play(Replay([4] * 24), fixture(0), 1, 0, 1, {})
    # Use a pure pause controller below to exclude the scripted approach.
    actor = Replay([])
    actor.actions = iter([])
    _, _, row, _ = play(actor, fixture(0), 1, 0, 1, {})
    assert row["collision_rate"] is None and row["distance_m"] == 0


def test_frozen_specialist_and_decision_only():
    a = Agent("C")
    before = deepcopy(a.state_dict())
    for name, p in a.named_parameters():
        p.requires_grad_(name.startswith("read."))
    update(
        a,
        torch.optim.Adam(a.read.parameters()),
        fixture(2, control=True),
        551,
        0,
        dict(ref=1338),
        4.0,
    )
    changed = [
        k for k, v in a.state_dict().items() if not torch.equal(v, before[k])
    ]
    assert changed and all(k.startswith("read.") for k in changed)
