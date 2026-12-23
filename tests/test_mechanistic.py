"""Regression fixtures for the isolated targeted validation."""

import json
from pathlib import Path

import pytest
import torch

from diagnostic_correction import (
    CONDITIONS, TIMES, blackout, calibrate, couple, innovation,
)
from diagnostic_models import (
    ROTATION_MACS, VARIANCE_MACS, InterfaceControl, MotionControl,
    motion_summary,
)
from diagnostic_probes import analytical_gate, interfaces
from pretrain_spatial import Prior, odometry
from representation_data import replay
from resource_cost import ForwardCounter
from train_representation import Estimator


@pytest.fixture
def setup():
    config = json.loads(Path("config/mechanistic.json").read_text())
    base = json.loads(Path(config["base_config"]).read_text())
    torch.manual_seed(41)
    banks = {k: Prior(k == "general").requires_grad_(False)
             for k in ("spatial", "general", "unrelated", "random")}
    return base, config, banks


def test_equal_information_and_coordinate_frame(setup, monkeypatch):
    base, _, banks = setup
    x = replay(base, 41, 3, 8, "B").x
    summary = motion_summary(x)
    torch.testing.assert_close(summary[:, :3], odometry(x))
    assert (summary[:, 3:] > 0).all()
    altered = x.clone()
    altered[:, :, :5] = 0
    assert torch.equal(summary, motion_summary(altered))
    turn = torch.zeros(1, 9, 8)
    turn[0, 1, 7] = torch.pi / 2
    turn[0, 2, 5] = 1
    torch.testing.assert_close(motion_summary(turn)[0, :2],
                               torch.tensor([0., 1.]), atol=1e-6, rtol=0)
    families = ("current", "recurrent", "A", "B", "C", "C_general")
    for family in families:
        model = MotionControl(family, banks, "shared")
        seen = []
        model.adjust.register_forward_pre_hook(
            lambda layer, args: seen.append(args[0]))
        model.infer(x)
        assert len(seen) == 1 and torch.equal(seen[0], summary)

    def forbidden(*args):
        raise AssertionError("Raw model used analytical motion")

    monkeypatch.setattr("diagnostic_models.odometry", forbidden)
    monkeypatch.setattr("train_representation.odometry", forbidden)
    for family in families:
        MotionControl(family, banks, "raw").infer(x)


@pytest.mark.parametrize("family", ["current", "recurrent", "A", "B", "C"])
@pytest.mark.parametrize("mode", ["raw", "shared"])
def test_motion_ledger_and_replay(setup, family, mode, tmp_path):
    base, _, banks = setup
    panel = replay(base, 41, 3, 12, "B")
    model = MotionControl(family, banks, mode)
    loss, _ = model.objective(panel.x, panel.y, .01, 10000)
    loss.backward()
    torch.optim.Adam(model.parameters()).step()
    path = tmp_path / "weights.pt"
    torch.save(model.state_dict(), path)
    clone = MotionControl(family, banks, mode)
    clone.load_state_dict(torch.load(path, weights_only=True))
    counter = ForwardCounter(model)
    result = model.infer(panel.x)
    counter.close()
    extra = 0
    if family == "recurrent":
        extra += 9 * 3 * 32 * 40
    elif not model.direct:
        extra += 16
    if mode == "shared":
        extra += ROTATION_MACS + 3 * VARIANCE_MACS
    expected = counter.macs + len(panel.x) * extra
    expected += 16 * result["iterations"].sum()
    assert result["macs"].sum() == expected
    second = clone.infer(panel.x)
    for key in result:
        assert torch.equal(result[key], second[key])


def test_matched_prefixes_and_gate(setup):
    base, config, _ = setup
    panels = blackout(base, config, 11)
    j = calibrate(replay(base, 11, 3, 128, "B", "train"))
    result, _ = analytical_gate(panels, j, config)
    assert result["passed"]
    failed, _ = analytical_gate(panels, torch.zeros_like(j), config)
    assert not failed["passed"]
    for t in TIMES:
        control = panels["missing", t]
        for mode in CONDITIONS:
            sample = panels[mode, t]
            assert torch.equal(sample.y, control.y)
            assert torch.equal(sample.x[:, :, 5:], control.x[:, :, 5:])
            if mode != "continuous":
                assert torch.equal(sample.x[:, :14-t], control.x[:, :14-t])
            if t > 5:
                assert torch.equal(sample.x[:, :-1],
                                   panels[mode, t-1].x[:, 1:])


def test_pose_innovation_gradient_no_labels_or_map(setup):
    base, config, banks = setup
    panels = blackout(base, config, 12)
    j = calibrate(replay(base, 12, 3, 128, "B", "train"))
    model = Estimator("A", banks)
    x = panels["restored", 6].x
    state = model.infer(x, 2)
    xy = state["output"][:, :2].clone().requires_grad_()
    energy = .5 * innovation(x, xy, j).square().sum()
    grad, = torch.autograd.grad(energy, xy)
    state["iterations"].fill_(1)
    changed = couple(state, x, j, .35)
    expected = xy - .35 * grad / (j.square().sum() / 2)
    torch.testing.assert_close(changed["output"][:, :2], expected)
    assert not torch.equal(changed["output"], state["output"])
    assert (changed["macs"] == state["macs"] + 16).all()
    for mode, cap in (("missing", 16), ("restored", 0)):
        obs = panels[mode, 6].x
        before = model.infer(obs, cap)
        after = couple(before, obs, j, .35)
        for key in ("macs", "output"):
            assert torch.equal(before[key], after[key])


def test_ideal_interface_preserves_motion_and_uses_only_inputs(setup):
    base, _, banks = setup
    a = replay(base, 1, 4, 16, "A")
    b = replay(base, 1, 4, 16, "B")
    for family in ("C", "C_general", "C_random"):
        model = InterfaceControl(family, banks)
        original = model.infer(b.x)
        rows, raw = interfaces(model, a, b, base)
        assert rows[0]["selected"] == rows[1]["selected"] == 16
        assert rows[0]["feature_rms"] == 0
        assert rows[1]["feature_rms"] < .08
        assert rows[4]["selected"] == 0
        assert torch.equal(original["output"], model.infer(b.x)["output"])
        a.y.add_(1)
        b.y.add_(1)
        _, changed = interfaces(model, a, b, base)
        for stage in ("native", "ideal", "learned", "adaptive"):
            key = stage + "__output"
            assert (raw[key] == changed[key]).all()


def test_original_and_correction_costs(setup):
    from diagnostic_models import OriginalControl

    base, config, banks = setup
    panel = blackout(base, config, 11)["restored", 6]
    j = calibrate(replay(base, 11, 3, 128, "B", "train"))
    model = OriginalControl("A", banks)
    original = Estimator("A", banks)
    original.load_state_dict(model.state_dict())
    uncharged = original.infer(panel.x, 2)
    record = model.infer(panel.x, 2)
    assert torch.equal(uncharged["output"], record["output"])
    after = couple(record, panel.x, j, .35)
    assert (after["macs"] == uncharged["macs"] + ROTATION_MACS + 32).all()
