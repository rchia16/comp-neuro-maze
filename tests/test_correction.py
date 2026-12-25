"""Causal aligned-square controls, execution and seed-level reporting."""

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from correction_models import CorrectionModel, calibration
from correction_report import contrasts, matches
from diagnostic_correction import blackout, reference
from diagnostic_models import ROTATION_MACS
from representation_data import layouts
from resource_cost import ForwardCounter
from run_correction import (
    CONDITIONS, cache_features, lookup, score, training_data, validate,
)


@pytest.fixture
def setup():
    config = json.loads(Path("config/correction_v01.json").read_text())
    validate(config)
    base = json.loads(Path(config["base_config"]).read_text())
    config.update(windows=8, batch=12, updates=2)
    seed, dev = config["seed_pairs"][0]
    training = training_data(base, config, seed)
    panels = blackout(base, config, dev)
    torch.manual_seed(123)
    return base, config, training, panels


def test_replay_and_splits(setup):
    base, config, train, panels = setup
    old = json.loads(Path("config/mechanistic.json").read_text())
    assert old["pilot"] == [401, 402] and old["caps"] == [0, 2, 16]
    assert old["windows"] == 64 and base["updates"] == 80
    seed, dev = config["seed_pairs"][0]
    with pytest.raises(ValueError):
        validate(dict(config, seed_pairs=[[seed, dev], [dev, 99]]))
    assert layouts(seed, 3, 4)[0] != layouts(dev, 3, 4)[0]
    other = training_data(base, config, seed)
    assert torch.equal(other.x, train.x) and torch.equal(other.y, train.y)
    j, _ = calibration(train, config)
    first = panels["restored", 6]
    assert first.x.shape == (8, 9, 8)
    assert torch.equal(first.x, blackout(base, config, dev)["restored", 6].x)
    for condition in CONDITIONS.values():
        panel = panels[condition, 6]
        assert torch.equal(panel.y, first.y)
        assert torch.equal(panel.x[:, :, 5:], first.x[:, :, 5:])
        if condition != "continuous":
            assert torch.equal(panel.x[:, :-1], first.x[:, :-1])
    # The full history includes two more observations, never returned to
    # the model at the first decision. Neither labels nor IDs supply cues.
    full = panels["restored", 8].x
    full[:, 7:] = 100
    assert torch.equal(first.x[:, 2:], full[:, :7])
    first.y.fill_(100)
    first.parent.fill(100)
    assert torch.equal(calibration(train, config)[0], j)


@pytest.mark.parametrize("family", ["A", "B", "recurrent"])
def test_shared_inputs_and_execution(setup, family):
    _, config, train, panels = setup
    j, gain = calibration(train, config)
    model = CorrectionModel(family, 9, config, j, gain)
    x = panels["restored", 6].x
    seen = []
    model.adjust.register_forward_pre_hook(
        lambda layer, inputs: seen.append(inputs[0]))
    if family == "B":
        # Demand 16 steps even under the smaller cap.
        with torch.no_grad():
            model.budget[-1].weight.zero_()
            model.budget[-1].bias[-1] = 100
    counter = ForwardCounter(model)
    if model.direct:
        result = model.infer(x, 16, "fixed")
        extra = 9 * 3 * 9 * 17
    else:
        result = model.infer(x, 2, "loop")
        extra = 16 + 2 * 16
        assert (result["iterations"] == 2).all()
        assert (result["stopping"] > 0) == (family == "B")
    counter.close()
    expected = counter.macs + len(x) * (ROTATION_MACS + extra)
    expected += result["correction"].sum()
    assert result["macs"].sum() == expected
    assert (result["corrections"] == (1 if model.direct else 2)).all()
    torch.testing.assert_close(seen[0][:, :3], x[:, :, 5:].sum(1))
    torch.testing.assert_close(seen[0][:, 3:], model.sigma.expand(len(x), 3))
    for cap in ([16] if model.direct else config["caps"]):
        original = model.infer(x, cap)
        fixed = model.infer(x, cap, "fixed")
        assert torch.equal(original["iterations"], fixed["iterations"])
        assert (fixed["macs"] - original["macs"] == 16).all()
        assert torch.equal(original["output"][:, 2:], fixed["output"][:, 2:])
        if not model.direct:
            loop = model.infer(x, cap, "loop")
            assert (loop["iterations"] == cap).all()
            if cap == 0:
                assert torch.equal(original["output"], loop["output"])
            else:
                assert not torch.equal(original["output"][:, :2],
                                       loop["output"][:, :2])
    missing = panels["missing", 6].x
    assert not model.infer(missing, 16, "fixed")["corrections"].any()
    with pytest.raises(ValueError):
        model.infer(x, 3)
    if model.direct:
        with pytest.raises(ValueError):
            model.infer(x, 16, "loop")
    else:
        assert not model.infer(missing, 16, "loop")["corrections"].any()
    loss, extra = model.objective(train.x, train.y, 0, 10000)
    assert extra > 0 and torch.isfinite(loss)
    loss.backward()


def test_reference_and_cache(setup):
    _, config, train, panels = setup
    j, gain = calibration(train, config)
    model = CorrectionModel("A", 0, config, j, gain)
    x = panels["restored", 6].x
    fixed = model.infer(x, 0, "fixed")
    torch.testing.assert_close(fixed["output"][:, :2],
                               reference(x, j, config)["xy"])
    keys = cache_features(train.x)
    cached = lookup(keys, train.y, train.x)
    assert torch.equal(cached["output"], train.y)
    assert cached["macs"] == ROTATION_MACS + keys.numel()


@pytest.mark.filterwarnings("error::FutureWarning")
def test_undefined_boundary_and_failed_window(setup):
    _, _, _, panels = setup
    data = panels["missing", 6]
    pose = data.y[:, :2].clone()
    pose[0, 1] = torch.nan
    rows = pd.concat([
        score(data, dict(output=pose, macs=52), parameters=float("nan")),
        score(data, dict(output=data.y, macs=100), parameters=10),
    ], ignore_index=True)
    assert not rows.success[0] and rows.macs[0] == 52
    assert rows.boundary_m.isna().sum() == len(pose)
    assert rows.boundary_m.dropna().eq(0).all()


def test_contrasts_and_unavailable_comparisons(setup):
    _, config, _, _ = setup
    rows = [dict(seed=5, model="A", mode="loop", condition=condition,
                 cap=cap, window=i, pose_m=error + i, success=True)
            for i in range(3)
            for condition, cap, error in [
                ("restored", 0, 5), ("restored", 16, 2),
                ("missing", 0, 4), ("missing", 16, 3)]]
    frame = pd.DataFrame(rows)
    result = contrasts(frame, 3).iloc[0]
    assert result.selective_m == 2 and result.pairs == 3
    frame.loc[0, "success"] = False
    assert contrasts(frame, 3).selective_m.isna().all()
    assert contrasts(frame.iloc[1:], 3).selective_m.isna().all()
    cells = frame.iloc[:2].copy()
    cells["successes"] = config["windows"]
    cells["model"] = ["GRU9", "A"]
    cells["macs"] = [100, 103]
    cells["parameters"] = [20, 100]
    result = matches(cells, config).iloc[0]
    assert result.compute_match and not result.capacity_match
    assert not result.accuracy_match
    cells.loc[0, "successes"] = 0
    assert not matches(cells, config).compute_match.any()
