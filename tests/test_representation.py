"""Small deterministic development fixtures for the independent replay."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pretrain_spatial import Prior, fit, odometry
from representation_data import (
    ambiguity, identify, layouts, mapping, posterior, rays, replay,
)
from resource_cost import ForwardCounter
from train_representation import CAPS, FAMILIES, Estimator, spatial_loss


@pytest.fixture
def config():
    return json.loads(Path("config/representation.json").read_text())


@pytest.fixture
def banks():
    torch.manual_seed(13)
    return {key: Prior(key == "general").requires_grad_(False)
            for key in ("spatial", "general", "random", "unrelated")}


def test_identifiability_and_leak_detection(config):
    data, null = ambiguity(config, 41), ambiguity(config, 41, True)
    result = identify(data, null, config["gates"])
    assert result["passed"]
    assert result["current_max"] == .5
    assert result["null_brier"] == .25
    assert torch.all(posterior(null.x) == .5)
    _, ids = data.x[:, -1].unique(dim=0, return_inverse=True)
    for i in ids.unique():
        y = data.y[ids == i]
        assert len(y) == 2 and y[:, 0].sum() == 0
        assert torch.equal(y[0, 1:8], y[1, 1:8])
    data.x[0, -1, 0] += .01
    assert not identify(data, null, config["gates"])["passed"]


def test_geometry_mapping_motion_and_splits(config):
    ray = rays(np.array([[1., 0.]]), np.array([0.]), np.array([6.]))
    np.testing.assert_allclose(ray, [[2, 3, 4, 3, np.sqrt(8)]])
    motion = torch.zeros(1, 9, 8)
    motion[0, 1, 7] = torch.pi / 2
    motion[0, 2, 5] = 1
    torch.testing.assert_close(odometry(motion),
                               torch.tensor([[0., 1., torch.pi / 2]]))
    sizes = np.concatenate([layouts(4, i, 5) for i in range(1, 5)])
    assert len(np.unique(sizes)) == 20
    for name in config["mapping_seeds"]:
        m = mapping(config, name)
        np.testing.assert_allclose(m.T @ m, np.eye(4), atol=1e-12)
    a = replay(config, 4, 3, 16, "A")
    b = replay(config, 4, 3, 16, "B")
    shift = replay(config, 4, 3, 16, "B", "shift")
    assert torch.equal(a.y, b.y)
    assert torch.equal(a.x[:, :, 4:], b.x[:, :, 4:])
    assert torch.equal(b.x[:, :-1], shift.x[:, :-1])
    assert (shift.y[:, 3:8] < b.y[:, 3:8]).all()
    assert not b.censored.any()


def test_equal_exposure_and_motion_isolation(config):
    data = replay(config, 8, 1, config["batch"], "A")
    banks, costs = fit(config, 8, data)
    assert len({v["parameters"] for v in costs.values()}) == 1
    assert costs["random"]["updates"] == 0
    for name in ("general", "spatial", "unrelated"):
        assert costs[name]["updates"] == 1
        assert costs[name]["windows"] == config["batch"]
    changed = data.x.clone()
    changed[:, :, :5] = 0
    prior = banks["spatial"]
    assert torch.equal(prior(changed)[:, :3], prior(data.x)[:, :3])


@pytest.mark.parametrize("family", FAMILIES)
def test_execution_and_replay(config, banks, family, tmp_path):
    model = Estimator(family, banks)
    data = replay(config, 9, 3, 10, "B")
    initial = deepcopy(model.bank.state_dict())
    loss, _ = model.objective(data.x, data.y, .01, 10000)
    loss.backward()
    torch.optim.Adam(model.parameters()).step()
    assert torch.isfinite(loss)
    for key, value in model.bank.state_dict().items():
        assert torch.equal(initial[key], value)
    target = tmp_path / "state.pt"
    torch.save(model.state_dict(), target)
    copy = Estimator(family, banks)
    copy.load_state_dict(torch.load(target, weights_only=True))
    for cap in ((16,) if model.direct else CAPS):
        counter = ForwardCounter(model)
        result = model.infer(data.x, cap)
        counter.close()
        steps = result["iterations"]
        assert steps.max() <= cap
        extra = 0
        if family.startswith("recurrent"):
            extra = len(data.x) * 9 * 3 * 32 * 40
        elif not model.direct:
            extra = (len(data.x) + steps.sum()) * 16
        assert result["macs"].sum() == counter.macs + extra
        assert torch.equal(result["output"], copy.infer(data.x, cap)["output"])
    if model.direct:
        with pytest.raises(ValueError):
            model.infer(data.x, 0)


def test_acute_removal_and_cost_gradient(config, banks):
    model = Estimator("C", banks)
    data = replay(config, 48, 3, 12, "B")
    control = deepcopy(model)
    for agent, penalty in ((model, .01), (control, 0)):
        loss, _ = agent.objective(data.x, data.y, penalty, 10000)
        loss.backward()
    for key in ("router", "budget"):
        assert not torch.allclose(getattr(model, key)[-1].bias.grad,
                                  getattr(control, key)[-1].bias.grad)
    with torch.no_grad():
        model.router[-1].bias[:] = torch.tensor([0., 20., -20.])
    assert (model.infer(data.x)["route"] == 1).all()
    for mode in ("bypass", "remove_prior"):
        out = model.infer(data.x, intervention=mode)
        assert (out["route"] == 0).all()
        assert not out["module"].any()


def test_bearing_mask_and_circular_score():
    y = torch.zeros(2, 9)
    out = torch.zeros(2, 18)
    expected = spatial_loss(out, y)
    out[:, 8] = 2.1
    out[:, 2] = 2 * torch.pi
    torch.testing.assert_close(expected, spatial_loss(out, y))
    y[:, 0] = 1
    assert torch.all(spatial_loss(out, y) > expected)


def test_pilot_stops_before_training(config, tmp_path):
    from run_representation import pilot

    config.update(seeds=[401], batch=4, pretrain_updates=1, updates=20,
                  validation_windows=8)
    config["gates"]["reference_min"] = .99
    assert pilot(tmp_path, config) == "blocked_identifiability"
    assert not (tmp_path / "401" / "priors.pt").exists()
    config["gates"]["reference_min"] = .70
    config["gates"]["error_fraction_of_null"] = .01
    assert pilot(tmp_path, config) == "blocked_competence"
    assert not list(tmp_path.rglob("checkpoint_*.pt"))


def test_checkpoint_audit_and_tamper_detection(config, tmp_path):
    from audit_transfer import audit
    from evaluate_representation import panels
    from run_representation import manifest, run_fit, save

    config.update(batch=4, updates=20, validation_windows=8)
    seed = 401
    root = tmp_path / "pilot"
    folder = root / str(seed)
    folder.mkdir(parents=True)
    save(root / "manifest.json", manifest(config))
    data = panels(config, seed)
    data = {"new_B": data["new_B"], "paired": data["paired"],
            "shift": data["shift"], "new_unseen": data["new_unseen"]}
    data["target"] = replay(config, seed, 3, 80, "B", "train")
    data["adapt"] = replay(config, seed, 3, 8, "unseen", "train", 3)
    from dataclasses import asdict
    np.savez(folder / "new_B.npz", **asdict(data["new_B"]))
    run_fit(folder, config, seed, "current", 0, {}, {}, data)
    audit(root, tmp_path / "audit")
    check = json.loads((tmp_path / "audit" / "audit.json").read_text())
    assert check["checkpoints"] == 8
    (folder / "current_0" / "checkpoint_0.pt").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="hash"):
        audit(root, tmp_path / "tampered")
