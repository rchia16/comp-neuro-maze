"""Local scientific invariants; no downloads or long training required."""
from copy import deepcopy

import numpy as np
import torch

from model_a import GenerativeModel, ModelA
from model_b import ModelB
from model_c import ModelC, ROUTES
from model_direct import DirectSpatial, RecurrentSpatial
from pretrain_modules import fit_bank, primitive_inputs, primitive_targets
from resource_cost import ForwardCounter, FIELDS
from spatial_belief import initial_belief, advance_pose
from spatial_data import load_replays


def fixture():
    torch.manual_seed(1)
    x = torch.rand(8, 9)
    x[:, 3:6] = 1
    x[:, 6:] = 0
    return x, torch.rand(8, 3), initial_belief(8, 'cpu')


def test_explicit_pc_gradient():
    x, y, _ = fixture()
    gen = GenerativeModel(5)
    z = y.clone().requires_grad_()
    h = torch.randn(8, 5, requires_grad=True)
    prior = torch.rand_like(z)
    rel = torch.rand(8, 1)
    errors = gen.errors((z, h), x, prior, rel)
    dz, dh = torch.autograd.grad(errors[-1].sum(), (z, h))
    a, b = gen.refine((z, h), errors, rel, rate=.01)
    assert torch.allclose(a, (z - .01 * dz).clamp(0, 1), atol=1e-6)
    assert torch.allclose(b, h - .01 * dh, atol=1e-6)


def test_cost_exact_dense_paths_and_ablation():
    x, _, belief = fixture()
    bank, _ = fit_bank('random', 0, 1, 8)
    for model in (ModelA(GenerativeModel(), 3),
                  ModelB(GenerativeModel(), 3),
                  ModelC(GenerativeModel(), bank, 3)):
        counter = ForwardCounter(model)
        with torch.no_grad():
            result = model.infer(x, belief, torch.Generator().manual_seed(4))
        count = result['cost']
        steps = count[:, FIELDS.index('iterations')].sum().item()
        manual = steps * model.generator.refine_work.macs
        assert count[:, 0].sum().item() == counter.macs + manual
        assert count[:, FIELDS.index('iterations')].max() <= 3
        counter.close()
    model = ModelC(GenerativeModel(), bank, 2)
    with torch.no_grad():
        out = model.infer(x, belief, torch.Generator().manual_seed(2),
                          ablate=0)
    assert all(0 not in ROUTES[i] for i in out['route'].tolist())
    assert all(not p.requires_grad for p in model.bank.parameters())


def test_resource_penalty_changes_stopper_gradient():
    x, y, belief = fixture()
    model = ModelB(GenerativeModel(), 3)
    control = deepcopy(model)
    loss, _, _ = model.objective(x, y, belief, 0.)
    loss.backward()
    loss, _, _ = control.objective(x, y, belief, .1)
    loss.backward()
    # The differentiable expected-cost objective affects the learned
    # halting mechanism; no manually imposed training-time schedule.
    assert not torch.allclose(model.stopper[-1].bias.grad,
                              control.stopper[-1].bias.grad)


def test_paired_noise_and_parent_split(tmp_path):
    import json
    from make_benchmark import ROOT, generate
    from spatial_data import DEFAULT_DATA

    source = DEFAULT_DATA
    if not (source / "observations.csv").exists():
        source = tmp_path / "replay"
        generate(json.loads((ROOT / "config/benchmark.json").read_text()),
                 source)
    data = load_replays(source, noise=.1, missing=.2,
                        movement_noise=.02, seed=7)
    assert data.rows.groupby('parent').split.nunique().max() == 1
    g = data.rows
    idx = g[(g.parent == 'L_000') & (g.frame == 0)
            & g.episode_id.str.endswith('_r0')].index
    assert len(idx) == 4
    assert np.all(data.x[idx, 3:] == data.x[idx[0], 3:])
    # Changing observations, not targets or pose.
    altered = load_replays(source, mapping='mixed_linear', seed=7)
    assert np.array_equal(data.y, altered.y)
    assert not np.array_equal(data.x[:, :3], altered.x[:, :3])


def test_pretraining_exposure_and_freeze():
    a, ai = fit_bank('specialised', 8, 2, 16)
    b, bi = fit_bank('generalist', 8, 2, 16)
    c, ci = fit_bank('unrelated', 8, 2, 16)
    for field in ('examples', 'optimizer_updates', 'forward_macs',
                  'parameters'):
        assert ai[field] == bi[field] == ci[field]
    assert all(not p.requires_grad for p in a.parameters())
    assert any(not torch.equal(p, q) for p, q in zip(a.parameters(),
                                                     b.parameters()))
    x, truth = primitive_inputs(16, torch.Generator().manual_seed(1))
    assert primitive_targets(x, truth).shape == (16, 5, 3)


def test_pose_relative_frame():
    pose = torch.tensor([[0., 0., .5]])
    motion = torch.tensor([[.2, 0., 0.]])
    assert torch.allclose(advance_pose(pose, motion),
                          torch.tensor([[0., .2, .5]]), atol=1e-6)


def test_direct_cost_and_recurrent_history():
    x, _, belief = fixture()
    direct = DirectSpatial(8)
    result = direct.infer(x, belief)
    assert torch.all(result['cost'][:, 0] == 9 * 8 + 8 * 3)
    recurrent = RecurrentSpatial(8)
    first = recurrent.infer(x, belief)
    second = recurrent.infer(x, first['belief'])
    assert not torch.allclose(first['ranges'], second['ranges'])
    assert torch.all(first['cost'][:, FIELDS.index('iterations')] == 0)
    assert torch.all(first['cost'][:, FIELDS.index('recurrent_updates')] == 1)
