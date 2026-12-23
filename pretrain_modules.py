"""Independent, synthetic spatial-primitive pretraining for Model C.

The bank learns mathematical operations, not target maze/encoding data.
Each slot has identical architecture and training exposure. Generalists
train on a balanced mixture of all five functions with a task code;
random and unrelated controls use the same architecture. Frozen slots
are a modelling assumption, not evidence of biological populations.
"""
import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn

from resource_cost import ForwardCounter
from spatial_belief import advance_pose

NAMES = ('boundary', 'relationships', 'transform', 'belief', 'integration')
FEATURES = 15
TASKS = len(NAMES)


def primitive_inputs(n, rng):
    """Generate independent examples, never from target maze partitions."""
    clean = torch.rand((n, 3), generator=rng)
    previous = (clean + .12 * torch.randn((n, 3), generator=rng)).clamp(0, 1)
    measured = (clean + .06 * torch.randn((n, 3), generator=rng)).clamp(0, 1)
    movement = torch.randn((n, 3), generator=rng) * .12
    visible = (torch.rand((n, 3), generator=rng) > .2).float()
    pose = 2 * torch.rand((n, 3), generator=rng) - 1
    measured = measured * visible
    x = torch.cat([measured, previous, movement, visible, pose], -1)
    return x, clean


def primitive_targets(x, clean):
    """Five different operations on shared primitive inputs.

    Inputs and outputs are dimensionless. Transform uses a local
    forward/lateral vector, while integration operates on pose and motion.
    These are synthetic supervision targets rather than neural recordings.
    """
    measured, previous, motion, mask, pose = x.split(3, -1)
    left, front, right = clean.unbind(-1)
    relation = torch.stack([(left + right) / 2, (left - right) / 2,
                            front], -1)
    angle = pose[:, 2] * torch.pi
    lateral = (measured[:, 0] - measured[:, 2]) / 2
    forward = measured[:, 1]
    transform = torch.stack([forward * angle.cos() - lateral * angle.sin(),
                             forward * angle.sin() + lateral * angle.cos(),
                             angle.cos()], -1)
    df, dl, turn = motion.unbind(-1)
    predicted = previous + torch.stack([-dl, -df, dl], -1)
    reliability = (1 - 2 * turn.abs()).clamp(0, 1)[:, None]
    predicted = reliability * predicted + (1 - reliability) * .5
    belief = (.8 * mask * measured + (1 - .8 * mask) * predicted).clamp(0, 1)
    integrated = advance_pose(pose, motion)
    return torch.stack([clean, relation, transform, belief, integrated], 1)


class Specialist(nn.Module):
    def __init__(self, hidden=24):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(FEATURES + TASKS, hidden),
                                     nn.Tanh(), nn.Linear(hidden, 3))

    def forward(self, x, task):
        if isinstance(task, int):
            task = torch.full((len(x),), task, device=x.device,
                              dtype=torch.long)
        code = nn.functional.one_hot(task, TASKS).to(x.dtype)
        return self.network(torch.cat([x, code], -1))


def fit_bank(kind, seed, steps=200, batch=128, hidden=24):
    """Same examples, updates and architecture for all trained controls."""
    if kind not in ('specialised', 'generalist', 'unrelated', 'random'):
        raise ValueError(kind)
    torch.manual_seed(seed)
    bank = nn.ModuleList(Specialist(hidden) for _ in NAMES)
    rng = torch.Generator().manual_seed(seed + 101)
    start = time.perf_counter()
    forward_macs, updates, examples = 0, 0, 0
    if kind != 'random':
        counter = ForwardCounter(bank)
        opts = [torch.optim.Adam(module.parameters(), lr=.003)
                for module in bank]
        for step in range(steps):
            x, clean = primitive_inputs(batch, rng)
            targets = primitive_targets(x, clean)
            for i, (module, opt) in enumerate(zip(bank, opts)):
                if kind == 'generalist':
                    task = (torch.arange(batch) + step + i) % TASKS
                    target = targets[torch.arange(batch), task]
                else:
                    task = i
                    target = targets[:, i]
                if kind == 'unrelated':
                    # Match input/output sizes and exposure, not skill.
                    # Fixed nonlinear synthetic nuisance task per slot.
                    target = torch.sin((i + 1) * x[:, :3] + x[:, 9:12])
                opt.zero_grad(set_to_none=True)
                loss = (module(x, task) - target).square().mean()
                loss.backward()
                opt.step()
                updates += 1
                examples += batch
        forward_macs = counter.macs
        counter.close()
    # Independent validation on all five relevant mathematical functions.
    validation_rng = torch.Generator().manual_seed(seed + 202)
    x, clean = primitive_inputs(2048, validation_rng)
    target = primitive_targets(x, clean)
    with torch.no_grad():
        errors = {name: float((module(x, i) - target[:, i]).square().mean())
                  for i, (name, module) in enumerate(zip(NAMES, bank))}
    bank.requires_grad_(False)
    info = {'kind': kind, 'seed': seed, 'steps_per_slot': steps,
            'examples': examples, 'optimizer_updates': updates,
            'forward_macs': forward_macs,
            'backward_macs_approx': 2 * forward_macs,
            'seconds': time.perf_counter() - start,
            'primitive_validation_mse': errors,
            'parameters': sum(p.numel() for p in bank.parameters())}
    return bank, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--kind', choices=['specialised', 'generalist',
                                           'unrelated', 'random'],
                        default='specialised')
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    bank, info = fit_bank(args.kind, args.seed, args.steps)
    torch.save(bank.state_dict(), args.out / 'bank.pt')
    (args.out / 'pretraining.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


def fit_monolithic(seed, steps=200, batch=128, hidden=120):
    """One shared generalist with the bank's total examples and updates."""
    torch.manual_seed(seed)
    net = Specialist(hidden)
    counter = ForwardCounter(net)
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(seed + 101)
    start = time.perf_counter()
    for step in range(steps):
        x, clean = primitive_inputs(batch, rng)
        targets = primitive_targets(x, clean)
        for slot in range(TASKS):
            task = (torch.arange(batch) + step + slot) % TASKS
            y = targets[torch.arange(batch), task]
            opt.zero_grad(set_to_none=True)
            loss = (net(x, task) - y).square().mean()
            loss.backward()
            opt.step()
    counter.close()
    validation_rng = torch.Generator().manual_seed(seed + 202)
    x, clean = primitive_inputs(2048, validation_rng)
    targets = primitive_targets(x, clean)
    with torch.no_grad():
        errors = {name: float((net(x, i) - targets[:, i]).square().mean())
                  for i, name in enumerate(NAMES)}
    info = {'kind': 'monolithic_generalist', 'seed': seed,
            'examples': steps * batch * TASKS,
            'optimizer_updates': steps * TASKS,
            'forward_macs': counter.macs,
            'backward_macs_approx': 2 * counter.macs,
            'seconds': time.perf_counter() - start,
            'primitive_validation_mse': errors,
            'parameters': sum(p.numel() for p in net.parameters())}
    return net.requires_grad_(False), info


if __name__ == '__main__':
    main()
