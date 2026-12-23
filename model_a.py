"""Model A: hierarchical spatial predictive coding.

A shared learned generative hierarchy predicts the observation from a
three-dimensional spatial state via a hidden prediction layer. Inference
updates BOTH levels by local error gradients, not a recognition network.
This is an original spatial adaptation, not a reproduction of Pybrid.
"""
import torch
from torch import nn

from resource_cost import Ledger, Work, linear_work
from spatial_belief import context, update_belief


class GenerativeModel(nn.Module):
    def __init__(self, hidden=12):
        super().__init__()
        self.top = nn.Linear(3, hidden)
        self.bottom = nn.Linear(hidden, 3)
        self.hidden = hidden

    def forward(self, z):
        return self.bottom(self.top(z).tanh())

    def initialise(self, z):
        return z, self.top(z).tanh()

    def errors(self, state, x, prior, reliability):
        z, h = state
        prediction = self.top(z).tanh()
        upper = h - prediction
        lower = (self.bottom(h) - x[:, :3]) * x[:, 3:6]
        temporal = (z - prior) * reliability
        energy = (.5 * upper.square().sum(-1)
                  + .5 * lower.square().sum(-1)
                  + .025 * temporal.square().sum(-1))
        return prediction, upper, lower, temporal, energy

    def refine(self, state, errors, reliability, rate=.35):
        z, h = state
        prediction, upper, lower, temporal, _ = errors
        # dF/dz and dF/dh; explicit matrix products count as executed MACs.
        dz = -(upper * (1 - prediction.square())) @ self.top.weight
        dz = dz + .05 * temporal * reliability
        dh = upper + lower @ self.bottom.weight
        return (z - rate * dz).clamp(0, 1), h - rate * dh

    @property
    def init_work(self):
        return linear_work(3, self.hidden)

    @property
    def error_work(self):
        return (linear_work(3, self.hidden)
                + linear_work(self.hidden, 3))

    @property
    def refine_work(self):
        return (linear_work(self.hidden, 3)
                + linear_work(3, self.hidden) + Work(updates=1))


class ModelA(nn.Module):
    def __init__(self, generator, max_steps=12, tolerance=.001, rate=.35):
        super().__init__()
        self.generator = generator
        self.max_steps = max_steps
        self.tolerance = tolerance
        self.rate = rate

    def infer(self, x, belief, rng=None, ablate=None):
        del rng, ablate
        _, prior, reliability = context(x, belief)
        rows = torch.arange(len(x), device=x.device)
        ledger = Ledger(len(x), x.device)
        z, h = self.generator.initialise(prior)
        ledger.add(rows, self.generator.init_work)
        final = torch.empty_like(z)
        residual = torch.empty(len(x), device=x.device)
        for step in range(self.max_steps + 1):
            errors = self.generator.errors((z, h), x[rows], prior[rows],
                                           reliability[rows])
            ledger.add(rows, self.generator.error_work)
            stop = (errors[-1] <= self.tolerance)
            if step == self.max_steps:
                stop = torch.ones_like(stop)
            final[rows[stop]] = z[stop]
            residual[rows[stop]] = errors[-1][stop]
            keep = ~stop
            if not keep.any():
                break
            rows = rows[keep]
            ledger.add(rows, self.generator.refine_work)
            z, h = self.generator.refine((z[keep], h[keep]),
                                        tuple(e[keep] for e in errors),
                                        reliability[rows], self.rate)
        return {'ranges': final, 'energy': residual,
                'uncertainty': residual.sqrt(), 'cost': ledger.counts,
                'route': torch.zeros(len(x), dtype=torch.long,
                                     device=x.device),
                'belief': update_belief(belief, x, final)}
