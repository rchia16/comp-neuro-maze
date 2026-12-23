"""Model B: amortised recognition and learned, resource-aware halting.

Training marginalises a finite distribution over stopping times. The
expected loss and expected executed MACs are differentiable; evaluation
samples the learned hazard and evaluates only surviving observations.
"""
import torch
from torch import nn

from model_a import ModelA
from resource_cost import Ledger, Work, dense_work
from spatial_belief import context, update_belief

COST_UNIT = 1000.0
CONTEXT_DIM = 16


class ModelB(ModelA):
    def __init__(self, generator, max_steps=8, hidden=32, rate=.35):
        super().__init__(generator, max_steps=max_steps, rate=rate)
        self.recognition = nn.Sequential(nn.Linear(CONTEXT_DIM, hidden),
                                         nn.Tanh(), nn.Linear(hidden, 6))
        # Residual energy, estimated uncertainty, visibility and step fraction.
        self.stopper = nn.Sequential(nn.Linear(6, 12), nn.Tanh(),
                                     nn.Linear(12, 1))

    def recognise(self, x, belief):
        ctx, prior, reliability = context(x, belief)
        output = self.recognition(ctx)
        z = output[:, :3].sigmoid()
        logvar = output[:, 3:].clamp(-7, 1)
        return ctx, prior, reliability, z, logvar

    def hazard(self, errors, logvar, x, step):
        energy = errors[-1].clamp_min(1e-10)
        uncertainty = (.5 * logvar).exp()
        features = torch.cat([energy.log()[:, None], uncertainty,
                              x[:, 3:6].mean(-1, keepdim=True),
                              torch.full_like(energy[:, None],
                                              step / max(1, self.max_steps))],
                             -1)
        return self.stopper(features).sigmoid().squeeze(-1)

    @property
    def recognition_work(self):
        return dense_work(self.recognition)

    @property
    def stop_work(self):
        return dense_work(self.stopper)

    def route_train(self, ctx, z, logvar, ablate=None):
        del ctx, logvar, ablate
        return z[:, None, :], z.new_ones((len(z), 1)), [Work()]

    def route_infer(self, ctx, z, logvar, ledger, rng, ablate):
        del ctx, logvar, ledger, rng, ablate
        return z, torch.zeros(len(z), dtype=torch.long, device=z.device)

    def expected_path(self, x, prior, reliability, z, logvar, y,
                      route_macs):
        """Exact expected task loss/MACs for one candidate route."""
        state = self.generator.initialise(z)
        remaining = z.new_ones(len(z))
        mean = torch.zeros_like(z)
        loss = torch.zeros_like(remaining)
        expected_cost = torch.zeros_like(remaining)
        expected_steps = torch.zeros_like(remaining)
        work = route_macs + (self.recognition_work
                             + self.generator.init_work).macs
        for step in range(self.max_steps + 1):
            errors = self.generator.errors(state, x, prior, reliability)
            work = work + self.generator.error_work.macs
            if step < self.max_steps:
                p = self.hazard(errors, logvar, x, step)
                work = work + self.stop_work.macs
            else:
                p = torch.ones_like(remaining)
            weight = remaining * p
            mean = mean + weight[:, None] * state[0]
            loss = loss + weight * (state[0] - y).square().mean(-1)
            expected_cost = expected_cost + weight * work
            expected_steps = expected_steps + weight * step
            remaining = remaining * (1 - p)
            if step < self.max_steps:
                state = self.generator.refine(state, errors, reliability,
                                              self.rate)
                work = work + self.generator.refine_work.macs
        return mean, loss, expected_cost, expected_steps

    def objective(self, x, y, belief, penalty):
        ctx, prior, rel, z, logvar = self.recognise(x, belief)
        candidates, probs, work = self.route_train(ctx, z, logvar)
        n, routes, _ = candidates.shape
        # Marginalise all routes in one training batch. At test time
        # only the sampled route and surviving rows are executed.
        def expand(value):
            return value.repeat_interleave(routes, dim=0)

        cost = z.new_tensor([w.macs for w in work]).repeat(n)
        estimate, error, cost, _ = self.expected_path(
            expand(x), expand(prior), expand(rel),
            candidates.reshape(-1, 3), expand(logvar), expand(y), cost)
        mean = (probs[:, :, None] * estimate.reshape(n, routes, 3)).sum(1)
        objective = error.reshape(n, routes) + penalty * cost.reshape(
            n, routes) / COST_UNIT
        loss = (probs * objective).sum(1).mean()
        # Proper heteroscedastic scoring of the initial recognition estimate.
        calibration = .5 * ((z - y).square() * (-logvar).exp() + logvar)
        loss = loss + .02 * calibration.mean()
        # Explicit transpose products are not visible to Linear hooks.
        manual_macs = (n * routes * self.max_steps
                       * self.generator.refine_work.macs)
        return loss, update_belief(belief, x, mean), manual_macs

    def infer(self, x, belief, rng=None, ablate=None):
        ctx, prior, rel, z, logvar = self.recognise(x, belief)
        rows = torch.arange(len(x), device=x.device)
        ledger = Ledger(len(x), x.device)
        ledger.add(rows, self.recognition_work)
        z, route = self.route_infer(ctx, z, logvar, ledger, rng, ablate)
        z, h = self.generator.initialise(z)
        ledger.add(rows, self.generator.init_work)
        final = torch.empty_like(z)
        residual = torch.empty(len(x), device=x.device)
        for step in range(self.max_steps + 1):
            errors = self.generator.errors((z, h), x[rows], prior[rows],
                                           rel[rows])
            ledger.add(rows, self.generator.error_work)
            if step == self.max_steps:
                stop = torch.ones(len(rows), device=x.device, dtype=torch.bool)
            else:
                p = self.hazard(errors, logvar[rows], x[rows], step)
                ledger.add(rows, self.stop_work)
                if rng is None:
                    stop = p >= .5
                else:
                    stop = torch.rand(p.shape, device=x.device,
                                      generator=rng) < p
            final[rows[stop]] = z[stop]
            residual[rows[stop]] = errors[-1][stop]
            keep = ~stop
            if not keep.any():
                break
            rows = rows[keep]
            ledger.add(rows, self.generator.refine_work)
            z, h = self.generator.refine((z[keep], h[keep]),
                                        tuple(e[keep] for e in errors),
                                        rel[rows], self.rate)
        return {'ranges': final, 'energy': residual,
                'uncertainty': (.5 * logvar).exp().mean(-1),
                'cost': ledger.counts, 'route': route,
                'belief': update_belief(belief, x, final)}


class MonolithicHybrid(ModelB):
    """Always-on jointly pretrained generalist, without adaptive routing."""
    def __init__(self, generator, pretrained, max_steps=8, hidden=32):
        super().__init__(generator, max_steps, hidden)
        self.pretrained = pretrained.requires_grad_(False)
        self.adapter = nn.Linear(3, 3)

    @property
    def prior_work(self):
        return (dense_work(self.pretrained) + dense_work(self.adapter)
                + Work(modules=1))

    def proposal(self, ctx, z):
        inp = torch.cat([z, ctx[:, 9:12], ctx[:, 6:9], ctx[:, 3:6],
                         ctx[:, 12:15]], -1)
        delta = .3 * self.adapter(self.pretrained(inp, 0)).tanh()
        return (z + delta).clamp(0, 1)

    def route_train(self, ctx, z, logvar, ablate=None):
        del logvar, ablate
        return (self.proposal(ctx, z)[:, None], z.new_ones((len(z), 1)),
                [self.prior_work])

    def route_infer(self, ctx, z, logvar, ledger, rng, ablate):
        del logvar, rng, ablate
        ledger.add(slice(None), self.prior_work)
        return (self.proposal(ctx, z),
                torch.zeros(len(z), dtype=torch.long, device=z.device))
