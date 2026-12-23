"""Model C: learned discrete routing to frozen spatial computations.

The route distribution includes bypass, individual modules and selected
compositions. No oracle task/module labels are supplied to the router.
Training integrates over routes; inference executes the selected route.
"""
import torch
from torch import nn

from model_b import CONTEXT_DIM, ModelB
from pretrain_modules import NAMES
from resource_cost import Work, dense_work

ROUTES = ((), (0,), (1,), (2,), (3,), (4,), (0, 1), (2, 4), (3, 4))
ROUTE_NAMES = tuple('+'.join(NAMES[i] for i in route) or 'bypass'
                    for route in ROUTES)


class ModelC(ModelB):
    def __init__(self, generator, bank, max_steps=8, hidden=32,
                 fixed_route=None, rate=.35):
        super().__init__(generator, max_steps, hidden, rate)
        self.bank = bank.requires_grad_(False)
        self.adapters = nn.ModuleList(nn.Linear(3, 3) for _ in NAMES)
        self.router = nn.Sequential(nn.Linear(CONTEXT_DIM + 6, 16),
                                    nn.Tanh(), nn.Linear(16, len(ROUTES)))
        self.fixed_route = fixed_route
        if fixed_route is not None:
            self.router.requires_grad_(False)

    @staticmethod
    def module_input(ctx, z):
        # Recognition estimate, previous local belief, body motion,
        # visibility, and odometric pose. No world coordinates or labels.
        return torch.cat([z, ctx[:, 9:12], ctx[:, 6:9], ctx[:, 3:6],
                          ctx[:, 12:15]], -1)

    def route_probs(self, ctx, z, logvar, ablate):
        if isinstance(ablate, tuple):
            ablate = ablate[0] if ablate[1] == "exclude" else None
        if self.fixed_route is not None:
            if ablate is not None and ablate in ROUTES[self.fixed_route]:
                raise ValueError('Ablation invalidates the fixed route')
            probs = z.new_zeros((len(z), len(ROUTES)))
            probs[:, self.fixed_route] = 1
            return probs
        logits = self.router(torch.cat([ctx, z, logvar], -1))
        if ablate is not None:
            allowed = torch.tensor([ablate not in route for route in ROUTES],
                                   device=z.device)
            logits = logits.masked_fill(~allowed, -torch.inf)
        return logits.softmax(-1)

    @property
    def route_overhead(self):
        if self.fixed_route is not None:
            return Work()
        return dense_work(self.router) + Work(routes=1)

    def expert_work(self, i):
        return (dense_work(self.bank[i]) + dense_work(self.adapters[i])
                + Work(modules=1))

    def route_work(self, route):
        cost = self.route_overhead
        for i in route:
            cost += self.expert_work(i)
        return cost

    def apply_expert(self, inp, i):
        # Frozen weights but gradients may pass through inputs to the
        # recognition network; adapters are trainable.
        return self.adapters[i](self.bank[i](inp, i)).tanh() * .3

    def route_train(self, ctx, z, logvar, ablate=None):
        probs = self.route_probs(ctx, z, logvar, ablate)
        inp = self.module_input(ctx, z)
        if self.fixed_route is not None:
            route = ROUTES[self.fixed_route]
            delta = sum((self.apply_expert(inp, i) for i in route),
                        torch.zeros_like(z)) / max(1, len(route))
            return ((z + delta).clamp(0, 1)[:, None],
                    z.new_ones((len(z), 1)), [self.route_work(route)])
        experts = [self.apply_expert(inp, i) for i in range(len(NAMES))]
        candidates = []
        for route in ROUTES:
            delta = sum((experts[i] for i in route), torch.zeros_like(z))
            candidates.append((z + delta / max(1, len(route))).clamp(0, 1))
        return (torch.stack(candidates, 1), probs,
                [self.route_work(route) for route in ROUTES])

    def route_infer(self, ctx, z, logvar, ledger, rng, ablate):
        probs = self.route_probs(ctx, z, logvar, ablate)
        ledger.add(slice(None), self.route_overhead)
        if rng is None:
            chosen = probs.argmax(-1)
        else:
            chosen = torch.multinomial(probs, 1, generator=rng).squeeze(-1)
        out = z.clone()
        inp = self.module_input(ctx, z)
        for k, route in enumerate(ROUTES):
            rows = torch.where(chosen == k)[0]
            if len(rows) == 0 or not route:
                continue
            delta = torch.zeros_like(z[rows])
            for i in route:
                contribution = self.apply_expert(inp[rows], i)
                if ablate != (i, "zero"):
                    delta += contribution
                ledger.add(rows, self.expert_work(i))
            out[rows] = (z[rows] + delta / len(route)).clamp(0, 1)
        return out, chosen
