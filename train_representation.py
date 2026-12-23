"""Stage 2 window inference with a shared spatial state and cost objective."""

import torch
from torch import Tensor, nn

from pretrain_spatial import network, odometry
from representation_data import FRAMES
from resource_cost import dense_work

CAPS = (0, 1, 2, 4, 8, 16)
CHECKPOINTS = (0, 5, 10, 20, 40, 60, 80, 100)
FAMILIES = ("current", "recurrent", "A", "B", "C", "C_general",
            "C_random", "C_fixed", "C_removed", "B_general",
            "recurrent_general")
INPUTS = FRAMES * 8


def spatial_loss(output: Tensor, y: Tensor) -> Tensor:
    """Per-window spatial error and Gaussian / circular log scores."""
    mu, lv = output.chunk(2, -1)
    lv = lv.clamp(-7, 3)
    delta = mu - y
    linear = [0, 1, 3, 4, 5, 6, 7]
    squared = delta[..., linear].square()
    logvar = lv[..., linear]
    gaussian = .5 * (squared * (-logvar).exp() + logvar)
    loss = (squared + .02 * gaussian).sum(-1)
    # Exclude pointing at the start itself, where bearing is undefined.
    for index in (2, 8):
        error = 1 - delta[..., index].cos()
        kappa = (-lv[..., index]).exp()
        nll = kappa * error + torch.special.i0e(kappa).log()
        term = error + .02 * nll
        if index == 8:
            term = term * (y[..., :2].norm(dim=-1) > .05)
        loss = loss + term
    return loss / 9


def macs(module: nn.Module) -> int:
    return dense_work(module).macs


class Estimator(nn.Module):
    """Window-level estimator. Only forward inputs are sensory and motion."""

    def __init__(self, family: str, banks: dict):
        super().__init__()
        if family not in FAMILIES:
            raise ValueError(family)
        self.family = family
        self.direct = family.startswith("recurrent") or family == "current"
        self.routed = family.startswith("C") and family != "C_fixed"
        self.bank = nn.ModuleDict()
        if self.direct:
            if family == "current":
                self.read = network(8, 40, 18)
            else:
                self.memory = nn.GRU(8, 32, batch_first=True)
                self.read = nn.Linear(32, 18)
        else:
            self.generator = nn.Linear(4, 4, bias=False)
            self.read = network(7, 32, 11)
            if family != "A":
                self.init = network(INPUTS, 40, 7)
                self.budget = network(12, 16, len(CAPS))
        if family.startswith("C") or family.endswith("_general"):
            key = "general" if family.endswith("_general") else "spatial"
            if family == "C_random":
                key = "random"
            if family != "C_removed":
                self.bank["primary"] = banks[key]
            if self.routed:
                self.bank["other"] = banks["unrelated"]
                self.router = network(INPUTS, 16, 3)
            self.translate = nn.Linear(4, 4, bias=False)
            self.adapter = nn.Linear(14, 18 if self.direct else 7)

    def module_cost(self, key: str) -> int:
        return (macs(self.bank[key]) + macs(self.adapter)
                + FRAMES * macs(self.translate))

    def proposal(self, x, key):
        sensory = self.translate(x[:, :, :4])
        module = self.bank[key](torch.cat((sensory, x[:, :, 4:]), -1))
        return self.adapter(module), module

    def direct_output(self, x):
        cost = macs(self.read)
        if self.family == "current":
            output = self.read(x[:, -1])
        else:
            h, _ = self.memory(x)
            output = self.read(h[:, -1])
            cost += FRAMES * 3 * 32 * (32 + 8)
        return output, cost

    def prior(self, x):
        # Backproject the last available pre-terminal cue. A static range
        # prior is approximate during motion and over cue gaps.
        visible = x[:, :-1, 4]
        idx = (visible * torch.arange(1, FRAMES)).argmax(1)
        cue = x[torch.arange(len(x)), idx, :4]
        ranges = cue @ self.generator.weight
        return torch.cat((odometry(x), ranges), -1)

    def residual(self, z, frame):
        return (self.generator(z[:, 3:]) - frame[:, :4]) * frame[:, 4:5]

    def refine(self, z, prior, residual):
        """Gradient step on sensory mismatch plus temporal prior error."""
        pose = z[:, :3] - .25 * (z[:, :3] - prior[:, :3])
        grad = residual @ self.generator.weight + .12 * (
            z[:, 3:] - prior[:, 3:])
        return torch.cat((pose, z[:, 3:] - .3 * grad), -1)

    def readout(self, z):
        return torch.cat((z, self.read(z)), -1)

    def probabilities(self, x, intervention):
        logits = self.router(x.flatten(1))
        if intervention == "remove_prior" or self.family == "C_removed":
            logits[:, 1] = -torch.inf
        if intervention == "remove_unrelated":
            logits[:, 2] = -torch.inf
        return logits.softmax(-1)

    def objective(self, x: Tensor, y: Tensor, penalty: float,
                  normalizer: int) -> tuple[Tensor, int]:
        """Exact finite route/budget expectation and extra forward MACs."""
        n = len(x)
        extra = 0
        if self.direct:
            base, cost = self.direct_output(x)
            extra = n * (cost - macs(self.read))
            if self.bank:
                base = base + self.proposal(x, "primary")[0]
                cost += self.module_cost("primary")
            loss = spatial_loss(base, y).mean() + penalty * cost / normalizer
            return loss, extra

        prior = self.prior(x)
        extra += n * 16
        cost = 16
        if self.family == "A":
            z = prior
        else:
            z = self.init(x.flatten(1))
            cost += macs(self.init) + macs(self.budget)
        choices = [z]
        costs = [cost]
        probs = x.new_ones(n, 1)
        if self.routed:
            probs = self.probabilities(x, "intact")
            if self.family == "C_removed":
                probs = probs[:, [0, 2]]
            costs[0] += macs(self.router)
            for key in self.bank:
                choices.append(z + self.proposal(x, key)[0])
                costs.append(costs[0] + self.module_cost(key))
        elif self.bank:
            choices = [z + self.proposal(x, "primary")[0]]
            costs[0] += self.module_cost("primary")
        routes = len(choices)
        z = torch.cat(choices)
        prior = prior.repeat(routes, 1)
        last = x[:, -1].repeat(routes, 1)
        err = self.residual(z, last)
        if self.family != "A":
            options = self.budget(torch.cat((z, err, last[:, 4:5]), -1))
            weights = options.softmax(-1)
        else:
            weights = x.new_zeros(n, len(CAPS))
            weights[:, -1] = 1
        states = [z]
        for k in range(1, CAPS[-1] + 1):
            z = self.refine(z, prior, err)
            extra += len(z) * 16
            err = self.residual(z, last)
            if k in CAPS:
                states.append(z)
        pred = self.readout(torch.stack(states, dim=1))
        losses = spatial_loss(pred, y.repeat(routes, 1)[:, None])
        work = (x.new_tensor(costs).repeat_interleave(n)[:, None]
                + macs(self.read) + 16 + 32 * x.new_tensor(CAPS))
        expected = (weights * (losses + penalty * work / normalizer)).sum(1)
        return (expected.view(routes, n).T * probs).sum(1).mean(), extra

    @torch.no_grad()
    def infer(self, x: Tensor, cap: int = 16,
              intervention: str = "intact") -> dict:
        """Discrete modal routing. Execute only selected rows and steps."""
        if cap not in CAPS or (self.direct and cap != CAPS[-1]):
            raise ValueError("Unavailable refinement cap")
        if intervention != "intact" and (
                self.family != "C" or intervention not in (
                    "bypass", "fixed", "remove_prior", "remove_unrelated",
                    "perturb", "remove_path", "remove_boundary")):
            raise ValueError(intervention)
        n = len(x)
        steps = torch.zeros(n, dtype=torch.long)
        route = torch.zeros_like(steps)
        cost = torch.zeros_like(steps)
        residual = x.new_zeros(n, 4)
        module = x.new_zeros(n, 14)
        if self.direct:
            z, base = self.direct_output(x)
            cost += base
        else:
            prior = self.prior(x)
            cost += 16
            if self.family == "A":
                z = prior.clone()
            else:
                z = self.init(x.flatten(1))
                cost += macs(self.init)
        if self.routed and intervention not in ("bypass", "fixed"):
            route = self.probabilities(x, intervention).argmax(1)
            cost += macs(self.router)
        elif self.bank and intervention != "bypass":
            route[:] = 1
        for index, key in enumerate(("primary", "other"), 1):
            rows = torch.where(route == index)[0]
            if not len(rows):
                continue
            delta, raw = self.proposal(x[rows], key)
            module[rows] = raw
            if index == 1:
                if intervention == "perturb":
                    # Orthogonal rotation preserves the contribution norm.
                    delta = delta.roll(1, -1)
                if intervention in ("remove_path", "remove_boundary"):
                    # Zero the submodule contribution, keeping execution.
                    part = torch.arange(14) % 7 < 3
                    mask = part if intervention == "remove_path" else ~part
                    raw[:, mask] = 0
                    delta = self.adapter(raw)
                    cost[rows] += macs(self.adapter)
            z[rows] += delta
            cost[rows] += self.module_cost(key)
        if self.direct:
            output = z
        else:
            last = x[:, -1]
            residual = self.residual(z, last)
            cost += 16
            if self.family == "A":
                steps[:] = cap
            else:
                features = torch.cat((z, residual, last[:, 4:5]), -1)
                choice = self.budget(features).argmax(1)
                steps = torch.tensor(CAPS)[choice].clamp_max(cap)
                cost += macs(self.budget)
            for k in range(cap):
                rows = torch.where(steps > k)[0]
                if not len(rows):
                    break
                z[rows] = self.refine(z[rows], prior[rows], residual[rows])
                residual[rows] = self.residual(z[rows], last[rows])
                cost[rows] += 32
            output = self.readout(z)
            cost += macs(self.read)
        return dict(output=output, route=route, iterations=steps, macs=cost,
                    residual=residual, module=module)
