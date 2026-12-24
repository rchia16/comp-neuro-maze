"""Navigation policies trained on returns. Charge executed dense MACs only."""

import torch
from torch import nn
from model_a import GenerativeModel


class Infeasible(Exception):
    pass


class Meter:
    def __init__(self, cap):
        self.cap = cap
        self.parts = {}

    @property
    def total(self):
        return sum(self.parts.values())

    def fits(self, n):
        return self.cap is None or self.total + n <= self.cap

    def charge(self, name, n):
        if not self.fits(n):
            raise Infeasible
        self.parts[name] = self.parts.get(name, 0) + n


def sample(logits, uniform):
    p = logits.softmax(-1)
    i = int((p.detach().cumsum(-1) < uniform).sum().clamp(max=p.numel() - 1))
    return i, logits.log_softmax(-1)[i]


class Agent(nn.Module):
    def __init__(self, name, pretrain=64):
        super().__init__()
        self.name = name
        self.extra = name.endswith("+")
        self.kind = name.rstrip("+").split("_")[0]
        self.width = w = {"B_capacity": 16, "B_compute": 15}.get(
            name, 4 if "small" in name else 12
        )
        self.pc = self.kind in ("A", "B", "C")
        self.enc = nn.Linear(6, w)
        self.read = nn.Linear(w, 5)
        with torch.no_grad():
            self.read.bias[0] += 1.3
        if self.kind == "recurrent":
            self.memory = nn.Linear(w, w)
        if self.kind == "feedforward":
            self.spatial = nn.Linear(w, 3)
            self.expand = nn.Linear(3, w)
        if self.pc:
            self.gen = GenerativeModel(6)
            self.expand = nn.Linear(3, w)
            if self.kind != "A":
                self.init_z = nn.Linear(w, 3)
                self.stop = nn.Linear(6, 2)
        if self.kind == "C":
            self.router = nn.Linear(w, 4)
            self.bank = nn.ModuleList([nn.Linear(3, 3) for _ in range(2)])
            self.prepare(pretrain)
        if self.extra:
            self.think = nn.Linear(w, w)
            self.halt = nn.Linear(w, 2)

    def prepare(self, n):
        """Independent synthetic range task. Matched second bank is a negative control."""
        with torch.random.fork_rng():
            torch.manual_seed(834)
            opt = torch.optim.Adam(self.bank.parameters(), lr=0.04)
            for _ in range(n):
                x = torch.rand(32, 3)
                # Matched affine targets. One carries span and offset, the
                # other is a deterministic channel permutation.
                y = 1 - x[:, [1, 2, 0]]
                spatial = torch.stack(
                    (
                        (x[:, 0] + x[:, 2]) / 2,
                        x[:, 1],
                        (1 + x[:, 2] - x[:, 0]) / 2,
                    ),
                    dim=1,
                )
                targets = [spatial, y]
                if "general" in self.name:
                    targets = [(spatial + y) / 2] * 2
                if "unrelated" in self.name:
                    targets = [y, y]
                loss = sum(
                    (m(x) - t).square().mean()
                    for m, t in zip(self.bank, targets)
                )
                opt.zero_grad()
                loss.backward()
                if "random" not in self.name:
                    opt.step()
        self.bank.requires_grad_(False)

    def decide(
        self,
        obs,
        state,
        u,
        cap=None,
        k=16,
        bank=2,
        remove=None,
        forget=False,
        deliberate=4,
        action_sampler=sample,
    ):
        meter = Meter(cap)
        w = self.width
        x = torch.as_tensor(obs, dtype=torch.float32)
        meter.charge("encode", 6 * w)
        h = self.enc(x)
        score = h.new_zeros(())
        prev, zprev = (
            state
            if state is not None and not forget
            else (torch.zeros(w), torch.full((3,), 0.5))
        )
        z = zprev
        reserve = 5 * w
        route = []
        steps = thoughts = 0
        if self.kind == "recurrent":
            meter.charge("memory", w * w)
            h = h + self.memory(prev)
        h = h.tanh()
        if self.kind == "feedforward":
            meter.charge("spatial", 6 * w)
            h = self.expand(self.spatial(h).tanh()).tanh()
        if self.pc:
            if self.kind != "A":
                meter.charge("init", 3 * w)
                z = self.init_z(h).sigmoid()
            if (
                self.kind == "C"
                and bank
                and meter.fits(4 * w + 9 + 18 + 3 * w + reserve)
            ):
                meter.charge("routing", 4 * w)
                idx, lp = sample(self.router(h), u[1])
                if "fixed" in self.name:
                    idx = 3
                else:
                    score = score + lp
                for j in range(2):
                    if (
                        idx & (1 << j)
                        and j != remove
                        and len(route) < bank
                        and meter.fits(9 + 18 + 3 * w + reserve)
                    ):
                        meter.charge("specialist", 9)
                        z = (z + self.bank[j](x[:3]).sigmoid()) * 0.5
                        route.append(j)
            meter.charge("prior", 18)
            st = self.gen.initialise(z[None, :])
            reliability = torch.ones(1, 1)
            sensory = x[:3] if self.kind != "A" else x[:3] + 0.1 * h[:3]
            inputs = torch.cat([sensory, torch.ones(3)])[None, :]
            for i in range(k):
                if not meter.fits(
                    72 + 3 * w + reserve + (12 if self.kind != "A" else 0)
                ):
                    break
                if self.kind != "A":
                    meter.charge("stop", 12)
                    go, lp = sample(
                        self.stop(torch.cat([st[0][0], x[:3]])), u[2 + i]
                    )
                    score = score + lp
                    if not go:
                        break
                meter.charge("error", 36)
                errors = self.gen.errors(
                    st, inputs, zprev[None, :], reliability
                )
                meter.charge("refine", 36)
                st = self.gen.refine(st, errors, reliability)
                steps += 1
            z = st[0][0]
            meter.charge("belief", 3 * w)
            h = (self.expand(z) + (0 if self.kind == "A" else h)).tanh()
        if self.extra:
            for i in range(deliberate):
                if not meter.fits(2 * w + w * w + reserve):
                    break
                meter.charge("halt", 2 * w)
                go, lp = sample(self.halt(h), u[18 + i])
                score = score + lp
                if not go:
                    break
                meter.charge("deliberate", w * w)
                h = (h + self.think(h)).tanh()
                thoughts += 1
        meter.charge("action", reserve)
        a, lp = action_sampler(self.read(h), u[0])
        return (
            a,
            score + lp,
            (h, z),
            dict(
                mac=meter.total,
                parts=meter.parts,
                steps=steps,
                route=route,
                thoughts=thoughts,
            ),
        )
