"""Stage 1 supervised priors on fixed windows, independent of target replay."""

from time import perf_counter

import torch
from torch import Tensor, nn

from representation_data import FRAMES, SCALE_M, mapping, replay
from resource_cost import ForwardCounter
from spatial_belief import advance_pose


def network(inputs: int, width: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, width), nn.Tanh(),
                         nn.Linear(width, outputs))


def angle_error(delta: Tensor) -> Tensor:
    return torch.atan2(delta.sin(), delta.cos())


def odometry(x: Tensor) -> Tensor:
    """Relative x/y metres and heading radians from noisy body motion."""
    pose = x.new_zeros(len(x), 3)
    units = x.new_tensor([1, 1, torch.pi])
    for frame in x.unbind(1):
        pose = advance_pose(pose, frame[:, 5:] / units)
    return pose * units


class Prior(nn.Module):
    """Output [pose, four boundaries, seven log variances] per replay."""

    def __init__(self, joint: bool = False):
        super().__init__()
        dim = FRAMES * 8
        if joint:
            self.joint = network(dim, 46, 14)
        else:
            # Equal total parameters: 24*79 + 26*81 = 46*87.
            self.path = network(dim, 24, 6)
            self.boundary = network(dim, 26, 8)

    def forward(self, x: Tensor) -> Tensor:
        if hasattr(self, "joint"):
            return self.joint(x.flatten(1))
        motion = torch.zeros_like(x)
        motion[:, :, 5:] = x[:, :, 5:]
        pose, pv = self.path(motion.flatten(1)).chunk(2, -1)
        ranges, rv = self.boundary(x.flatten(1)).chunk(2, -1)
        return torch.cat((pose, ranges, pv, rv), -1)


def fit(config: dict, seed: int, data) -> tuple[dict, dict]:
    """Train on the same rows with spatial or nuisance regression labels."""
    banks, costs = {}, {}
    rng = torch.Generator().manual_seed(seed)
    nuisance = (data.x.flatten(1) @ torch.randn(72, 7, generator=rng)).sin()
    for name in ("random", "spatial", "general", "unrelated"):
        torch.manual_seed(seed)
        bank = Prior(name == "general")
        optimizer = torch.optim.Adam(bank.parameters(),
                                     lr=config["learning_rate"])
        counter = ForwardCounter(bank)
        start = perf_counter()
        target = nuisance if name == "unrelated" else data.y[:, :7]
        updates = 0
        if name != "random":
            for x, y in zip(data.x.split(config["batch"]),
                            target.split(config["batch"])):
                mu, logvar = bank(x).chunk(2, -1)
                lv = logvar.clamp(-8, 3)
                error = (mu - y).square()
                nll = .5 * (lv + error * (-lv).exp())
                loss = (error + .02 * nll).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                updates += 1
        counter.close()
        costs[name] = dict(seconds=perf_counter() - start, updates=updates,
                           windows=updates * config["batch"],
                           parameters=sum(p.numel()
                                          for p in bank.parameters()),
                           forward_macs=counter.macs)
        banks[name] = bank.eval().requires_grad_(False)
    return banks, costs


@torch.no_grad()
def competence(config: dict, seed: int, banks: dict) -> dict:
    """Test motion only and restoration on distinct validation parents."""
    def sample(probe):
        return replay(config, seed, 2, config["validation_windows"], "A",
                      probe)

    full, missing, blind = sample("clean"), sample("missing"), sample("blind")
    y = full.y
    inverse = torch.Tensor(mapping(config, "A")).T
    metrics = {}

    def score(pose, boundaries, absent):
        drift = (pose[:, :2] - y[:, :2]).norm(dim=1)
        yaw = angle_error(pose[:, 2] - y[:, 2]).abs()
        return dict(drift_m=drift.mean().item(),
                    drift_per_m=drift.sum().item() / full.distance_m.sum(),
                    heading_rad=yaw.mean().item(),
                    restored_m=(boundaries - y[:, 3:7]).abs().mean().item()
                    * SCALE_M,
                    missing_m=(absent - y[:, 3:7]).abs().mean().item()
                    * SCALE_M)

    metrics["analytic"] = score(odometry(blind.x),
                                full.x[:, -1, :4] @ inverse,
                                full.x[:, -5, :4] @ inverse)
    zero = torch.zeros_like(y)
    metrics["zero"] = score(zero, zero[:, 3:7], zero[:, 3:7])
    for name, bank in banks.items():
        motion, returned = bank(blind.x), bank(full.x)
        result = score(motion, returned[:, 3:7], bank(missing.x)[:, 3:7])
        combined = torch.cat((motion[:, :3], returned[:, 3:7]), -1)
        lv = torch.cat((motion[:, 7:10], returned[:, 10:]), -1).clamp(-8, 3)
        covered = (combined - y[:, :7]).abs() <= 1.96 * (.5 * lv).exp()
        result["coverage95"] = covered.float().mean(0).tolist()
        metrics[name] = result
    gates = config["gates"]
    spatial = metrics["spatial"]
    passed = all(
        spatial[key] <= gates["error_fraction_of_null"] * metrics[base][key]
        for base in ("random", "zero")
        for key in ("drift_m", "heading_rad", "restored_m"))
    metrics["passed"] = bool(
        passed and spatial["restored_m"] <=
        gates["restored_fraction_of_missing"] * spatial["missing_m"])
    return metrics
