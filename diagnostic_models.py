"""Targeted interventions on the frozen or retrained window estimator."""

import torch
from torch import Tensor, nn

from pretrain_spatial import odometry
from representation_data import FRAMES
from train_representation import Estimator, macs


# Each frame rotates a 2-vector and accumulates it into relative position.
# These are explicit scalar multiply-adds, separate from dense work.
ROTATION_MACS = FRAMES * 4
VARIANCE_MACS = (FRAMES - 1) * 2


def motion_summary(x: Tensor) -> Tensor:
    """Pose and approximate marginal SDs in metres and radians, [N,6].

    Linearise each heading perturbation about the noisy path. A turn after
    translation affects all subsequent increments. Use the nominal training
    SDs throughout, without a condition label or simulator variance input.
    """
    pose = odometry(x)
    moves = x[:, 1:, 5:]
    yaw = moves[:, :, 2].cumsum(1) - moves[:, :, 2]
    f, left = moves[:, :, :2].unbind(-1)
    dx = f * yaw.cos() - left * yaw.sin()
    dy = f * yaw.sin() + left * yaw.cos()
    # A heading perturbation rotates the remaining displacement by 90 deg.
    lever = torch.stack((-dy, dx), -1)
    remaining = lever.sum(1, keepdim=True) - lever.cumsum(1)
    variance = (FRAMES - 1) * .035**2 + .018**2 * remaining.square().sum(1)
    yaw_sd = x.new_full((len(x), 1), (FRAMES - 1)**.5 * .018)
    return torch.cat((pose, variance.sqrt(), yaw_sd), -1)


class MotionControl(Estimator):
    """Only replace the pose prior or supply the same side input to directs."""

    def __init__(self, family: str, banks: dict, mode: str):
        super().__init__(family, banks)
        if mode not in ("raw", "shared"):
            raise ValueError(mode)
        self.mode = mode
        if mode == "shared":
            self.adjust = nn.Linear(6, 3, bias=False)
            nn.init.zeros_(self.adjust.weight)
        elif not self.direct:
            self.adjust = nn.Linear(FRAMES * 3, 3, bias=False)

    def motion_prior(self, x: Tensor) -> Tensor:
        if self.mode == "shared":
            summary = motion_summary(x)
            return summary[:, :3] + self.adjust(summary)
        return self.adjust(x[:, :, 5:].flatten(1))

    def prior(self, x):
        # Preserve the original last-visible-cue temporal range prior.
        idx = (x[:, :-1, 4] * torch.arange(1, FRAMES)).argmax(1)
        cue = x[torch.arange(len(x)), idx, :4]
        return torch.cat((self.motion_prior(x), cue @ self.generator.weight),
                         -1)

    def direct_output(self, x):
        output, cost = super().direct_output(x)
        if self.mode == "shared":
            pose = output[:, :3] + self.motion_prior(x)
            output = torch.cat((pose, output[:, 3:]), -1)
        return output, cost

    @property
    def arithmetic(self) -> int:
        # Extra rotation for the variance lever and two squared sums.
        if self.mode == "shared":
            return ROTATION_MACS + 3 * VARIANCE_MACS
        return 0

    @property
    def surcharge(self) -> int:
        return self.arithmetic + (macs(self.adjust)
                                  if hasattr(self, "adjust") else 0)

    def objective(self, x, y, penalty, normalizer):
        loss, extra = super().objective(x, y, penalty, normalizer)
        # Work is constant across routes. Linear hooks count adjust.
        return (loss + penalty * self.surcharge / normalizer,
                extra + len(x) * self.arithmetic)

    def infer(self, x, cap=16, intervention="intact"):
        result = super().infer(x, cap, intervention)
        result["macs"] += self.surcharge
        return result


class OriginalControl(Estimator):
    """Original predictive models with explicit odometry charges."""

    def infer(self, x, cap=16, intervention="intact"):
        record = super().infer(x, cap, intervention)
        record["macs"] += ROTATION_MACS
        return record

    def objective(self, x, y, penalty, normalizer):
        loss, extra = super().objective(x, y, penalty, normalizer)
        # Retain the original training objective across archive and fresh
        # fits. The extra cost is constant and has no gradient.
        return loss, extra + len(x) * ROTATION_MACS


class InterfaceControl(OriginalControl):
    """Freeze downstream B input, switch only the primary bank input."""

    def __init__(self, family: str, banks: dict):
        super().__init__(family, banks)
        if family not in ("C", "C_general", "C_random"):
            raise ValueError(family)
        # All three use the same router. Enable C's acute intervention API.
        self.family = "C"
        self.native = None

    def proposal(self, x, key):
        if self.native is None:
            return super().proposal(x, key)
        if key != "primary" or len(x) != len(self.native):
            raise ValueError("Native input is for forced full-panel use")
        raw = self.bank[key](self.native)
        return self.adapter(raw), raw

    def module_cost(self, key):
        cost = super().module_cost(key)
        if self.native is not None:
            cost -= FRAMES * macs(self.translate)
        return cost
