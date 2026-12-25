"""Opt-in aligned square pilot. Only nine-frame prefixes enter inference."""

import torch
from torch import Tensor, nn

from diagnostic_correction import innovation
from diagnostic_models import MotionControl, ROTATION_MACS
from pretrain_spatial import odometry
from representation_data import FRAMES, Replay
from train_representation import CAPS, macs, spatial_loss


def calibration(training: Replay, config: dict) -> tuple[Tensor, Tensor]:
    """Fit displacement to cue change on visible training pairs only."""
    visible = training.x[:, -1, 4].bool()
    x = training.x[visible]
    xy = training.y[visible, :2]
    delta = innovation(x, xy, xy.new_zeros(2, 4))
    if torch.linalg.matrix_rank(xy) != 2:
        raise ValueError("Insufficient independent training displacements")
    j = torch.linalg.lstsq(xy.double(), delta.double(),
                           driver="gels").solution.float()
    # Same Gaussian assumptions as diagnostic_correction.reference.
    ratio = 2 * config["sensor_sd"]**2 / motion_variance(config)
    gain = j.T @ torch.linalg.inv(j @ j.T + ratio * torch.eye(2))
    return j, gain


def motion_variance(config: dict) -> float:
    """Per-axis variance after the five translations, in square metres."""
    return 2 * .035**2 + 3 * config["blackout_sd_m"]**2


class CorrectionModel(MotionControl):
    """Shared motion prior, fixed endpoint or within-loop pose update."""

    def __init__(self, family: str, width: int, config: dict,
                 j: Tensor, gain: Tensor):
        if family not in ("recurrent", "A", "B"):
            raise ValueError(family)
        super().__init__(family, {}, "shared")
        self.register_buffer("jacobian", j)
        self.register_buffer("gain", gain)
        sd = motion_variance(config)**.5
        self.register_buffer("sigma", torch.tensor([sd, sd, 0.]))
        if self.direct:
            self.memory = nn.GRU(8, width, batch_first=True)
            self.read = nn.Linear(width, 18)

    def motion_prior(self, x: Tensor) -> Tensor:
        pose = odometry(x)
        summary = torch.cat((pose, self.sigma.expand_as(pose)), -1)
        return pose + self.adjust(summary)

    def direct_output(self, x: Tensor) -> tuple[Tensor, int]:
        state, _ = self.memory(x)
        out = self.read(state[:, -1])
        pose = out[:, :3] + self.motion_prior(x)
        width = self.memory.hidden_size
        work = FRAMES * 3 * width * (8 + width) + macs(self.read)
        return torch.cat((pose, out[:, 3:]), -1), work

    def correct(self, x: Tensor, state: Tensor) -> Tensor:
        """One innovation on visible rows, preserving other state fields."""
        rows = torch.where(x[:, -1, 4] == 1)[0]
        if not len(rows):
            return state
        delta = innovation(x[rows], state[rows, :2], self.jacobian)
        result = state.clone()
        result[rows, :2] += delta @ self.gain
        return result

    def initial(self, x: Tensor) -> tuple:
        prior = self.prior(x)
        if self.family == "A":
            return prior, prior, None
        state = prior + self.init(x.flatten(1))
        error = self.residual(state, x[:, -1])
        features = torch.cat((state, error, x[:, -1, 4:5]), -1)
        return prior, state, self.budget(features)

    def step(self, x: Tensor, state: Tensor, prior: Tensor,
             coupled: bool) -> Tensor:
        """Use the updated state in the next prior step and final readout."""
        error = self.residual(state, x[:, -1])
        updated = self.refine(state, prior, error)
        return self.correct(x, updated) if coupled else updated

    def objective(self, x: Tensor, y: Tensor, penalty: float,
                  normalizer: int) -> tuple[Tensor, int]:
        """Zero pressure, expected spatial loss and non-hook forward MACs."""
        if penalty != 0:
            raise ValueError("Only zero pressure is defined for v0.1")
        extra = len(x) * ROTATION_MACS
        if self.direct:
            out, work = self.direct_output(x)
            extra += len(x) * (work - macs(self.read))
            return spatial_loss(out, y).mean(), extra

        prior, state, logits = self.initial(x)
        extra += 16 * len(x)  # prior backprojection
        states = [state]
        for k in range(1, CAPS[-1] + 1):
            state = self.step(x, state, prior, True)
            extra += 16 * (len(x) + int(x[:, -1, 4].sum()))
            if k in CAPS:
                states.append(state)
        if logits is None:
            loss = spatial_loss(self.readout(state), y)
        else:
            predictions = self.readout(torch.stack(states, 1))
            scores = spatial_loss(predictions, y[:, None])
            loss = (scores * logits.softmax(-1)).sum(1)
        return loss.mean(), extra

    @torch.no_grad()
    def infer(self, x: Tensor, cap: int = 16,
              intervention: str = "none") -> dict:
        """Execute active rows only. A direct baseline has no step budget."""
        if cap not in CAPS or intervention not in ("none", "fixed", "loop"):
            raise ValueError("Unknown cap or correction")
        if self.direct and (intervention == "loop" or cap != 16):
            raise ValueError("Infeasible recurrent intervention")
        steps = torch.zeros(len(x), dtype=torch.long)
        stop = 0
        if self.direct:
            output, base = self.direct_output(x)
        else:
            prior, state, logits = self.initial(x)
            base = 16 + macs(self.read)
            if logits is None:
                steps.fill_(cap)
            else:
                base += macs(self.init)
                stop = 16 + macs(self.budget)
                steps = torch.tensor(CAPS)[logits.argmax(1)].clamp_max(cap)
            state = state.clone()
            for k in range(cap):
                rows = torch.where(steps > k)[0]
                if not len(rows):
                    break
                state[rows] = self.step(x[rows], state[rows], prior[rows],
                                        intervention == "loop")
            output = self.readout(state)
        visible = x[:, -1, 4].long()
        calls = torch.zeros_like(steps)
        if intervention == "fixed":
            output = self.correct(x, output)
            calls = visible
        elif intervention == "loop":
            calls = steps * visible
        parts = dict(preparation=ROTATION_MACS + macs(self.adjust),
                     estimator=base, stopping=stop, routing=0,
                     refinement=32 * steps, correction=16 * calls)
        return dict(output=output, iterations=steps, corrections=calls,
                    macs=sum(parts.values()), **parts)
