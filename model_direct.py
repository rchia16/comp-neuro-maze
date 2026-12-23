"""Direct spatial estimator and policy baselines, without predictive coding."""
import torch
from torch import nn

from resource_cost import Ledger, Work, dense_work, linear_work
from spatial_belief import update_belief


class DirectSpatial(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(9, hidden), nn.Tanh(),
                                     nn.Linear(hidden, 3), nn.Sigmoid())

    def infer(self, x, belief, rng=None, ablate=None):
        del rng, ablate
        z = self.network(x)
        ledger = Ledger(len(x), x.device)
        ledger.add(slice(None), dense_work(self.network))
        zeros = z.new_zeros(len(z))
        return {'ranges': z, 'energy': zeros + float('nan'),
                'uncertainty': zeros + float('nan'),
                'cost': ledger.counts, 'route': zeros.long(),
                'belief': update_belief(belief, x, z)}

    def objective(self, x, y, belief, penalty):
        result = self.infer(x, belief)
        loss = (result['ranges'] - y).square().mean()
        return loss, result['belief'], 0


class RecurrentSpatial(DirectSpatial):
    """Recurrent direct baseline with access to the same motion history."""

    def __init__(self, hidden=16):
        nn.Module.__init__(self)
        self.hidden = hidden
        self.recurrent = nn.GRUCell(9, hidden)
        self.readout = nn.Linear(hidden, 3)

    def infer(self, x, belief, rng=None, ablate=None):
        del rng, ablate
        h = belief.hidden
        if h is None:
            h = x.new_zeros((len(x), self.hidden))
        h = self.recurrent(x, h)
        z = self.readout(h).sigmoid()
        ledger = Ledger(len(x), x.device)
        # Three gates, each with input and recurrent affine products.
        work = (linear_work(9, 3 * self.hidden)
                + linear_work(self.hidden, 3 * self.hidden)
                + linear_work(self.hidden, 3) + Work(recurrent=1))
        ledger.add(slice(None), work)
        zeros = z.new_zeros(len(z))
        return {'ranges': z, 'energy': zeros + float('nan'),
                'uncertainty': zeros + float('nan'),
                'cost': ledger.counts, 'route': zeros.long(),
                'belief': update_belief(belief, x, z, h,
                                        detach_hidden=not self.training)}


class DirectPolicy(nn.Module):
    """Three actions: advance, turn left, turn right. No map or pose input."""

    def __init__(self, hidden=32, recurrent=False, inputs=12):
        super().__init__()
        self.hidden = hidden
        self.recurrent = recurrent
        self.encoder = (nn.GRUCell(inputs, hidden) if recurrent
                        else nn.Linear(inputs, hidden))
        self.readout = nn.Linear(hidden, 3)

    def forward(self, x, state=None):
        if self.recurrent:
            if state is None:
                state = x.new_zeros((len(x), self.hidden))
            state = self.encoder(x, state)
            return self.readout(state), state
        return self.readout(self.encoder(x).tanh()), None
