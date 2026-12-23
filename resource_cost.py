"""Executed dense arithmetic and logical memory accounting, not energy.

MACs are counted for the actual active rows, including transpose products
in predictive-coding updates. Other operations and physical memory traffic
are not implied by MAC counts. See docs/energy.md.
"""
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Work:
    macs: int = 0
    elements: int = 0
    updates: int = 0
    modules: int = 0
    routes: int = 0
    recurrent: int = 0

    def __add__(self, other):
        return Work(*(a + b for a, b in zip(self.values(), other.values())))

    def __mul__(self, count):
        return Work(*(a * count for a in self.values()))

    def values(self):
        return (self.macs, self.elements, self.updates, self.modules,
                self.routes, self.recurrent)


FIELDS = ('macs', 'logical_elements', 'iterations', 'module_calls',
          'router_calls', 'recurrent_updates')


def linear_work(inputs: int, outputs: int) -> Work:
    """One row: dense MACs, logical weight/input/bias/output elements."""
    return Work(inputs * outputs, inputs * outputs + inputs + 2 * outputs)


def dense_work(module: nn.Module) -> Work:
    """Sum the linear layers in a single feedforward execution."""
    total = Work()
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            total += linear_work(layer.in_features, layer.out_features)
    return total


class Ledger:
    """Accumulate per-observation cost for actually executed branches."""

    def __init__(self, rows, device):
        self.counts = torch.zeros((rows, len(FIELDS)), dtype=torch.int64,
                                  device=device)

    def add(self, indices, work: Work):
        self.counts[indices] += torch.tensor(work.values(),
                                             device=self.counts.device)


class ForwardCounter:
    """Track dense forward execution during training, not autograd FLOPs.

    Manual transpose products in predictive coding are added explicitly.
    A backward estimate is reported separately and never labelled measured.
    """

    def __init__(self, module):
        self.macs = 0
        self.handles = []
        for layer in module.modules():
            if isinstance(layer, nn.Linear):
                self.handles.append(layer.register_forward_hook(self.hook))

    def hook(self, layer, inputs, output):
        rows = output.numel() // layer.out_features
        self.macs += rows * layer.in_features * layer.out_features

    def close(self):
        for handle in self.handles:
            handle.remove()
