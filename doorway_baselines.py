"""Fixed-exposure direct learners and input interventions."""

from time import perf_counter
import numpy as np
import torch
from torch import nn
from doorway_trials import SCALE


def cache(x, y, train):
    """Exact Euclidean nearest neighbour, first training row breaks ties."""
    v = torch.tensor(x.flatten().reshape(len(x), -1))
    bank = v[train]
    ids = torch.cat(
        [torch.cdist(chunk, bank).argmin(1) for chunk in v.split(256)]
    )
    return y[train][ids.numpy()]


def inputs(x, name):
    v = x.copy()
    if name == "current":
        v = v[:, -1:]
    elif name == "sensory":
        v = v[:, :, :42]
    elif name == "motion":
        v = v[:, :, 42:]
    elif name == "mask":
        v = v[:, :, 21:42]
    elif name == "anchor":
        visible = v[:, :, 21:42].any(2)
        j = v.shape[1] - 1 - visible[:, ::-1].argmax(1)
        idx = np.arange(v.shape[1])[None, :]
        v[idx != j[:, None], :42] = 0
        v[idx <= j[:, None], 42:] = 0
    # Fixed unit conversion only, no fitting to held-out distributions.
    if name not in ("mask", "sensory"):
        v[:, :, -3:] *= SCALE * [5, 5, 15]
    return torch.tensor(v.copy())


class Direct(nn.Module):
    def __init__(self, shape, width, recurrent):
        super().__init__()
        t, f = shape
        self.recurrent = recurrent
        self.body = (
            nn.GRU(f, width, batch_first=True)
            if recurrent
            else nn.Sequential(
                nn.Flatten(), nn.Linear(t * f, width), nn.ReLU()
            )
        )
        self.head = nn.Linear(width, 2)
        self.macs = (
            3 * t * (f + width) * width if recurrent else t * f * width
        ) + width * 2

    def forward(self, x):
        h = self.body(x)
        return self.head(h[0][:, -1] if self.recurrent else h)


def interventions(x, b, seed):
    """Replace only the specified input stream, preserving trial length."""
    v = x.copy()
    v[:, :-1, :42] = 0
    yield "removed", v
    rng = np.random.default_rng(seed)
    v = x.copy()
    for i in range(len(v)):
        v[i, 1:-1, :42] = v[
            i, rng.permutation(np.arange(1, v.shape[1] - 1)), :42
        ]
    yield "shuffle", v
    v = x.copy()
    for k in (3, 4, 5):
        ids = np.flatnonzero(b["k"] == k).reshape(-1, 2)
        v[ids, :, 42:] = x[ids[:, ::-1], :, 42:]
    yield "reverse_motion", v
    v = x.copy()
    for k in (2, 3, 4, 5):
        ids = np.flatnonzero(b["k"] == k).reshape(-1, 2, 1 if k == 2 else 2)
        v[ids, :, :21] = x[ids[:, ::-1], :, :21]
    yield "decoy", v


def fit(b, c, seed, out):
    """No model selection. Identical shuffled minibatches, centred targets."""
    train = np.flatnonzero(b["split"] == "train")
    val = (b["split"] == "validation") & np.isin(b["k"], [3, 4, 5])
    y = b["y"]
    mean = y[train].mean(0)
    target = torch.tensor(y - mean, dtype=torch.float32)
    costs = []
    curves = []
    predictions = {}
    for name, width in dict(
        current=96,
        mask=24,
        motion=96,
        sensory=12,
        anchor=12,
        window=12,
        work_window=110,
        gru=24,
    ).items():
        tic = perf_counter()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        x = inputs(b["x"], name)
        model = Direct(x.shape[1:], width, name == "gru")
        optim = torch.optim.Adam(model.parameters(), lr=c["lr"])
        setup = perf_counter() - tic
        spent = 0.0
        reached = None
        for epoch in range(max(c["epochs"]) + 1):
            start = perf_counter()
            if epoch:
                order = rng.permutation(train)
                for i in range(0, len(train), c["batch"]):
                    ids = order[i : i + c["batch"]]
                    optim.zero_grad()
                    loss = (model(x[ids]) - target[ids]).square().sum(1).mean()
                    loss.backward()
                    optim.step()
            spent += perf_counter() - start
            if epoch in c["epochs"]:
                with torch.no_grad():
                    mae = np.linalg.norm(
                        model(x[val]).numpy() + mean - y[val], axis=1
                    ).mean()
                exposure = epoch * len(train)
                curves.append(
                    dict(
                        model=name,
                        seed=seed,
                        epoch=epoch,
                        exposure=exposure,
                        validation_m=mae,
                        train_s=spent,
                    )
                )
                if reached is None and mae <= c["error_m"]:
                    reached = exposure
        model.eval()
        torch.save(
            dict(weights=model.state_dict(), mean=mean.tolist(), width=width),
            out / f"{seed}_{name}.pt",
        )
        with torch.no_grad():
            start = perf_counter()
            predictions[name] = (
                np.concatenate([model(a).numpy() for a in x.split(512)]) + mean
            )
            elapsed = perf_counter() - start
            if name in ("window", "gru", "work_window", "anchor"):
                for label, v in interventions(b["x"], b, seed):
                    predictions[name + "_" + label] = (
                        np.concatenate(
                            [
                                model(a).numpy()
                                for a in inputs(v, name).split(512)
                            ]
                        )
                        + mean
                    )
        params = sum(p.numel() for p in model.parameters())
        costs.append(
            dict(
                seed=seed,
                model=name,
                parameters=params,
                bytes=params * 4,
                setup_s=setup,
                train_s=spent,
                eval_s=elapsed,
                eval_n=len(y),
                mac=model.macs,
                train_forward_mac=model.macs * exposure,
                criterion_exposure=reached,
            )
        )
    return predictions, costs, curves
