"""Separate training banks for candidate templates and synthetic respondents."""

from time import perf_counter
import numpy as np
import torch

from doorway_baselines import Direct, cache
from order_motion import grid
from representation_data import rotate


def integrate(m):
    """Only commanded velocities, perfect execution, no evaluator pose."""
    v, u = m.transpose(2, 0, 1)
    delta = u * np.pi / 20
    mid = delta.cumsum(1) - delta / 2
    dist = 0.1 * v * np.sinc(delta / (2 * np.pi))
    xy = np.stack([(dist * np.cos(mid)).sum(1), (dist * np.sin(mid)).sum(1)], 1)
    return xy, delta.sum(1)


def ridge(x, y, q):
    x0 = x - x.mean(0)
    b = np.linalg.solve(x0.T @ x0 + 0.1 * np.eye(x.shape[1]), x0.T @ (y - y.mean(0)))
    return y.mean(0) + (q - x.mean(0)) @ b


def bracket(values, x):
    i = np.searchsorted(values, x)
    low, high = values[i - 1 : i + 1]
    w = (x - low) / (high - low)
    return ((low, 1 - w), (high, w))


def lookup(cfg, x, labels, q, test_cmd):
    """Independent linear response maps by command. No pose integration."""
    bank = {
        key: ridge(x, labels[:, i].reshape(len(x), -1), q).reshape(-1, 6, 2)
        for i, key in enumerate(grid(cfg, "train"))
    }
    # Extract the movement key from commands alone. Still and straight have
    # identical labels across all yaw settings, still across all durations.
    out = np.zeros((len(q), 6, 2))
    for i, actions in enumerate(test_cmd):
        for j, (v, u) in enumerate(actions.transpose(0, 2, 1)):
            key = (
                0
                if not v.any()
                else 1 if not u.any() else (2 if u.sum() > 0 else 4) + int(u[0] == 0)
            )
            ticks = round(v.sum()) - 5 if v.any() else 10
            angle = abs(u).max() * 45 if u.any() else 40
            for a, wa in bracket(cfg["train_angles_deg"], angle):
                for t, wt in bracket(cfg["train_straight_ticks"], ticks):
                    out[i, j] += wa * wt * bank[a, t][i, key]
    return out.reshape(-1, 2)


def sequences(obs, cmd):
    seq = np.zeros((len(obs), 19, 13), np.float32)
    seq[:, 0, :11] = obs
    seq[:, 1:, 11:] = cmd
    return seq


def train_gru(x, y, test, cfg, seed):
    torch.manual_seed(seed)
    net = Direct(x.shape[1:], cfg["width"], True)
    optim = torch.optim.Adam(net.parameters(), lr=0.005)
    X, Y = map(torch.FloatTensor, (x, y))
    losses = []
    for _ in range(cfg["epochs"]):
        loss_sum = 0.0
        for batch in torch.randperm(len(x)).split(256):
            optim.zero_grad()
            loss = (net(X[batch]) - Y[batch]).square().mean()
            loss.backward()
            optim.step()
            loss_sum += loss.item() * len(batch)
        losses.append(loss_sum / len(x))
    with torch.no_grad():
        pred = net(torch.FloatTensor(test)).numpy()
    return pred, dict(
        train_mse=losses,
        params=sum(p.numel() for p in net.parameters()),
        macs_per_trial=net.macs,
        train_rows=len(x),
        seed=seed,
    )


def predict(cfg, x, labels, q, motion, test_cmd, seed):
    """Training labels only. The stationary training response supplies the anchor."""
    start = perf_counter()
    y = labels.reshape(-1, 2)
    anchor = labels[:, 0, 0]
    train = sequences(
        x.repeat(len(motion) * 6, 0), np.tile(motion.reshape(-1, 18, 2), (len(x), 1, 1))
    )
    cmd = test_cmd.reshape(-1, 18, 2)
    test = sequences(q.repeat(6, 0), cmd)
    held = ridge(x, anchor, q).repeat(6, 0)
    disp, yaw = integrate(cmd)
    update = rotate(held - disp, -yaw)
    forward = np.stack([0.1 * cmd[:, :, 0].sum(1), np.zeros(len(cmd))], 1)
    additive = rotate(held - forward, -yaw)
    mapping = lookup(cfg, x, labels, q, test_cmd)
    # The existing exact cache accepts a combined array with a training mask.
    # Never pass evaluation labels, even as a masked slice.
    bank = np.concatenate((train, test))
    nearest = cache(
        bank, np.concatenate((y, np.zeros_like(held))), np.arange(len(train))
    )[len(train) :]
    direct, log = train_gru(train, y, test, cfg, seed)
    log.update(elapsed_s=perf_counter() - start, cache_rows=len(train))
    predictions = dict(
        current=np.broadcast_to(y.mean(0), held.shape),
        hold=held,
        additive=additive,
        nearest=nearest,
        lookup=mapping,
        GRU=direct,
        update=update,
    )
    # Oracle motion rule with a constant anchor, an intentionally strong ablation.
    ablation = rotate(anchor.mean(0) - disp, -yaw)
    return np.stack([predictions[k] for k in cfg["strategies"]]), ablation, log
