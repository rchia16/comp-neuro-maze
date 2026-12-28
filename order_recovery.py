"""Classification from observable judgements on ordered, matched stimuli."""

import numpy as np
from scipy.special import ndtr


def simulate(pred, cfg, rng, sigma):
    noisy = pred + rng.normal(0, sigma, pred.shape)
    lapses = rng.random(pred.shape[:-1]) < cfg["lapse"]
    noisy[lapses] = rng.uniform(-2, 2, (lapses.sum(), 2))
    return noisy


def scores(obs, templates, cfg, binary, sigma):
    """Panel by generator by stimulus by candidate. Lower is better."""
    if binary:
        p = cfg["lapse"] / 2 + (1 - cfg["lapse"]) * ndtr(templates[..., 1] / sigma)
        loss = -np.log(np.where(obs[:, :, None, :, 1] > 0, p[:, None], 1 - p[:, None]))
    else:
        loss = ((obs[:, :, None] - templates[:, None]) ** 2).sum(-1)
    return loss.transpose(0, 1, 3, 2)


def decide(loss):
    ties = np.isclose(loss, loss.min(-1, keepdims=True), rtol=0, atol=1e-10).sum(-1) > 1
    return np.where(ties, loss.shape[-1], loss.argmin(-1))


def evaluate(loss, ids, cfg, rng):
    """Whole panels are independent conditional on fitted banks. No trial pooling."""
    d = loss[:, ids][:, :, ids]
    pred = decide(d)
    n, k = pred.shape
    matrix = np.eye(k + 1, dtype=int)[pred].sum(0)
    hit = pred == np.arange(k)
    rate = hit.mean(0)
    z = 1.95996398454
    lower = (
        rate
        + z * z / (2 * n)
        - z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
    ) / (1 + z * z / n)
    b = cfg["permutations"]
    shuffle = rng.random((b, n, k)).argsort(2)
    null = (pred[None] == shuffle).sum((1, 2))
    p = float((1 + (null >= hit.sum()).sum()) / (1 + b))
    per_fit = hit.reshape(-1, cfg["groups"], k).mean(1)
    passed = (
        np.all(per_fit >= cfg["min_recall"])
        and np.all(lower > cfg["min_lower"])
        and p < cfg["alpha"]
    )
    return dict(
        names=[cfg["strategies"][i] for i in ids],
        counts=matrix.tolist(),
        recall=rate.tolist(),
        wilson_lower=lower.tolist(),
        per_fit=per_fit.tolist(),
        p=p,
        passed=bool(passed),
    )


def report(arrays, cfg, seed):
    rng = np.random.default_rng(seed)
    families = {
        "seven": list(range(7)),
        "nearest": [3, 6],
        "lookup": [4, 6],
        "GRU": [5, 6],
        "additive": [2, 6],
    }
    reference = arrays["templates"]
    out = {}
    for label, count, sigma in (
        ("primary", 24, cfg["noise_m"]),
        ("half", 12, cfg["noise_m"]),
        ("stress", 24, cfg["stress_m"]),
    ):
        obs = arrays["stress" if label == "stress" else "responses"]
        for binary in (False, True):
            loss = scores(obs, reference, cfg, binary, sigma)[:, :, :count].mean(2)
            out[label + ("_side" if binary else "_xy")] = {
                name: evaluate(loss, ids, cfg, rng) for name, ids in families.items()
            }
    return out
