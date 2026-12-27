"""Recover response strategies with unseen layouts and independent noise."""

import numpy as np

NAMES = ["current", "held", "geometry", "cache"]


def recovery(b, p, c, seed):
    rng = np.random.default_rng(seed)
    reports = []
    for sd in c["response_sd_m"]:
        for count in c["samples"]:

            def observations(split):
                features = []
                for parent in np.unique(b["parent"][split]):
                    ids = np.where(b["parent"] == parent)[0]
                    # Same item set across strategies, no cost or identity features.
                    selected = rng.choice(ids, (count,), replace=False)
                    responses = np.stack([p[name][selected] for name in NAMES])
                    responses += rng.normal(0, sd, responses.shape)
                    err = np.linalg.norm(responses - b["y"][selected], axis=2)
                    # Fixed public trial contrasts. Empty cells use zero and
                    # cannot differ between strategies in a block.
                    k = b["k"][selected]
                    features.append(
                        np.stack(
                            [
                                np.where(mask, err, 0).sum(1)
                                / max(1, mask.sum())
                                for mask in [
                                    k == 1,
                                    k == 2,
                                    np.isin(k, [3, 4, 5]),
                                    k == 6,
                                    k == 7,
                                    k > 0,
                                ]
                            ],
                            1,
                        )
                    )
                return np.array(features)

            centre = observations(
                np.isin(b["split"], ["validation", "fresh"])
            ).mean(0)
            obs = observations(
                ~np.isin(b["split"], ["train", "validation", "fresh"])
            )
            guess = np.linalg.norm(
                obs[:, :, None, :] - centre, axis=-1
            ).argmin(2)
            matrix = np.eye(4, dtype=int)[guess].sum(0)
            correct = guess == np.arange(4)
            sample = rng.integers(len(obs), size=(c["bootstrap"], len(obs)))
            ci = np.quantile(correct[sample].mean(1), [0.025, 0.975], axis=0)
            null = (rng.random((999, *guess.shape)).argsort(2) == guess).mean(
                (1, 2)
            )
            reports.append(
                dict(
                    names=NAMES,
                    sd=sd,
                    samples=count,
                    confusion=matrix.tolist(),
                    recall=correct.mean(0).tolist(),
                    interval=ci.tolist(),
                    chance=null.mean(),
                    permutation_p=(1 + int(sum(null >= correct.mean())))
                    / 1000,
                    guesses=guess.tolist(),
                    features=obs.tolist(),
                    centroids=centre.tolist(),
                )
            )
    return reports
