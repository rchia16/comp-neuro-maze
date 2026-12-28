"""Post hoc upper bound under frozen Gaussian assumptions. No extra fits."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr


def separation(root):
    cfg = json.loads((Path(__file__).parent / "config/shared_order.json").read_text())
    a = np.load(root / "pcm.npz")["generators"]
    left, right = [a[:, cfg["strategies"].index(k)] for k in ("lookup", "update")]
    error = np.linalg.norm(left - right, axis=-1)
    # For exact means, equiprobable classes and iid isotropic Gaussian
    # responses, the likelihood ratio projects onto the mean difference.
    accuracy = ndtr(np.linalg.norm(error, axis=1) / (2 * cfg["noise_m"]))
    print(
        json.dumps(
            dict(
                n_panels=len(a),
                trials=error.size,
                mean_m=error.mean(),
                mean_turn_m=error.reshape(-1, 6)[:, 2:].mean(),
                sign_disagreements=int(
                    ((left[..., 1] > 0) != (right[..., 1] > 0)).sum()
                ),
                ideal_no_lapse_mean=accuracy.mean(),
                ideal_no_lapse_max=accuracy.max(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    separation(Path(sys.argv[1]))
