"""Independent reconstruction from response files, no model or scorer imports."""

import json
import hashlib
from pathlib import Path
import sys
import numpy as np
from scipy.special import log_ndtr


def audit(root, out):
    r = json.loads((out / "report.json").read_text())
    cfg = json.loads((Path(__file__).parent / "config/shared_order.json").read_text())
    motion = np.load(root / "motion.npz")["test_trace"]
    largest = 0.0
    checked = 0
    for mode in ("pcm", "rays"):
        file = out / (mode + ".npz")
        if hashlib.sha256(file.read_bytes()).hexdigest() != r[mode]["sha256"]:
            raise ValueError("Changed output")
        a = np.load(file)
        for i, seed in enumerate(cfg["panels"][r["panel"]]):
            p = slice(i * cfg["groups"], (i + 1) * cfg["groups"])
            layouts = np.load(root / f"{seed}.npz")["layout"][2 * cfg["train"] :, :2]
            pose = motion[a["assignment"].reshape(-1, 4)[p].ravel(), :, -1]
            h = pose[:, :, 2]
            c, s = np.cos(h), np.sin(h)
            dx, dy = np.moveaxis(layouts[:, None] - pose[:, :, :2], 2, 0)
            expected = np.stack([dx * c + dy * s, dy * c - dx * s], -1)
            np.testing.assert_allclose(
                a["truth"][p].reshape(expected.shape), expected, atol=1e-10
            )
            anchor = a["generators"][p, 1].reshape(expected.shape)
            x, y = np.moveaxis(anchor - pose[:, :, :2], 2, 0)
            updated = np.stack([x * c + y * s, y * c - x * s], -1)
            residual = abs(a["generators"][p, 6].reshape(expected.shape) - updated)
            largest = max(largest, float(residual.max()))
        for name, results in r[mode]["recovery"].items():
            stress = name.startswith("stress")
            sigma = cfg["stress_m" if stress else "noise_m"]
            obs = a["stress" if stress else "responses"]
            temp = a["templates"]
            n = 12 if name.startswith("half") else 24
            loss = np.empty((len(obs), 7, 7))
            for j in range(7):
                if name.endswith("side"):
                    sign = np.where(obs[:, :, :n, 1] > 0, 1, -1)
                    z = sign * temp[:, None, j, :n, 1] / sigma
                    lapse = cfg["lapse"]
                    cost = -np.logaddexp(
                        np.log(lapse / 2), np.log1p(-lapse) + log_ndtr(z)
                    )
                else:
                    cost = (
                        np.linalg.norm(obs[:, :, :n] - temp[:, None, j, :n], axis=-1)
                        ** 2
                    )
                loss[:, :, j] = cost.mean(2)
            for result in results.values():
                ids = [cfg["strategies"].index(k) for k in result["names"]]
                matrix = np.zeros_like(result["counts"])
                for sample in loss:
                    for row, g in enumerate(ids):
                        l = sample[g, ids]
                        ix = np.flatnonzero(l - l.min() <= 1e-10)
                        matrix[row, ix[0] if len(ix) == 1 else -1] += 1
                np.testing.assert_array_equal(matrix, result["counts"])
                checked += 1
    if largest > 1e-6:
        raise ValueError("Update mismatch")
    print(json.dumps(dict(matrices=checked, max_update_error_m=largest)))


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
