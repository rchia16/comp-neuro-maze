"""Reproduce the original classifier and isolate trial-count effects."""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from analyse_flex import recover
from flex_policy import Agent
from recovery_batch import rollout, paired_panel


def legacy_streams(key, seed):
    k, side, variant, _, _ = key
    rng = np.random.default_rng(
        seed * 100000 + 7000 + 100 * variant + 10 * (side + 1) + min(k, 7)
    )
    return np.stack(
        [np.r_[rng.normal(0, 0.005, 3), rng.random(22)] for _ in range(24)]
    )


@torch.no_grad()
def audit(root, dest):
    torch.set_num_threads(1)
    orig = pd.read_csv(root / "analysis" / "predictions.csv")
    reported = json.loads(
        (root / "analysis" / "model_recovery.json").read_text()
    )
    assert recover(orig) == reported
    rows = []
    for job in sorted(root.glob("job-*")):
        for stage, ck in [("early", "p040"), ("late", "p100")]:
            saved = torch.load(job / ck / "state.pt", weights_only=True)
            name = saved["info"]["model"]
            seed = saved["info"]["seed"]
            agent = Agent(name, 0)
            agent.load_state_dict(saved["model"])
            for mode, reps in [
                ("original", 1),
                ("resampled", 32),
                ("common_schedule", 32),
            ]:
                keys, u = paired_panel(
                    "legacy",
                    reps,
                    seed=(
                        701 if mode == "common_schedule" else 701 + seed * 100
                    ),
                )
                if mode == "original":
                    u = np.stack([legacy_streams(key, seed) for key in keys])
                for role, cap in [("R", None), ("H", 334)]:
                    done, t, actions, _ = rollout(agent, keys, u, cap)
                    for i in range(0, len(keys), 2 * reps):
                        k, s, v, ctrl, _ = keys[i]
                        rows.append(
                            dict(
                                model=name,
                                seed=seed,
                                pressure=0.01,
                                stage=stage,
                                resource_role=role,
                                template=k,
                                probe_id=f"FLEX{0 if ctrl else k}",
                                p=done[i : i + 2 * reps].mean(),
                                n=2 * reps,
                                version=mode,
                            )
                        )
    df = pd.DataFrame(rows)
    index = ["seed", "model", "stage", "resource_role", "template", "probe_id"]
    truth = orig.set_index(index).p.sort_index()
    replay = df[df.version == "original"].set_index(index).p.sort_index()
    pd.testing.assert_series_equal(truth, replay, check_exact=True)
    dest.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest / "original_replay.csv", index=False)
    for mode, g in df.groupby("version"):
        results = recover(g)
        print(
            mode,
            "unique correct",
            sum(x["unique_correct"] for x in results),
            "ties",
            sum(len(x["predicted"]) > 1 for x in results),
            "extreme",
            g[g.template == 2].p.isin([0, 1]).sum(),
        )
        print(g.groupby(["template", "probe_id"]).p.mean())
        (dest / (mode + "_recovery.json")).write_text(
            json.dumps(results, indent=2)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.original, args.out)
