"""Run an independently restartable model × seed × pressure job."""

import argparse
import copy
import gzip
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
import torch
import numpy as np
from flex_world import fixture, digest
from flex_policy import Agent, Infeasible
from flex_episode import play


def restrictions(model, c):
    yield "R", {}
    for scope, ref in [("common", c["ref"]), ("within", c["native"][model])]:
        for fraction in c["fractions"]:
            cap = int(ref * fraction)
            role = (
                "H"
                if scope == "common" and cap == c["H"]
                else scope + str(fraction)
            )
            yield role, dict(cap=cap)
    if model.startswith(("A", "B", "C")):
        for k in c["steps"]:
            yield (
                "prior" if model.startswith("A") and not k else f"K{k}"
            ), dict(k=k)
    if model.startswith("C"):
        for label, kw in [
            ("limited", dict(bank=1)),
            ("bypass", dict(bank=0)),
            ("remove_relevant", dict(remove=0)),
            ("remove_unrelated", dict(remove=1)),
        ]:
            yield label, kw
    if model.startswith("recurrent"):
        yield "memory_off", dict(forget=True)
    if model.endswith("+"):
        yield "initial", dict(deliberate=0)


def jobs(c):
    return list(itertools.product(c["models"], c["seeds"], c["penalties"]))


def record(root, c):
    import fcntl

    source = digest(
        {p.name: p.read_text() for p in sorted(Path(".").glob("*.py"))}
    )
    study = digest([source, c])
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    with (root / ".manifest.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if json.loads(path.read_text())["study_hash"] != study:
                raise ValueError(
                    "Changed code or config. Use a fresh output path."
                )
        else:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True
            ).stdout.strip()
            tmp = root / "manifest.tmp"
            tmp.write_text(
                json.dumps(
                    dict(
                        config=c,
                        jobs=jobs(c),
                        study_hash=study,
                        source=source,
                        commit=commit,
                        python=sys.version,
                        torch=torch.__version__,
                        numpy=np.__version__,
                        command=sys.argv,
                    ),
                    indent=2,
                )
            )
            tmp.replace(path)
    return study


def update(agent, opt, world, seed, pressure, c, baseline):
    cost, logp, _, _ = play(agent, world, seed, pressure, c["ref"], {})
    opt.zero_grad()
    ((cost - baseline) * logp).backward()
    torch.nn.utils.clip_grad_norm_(agent.parameters(), 5.0)
    opt.step()
    return 0.9 * baseline + 0.1 * cost, cost


def train_world(i, c):
    group = i // 8
    key = i % 8
    if key == 0:
        return fixture(
            0, 1, 0, True, c["families"][group % len(c["families"])]
        )
    return fixture(
        key, (-1) ** group, (group // 2) % c["variants"] + c["offset"], True
    )


def design(c):
    for v in range(c["variants"]):
        for side in (1, -1):
            for k in range(1, 9):
                for ctrl in (True, False):
                    yield k, side, v, ctrl, fixture(
                        k,
                        side,
                        v + c["offset"],
                        ctrl,
                        "approach",
                        mode=c["mode"],
                    )


def dump(out, obj):
    out.write(json.dumps(obj, allow_nan=False) + "\n")


@torch.no_grad()
def evaluate(agent, c, info, folder):
    from flex_probes import diagnostics

    agent.eval().requires_grad_(False)
    (folder / "decoders.json").write_text(json.dumps(diagnostics(agent)))
    stage = info["stage"]
    with (
        gzip.open(folder / "trials.jsonl.gz", "wt") as out,
        gzip.open(folder / "trace.jsonl.gz", "wt") as traces,
    ):
        schedule = list(design(c))
        np.random.default_rng(info["seed"] + info["pct"]).shuffle(schedule)
        for ix, (k, side, v, ctrl, world) in enumerate(schedule):
            m = world[0]
            seed = (
                info["seed"] * 100000
                + 7000
                + 100 * v
                + 10 * (side + 1)
                + (7 if k == 8 else k)
            )
            for role, restriction in restrictions(agent.name, c):
                uid = f"{info['job']}-{info['exposure']}-{ix}-{role}"
                row = {
                    **info,
                    **{
                        key: m[key]
                        for key in (
                            "schema_version",
                            "probe_id",
                            "parent_id",
                            "pair_id",
                            "variant_id",
                            "family",
                            "subtype",
                        )
                    },
                    "episode_id": uid,
                    "presentation_order": ix,
                    "visit": stage,
                    "response_window_s": 12,
                    "first_exposure": True,
                    "attempt_id": 1,
                    "template": k,
                    "side": side,
                    "variant": v,
                    "phase": (
                        "acquisition"
                        if info["exposure"] < 16 * c["variants"]
                        else "first_exposure"
                    ),
                    "exposure_index": 1,
                    "resource_role": role,
                    "model_budget": restriction.get("cap"),
                    "human_load": None,
                    "task": "segment",
                    "timing_quality": "simulated",
                    "modality": "abstract",
                    "restriction": restriction,
                    "noise_seed": seed,
                    "manifest_hash": digest(m),
                }
                try:
                    _, _, result, trace = play(
                        agent, world, seed, 0, c["ref"], restriction
                    )
                except Infeasible:
                    dump(
                        out,
                        dict(
                            row, feasible=False, outcome=None, duration_s=None
                        ),
                    )
                    continue
                for key, start, end in [
                    ("pre", 0, 2),
                    ("post", 2, 6),
                    ("recovery", 6, 12),
                ]:
                    window = trace[start:end]
                    row[key + "_n"] = len(window)
                    row[key + "_mac"] = (
                        sum(x["mac"] for x in window) / len(window)
                        if window
                        else None
                    )
                dump(out, dict(row, **result, feasible=True))
                if role in ("R", "H") or c["all_traces"]:
                    dump(traces, dict(episode_id=uid, trace=trace))


def auxiliary(agent, c, info, folder):
    with gzip.open(folder / "transfer.jsonl.gz", "wt") as out:
        for family, mapping, swap in itertools.product(
            [c["families"][0], *c["holdout"]],
            ["original", "timbre", "remap"],
            [False, True],
        ):
            w = fixture(0, family=family, mapping=mapping)
            with torch.no_grad():
                _, _, row, _ = play(agent, w, 123, 0, c["ref"], {}, swap=swap)
            dump(
                out,
                dict(
                    info,
                    **row,
                    family=family,
                    mapping=mapping,
                    swapped=swap,
                    phase="transfer",
                ),
            )
        for side in (1, -1):
            with torch.no_grad():
                _, _, row, _ = play(
                    agent,
                    fixture(2, side, c["offset"]),
                    902,
                    0,
                    c["ref"],
                    {},
                    dynamic=True,
                )
            dump(
                out,
                dict(
                    info, **row, side=side, phase="dynamic", probe_id="FLEX2"
                ),
            )
        if info["stage"] == "late":
            copy_agent = copy.deepcopy(agent)
            opt = torch.optim.Adam(
                [p for p in copy_agent.parameters() if p.requires_grad],
                lr=c["lr"],
            )
            baseline = 6.0
            w = fixture(2, 1, c["offset"])
            for j in range(c["adapt"]):
                with torch.no_grad():
                    _, _, perf, _ = play(copy_agent, w, 90123, 0, c["ref"], {})
                dump(
                    out,
                    dict(
                        info, **perf, phase="recovery_check", exposure_index=j
                    ),
                )
                baseline, cost = update(
                    copy_agent,
                    opt,
                    w,
                    90000 + j,
                    info["pressure"],
                    c,
                    baseline,
                )
                dump(
                    out,
                    dict(
                        info,
                        phase="relearning",
                        exposure_index=j + 1,
                        cost=cost,
                    ),
                )


@torch.no_grad()
def component_swap(agent, job, c, info, tmp):
    """Paired causal sensitivity to retaining an early encoder or action head."""
    early = torch.load(
        job / f"p{c['early']:03}" / "state.pt", weights_only=True
    )["model"]
    with gzip.open(tmp / "components.jsonl.gz", "wt") as out:
        for label in ("early_head", "early_representation", "intact"):
            frozen = copy.deepcopy(agent).eval()
            if label != "intact":
                for key, param in frozen.named_parameters():
                    if key.startswith("read.") == (label == "early_head"):
                        param.copy_(early[key])
            for k, side, v, ctrl, world in design(c):
                if k != 2:
                    continue
                seed = (
                    info["seed"] * 100000
                    + 7000
                    + 100 * v
                    + 10 * (side + 1)
                    + k
                )
                _, _, result, _ = play(frozen, world, seed, 0, c["ref"], {})
                dump(
                    out,
                    dict(
                        info,
                        **result,
                        component=label,
                        pair_id=world[0]["pair_id"],
                        probe_id=world[0]["probe_id"],
                    ),
                )


def run(root, c, index, study):
    import fcntl

    name, seed, pressure = jobs(c)[index]
    job = root / f"job-{index:04}"
    job.mkdir(exist_ok=True)
    with (job / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (job / "done.json").exists():
            return
        start = time.monotonic()
        torch.manual_seed(seed)
        agent = Agent(name, c["pretrain"])
        opt = torch.optim.Adam(
            [p for p in agent.parameters() if p.requires_grad], lr=c["lr"]
        )
        prev = 0
        baseline = 6.0
        for pct in c["checkpoints"]:
            n = c["episodes"] * pct // 100
            stage = (
                "early"
                if pct == c["early"]
                else (
                    "late"
                    if pct == 100
                    else "acquisition" if not pct else f"p{pct}"
                )
            )
            info = dict(
                study_hash=study,
                job=index,
                model=name,
                seed=seed,
                pressure=pressure,
                stage=stage,
                exposure=n,
                pct=pct,
                split=c["split"],
            )
            folder = job / f"p{pct:03}"
            if folder.exists():
                state = torch.load(folder / "state.pt", weights_only=True)
                agent.load_state_dict(state["model"])
                opt.load_state_dict(state["optim"])
                baseline = state["baseline"]
            else:
                tmp = job / f".p{pct:03}"
                tmp.mkdir(exist_ok=True)
                with (tmp / "train.jsonl").open("w") as out:
                    for i in range(prev, n):
                        baseline, cost = update(
                            agent,
                            opt,
                            train_world(i, c),
                            seed * 100000 + i,
                            pressure,
                            c,
                            baseline,
                        )
                        dump(out, dict(episode=i, cost=cost))
                torch.save(
                    dict(
                        model=agent.state_dict(),
                        optim=opt.state_dict(),
                        baseline=baseline,
                        info=info,
                    ),
                    tmp / "state.pt",
                )
                evaluate(copy.deepcopy(agent), c, info, tmp)
                auxiliary(agent, c, info, tmp)
                if pct == 100:
                    component_swap(agent, job, c, info, tmp)
                tmp.rename(folder)
                print(
                    index, pct, round(time.monotonic() - start, 2), flush=True
                )
            prev = n
        tmp = job / "done.tmp"
        tmp.write_text(
            json.dumps(
                dict(
                    seconds=time.monotonic() - start,
                    host=platform.node(),
                    params=sum(p.numel() for p in agent.parameters()),
                    **info,
                )
            )
        )
        tmp.replace(job / "done.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/pilot.json")
    p.add_argument("--out", type=Path, default=Path("results/pilot"))
    p.add_argument("--index", type=int)
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    c = json.loads(Path(a.config).read_text())
    if (
        c["checkpoints"] != sorted(set(c["checkpoints"]))
        or c["checkpoints"][0] != 0
        or c["checkpoints"][-1] != 100
        or c["early"] * c["episodes"] // 100 < 16 * c["variants"]
        or c["episodes"] % 20
        or c["early"] not in c["checkpoints"]
        or c["early"] == 100
        or c["H"] not in [int(c["ref"] * f) for f in c["fractions"]]
    ):
        raise ValueError("Invalid exposure or cap")
    study = record(a.out, c)
    with (a.out / "fixtures.tmp.{}".format(os.getpid())).open("w") as stream:
        for k, side, v, ctrl, world in design(c):
            dump(
                stream,
                dict(
                    study_hash=study,
                    manifest_hash=digest(world[0]),
                    **world[0],
                ),
            )
    Path(stream.name).replace(a.out / "fixtures.jsonl")
    if a.plan:
        print(len(jobs(c)))
        return
    if c["split"] == "confirm" and (
        not (a.out / "approval.json").exists()
        or json.loads((a.out / "approval.json").read_text()).get(
            "validated_study"
        )
        != study
    ):
        raise SystemExit(
            "Confirmation locked pending independent pilot review. See docs/runbook.md."
        )
    if a.index is not None and not 0 <= a.index < len(jobs(c)):
        raise ValueError("invalid job")
    for i in range(len(jobs(c))) if a.index is None else [a.index]:
        run(a.out, c, i, study)
    if a.index is None:
        from analyse_flex import analyse

        analyse(a.out)


if __name__ == "__main__":
    main()
