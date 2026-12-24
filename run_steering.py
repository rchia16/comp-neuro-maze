"""Local or single-worker Experiment 2 v2 development pilot."""

import argparse
import copy
import gzip
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiment2 import restrictions
from flex_policy import Agent, Infeasible, sample
from flex_probes import diagnostics
from flex_world import digest, fixture
from steering import course, objective, replay
from steering_checks import branch_check, validate_course
from steering_transfer import full_route, library, navigate, practice
from steering_transfer import stimuli, variant


class SteeringAgent(Agent):
    """Reserve seven weighted range terms before dense policy execution."""

    def decide(self, obs, state, u, cap=None, **kwargs):
        budget = None if cap is None else cap - 7
        action, lp, state, work = super().decide(
            obs, state, u, cap=budget, **kwargs)
        work["parts"]["preview"] = 7
        work["mac"] += 7
        return action, lp, state, work


def schedule(c: dict, seed: int) -> list:
    """Prescribe exposure independently of outcomes and resource pressure."""
    initial = [(1, 0), (2, 45), (2, -45), (3, 45),
               (4, 45), (4, -45), (4, 90), (4, -90)]
    later = [(5, 0), (6, 90), (5, 0), (6, -90),
             (3, -45), (4, 90), (4, -90), (1, 0)]
    n = c["episodes"]
    if n * c["early"] / 100 < len(initial):
        raise ValueError("Early assessment requires the initial turns block")
    plan = (initial + later * n)[:n]
    return [course(seed * 10000 + i, angle, level, split="train")
            for i, (level, angle) in enumerate(plan)]


def steer(agent, world, seed: int, limits: dict, paced=False, train=False):
    rng = np.random.default_rng(seed)
    state = None
    scores = []

    def decide(obs, tick):
        nonlocal state
        draws = rng.random(23)

        def keys(logits, uniform):
            return sample(logits[:3], uniform)

        def pace(logits, uniform):
            turn, lp = keys(logits, uniform)
            go, bit = sample(logits[3:], draws[22])
            return (turn, go), lp + bit

        action, lp, state, work = agent.decide(
            obs, state, draws, **limits,
            action_sampler=pace if paced else keys)
        scores.append(lp)
        key, go = action if paced else (action, 1)
        work.update(action=key, h=state[0].detach().tolist())
        return (0., 1., -1.)[key], bool(go), work

    row, trace = replay(world, decide, paced, assess=not train)
    return row, trace, torch.stack(scores).sum()


def save(path: Path, value) -> None:
    with path.open("x", encoding="utf8") as handle:
        json.dump(value, handle, allow_nan=False)


def evaluate(agent, c, info, folder, worlds, maps):
    """Reset each trial. Context comes exclusively from the unchanged parent."""
    frozen = copy.deepcopy(agent).eval().requires_grad_(False)
    save(folder / "grid_decoders.json", diagnostics(frozen))
    heads = practice(frozen)
    torch.save(heads, folder / "practice.pt")
    original = copy.deepcopy(frozen.read.state_dict())
    seed = info["seed"] + info["checkpoint"] * 1000
    index = c["checkpoints"].index(info["checkpoint"])
    rows = []
    contexts = {}
    panels = list(restrictions(agent.name, c))
    if c["smoke"]:
        panels = [(r, k) for r, k in panels if r in ("R", "H")]
    with gzip.open(folder / "traces.jsonl.gz", "xt") as log:
        def record(meta, result=None):
            row = dict(info, resource_role=role, model_budget=limits.get("cap"),
                       restriction=limits, **meta)
            row["variant_id"] = row.get("variant_id") or digest(meta)[:16]
            row["episode_id"] = digest(row)[:20]
            row["attempt_id"] = row["episode_id"] + "-1"
            if result is None:
                row.update(outcome=None, duration_s=None, reason="infeasible")
            else:
                metrics, trace = result[:2]
                peak = max(t["mac"] for t in trace)
                if peak > limits.get("cap", float("inf")):
                    raise RuntimeError("Cap exceeded")
                row.update(metrics, max_mac=peak,
                           mean_mac=metrics["mac"] / len(trace))
                log.write(json.dumps([row["episode_id"], trace]) + "\n")
            rows.append(row)

        for role, limits in panels:
            frozen.read.load_state_dict(original)
            for j, w in enumerate(worlds):
                meta = dict(w.meta, task="continuous", controller_id="auto_yaw",
                            device_profile="keys", adapter="native")
                try:
                    record(meta, steer(frozen, w, seed+j, limits))
                except Infeasible:
                    record(meta)
            for j, (kind, obs, y) in enumerate(stimuli(900000+100*index, 4)):
                frozen.read.load_state_dict(heads[kind])
                meta = dict(task="stationary", subtype=kind,
                            family_group=kind, controller_id="stationary_choice",
                            adapter="practice", variant_id=str(j))
                try:
                    def binary(logits, u):
                        return sample(logits[:2], u)
                    draw = np.random.default_rng(seed+j).random(22)
                    choice, _, state, work = frozen.decide(
                        obs, None, draw, action_sampler=binary, **limits)
                    result = dict(outcome=int(choice == y), duration_s=None,
                                  decisions=1, mac=work["mac"], choice=choice,
                                  target=y)
                    record(meta, (result, [dict(obs=obs, h=state[0].tolist(),
                                                **work)]))
                except Infeasible:
                    record(meta)
            frozen.read.load_state_dict(heads["maze"])
            for shape in ("M" if c["smoke"] else "LMWSU"):
                # Reserve four L/S/U parents each for early and late probes.
                full_visits = sorted({0, c["early"], 60, 100})
                if shape in "LSU":
                    if info["checkpoint"] not in full_visits:
                        continue
                    number = full_visits.index(info["checkpoint"])
                else:
                    number = index
                maze = maps[shape, number]
                meta = dict(task="maze", controller_id="maze_"+c["mode"],
                            family_group=maze.family, parent_id=maze.parent,
                            subtype="full_route", adapter="practice")
                try:
                    record(meta, navigate(frozen, full_route(maze), seed,
                                          limits, mode=c["mode"]))
                except Infeasible:
                    record(meta)
            mirror = 1 if info["seed"] % 2 else -1
            probes = [(2, "shift", "L", mirror), (2, "shift", "S", -mirror)]
            probes.extend((k, name, "U", mirror) for k, name in [
                (1, "narrow"), (3, "door"), (4, "obstacle"), (5, "bend"),
                (6, "closure"), (7, "short"), (8, "false")])
            for k, name, shape, side in probes:
                maze = maps[shape, 11-index]
                pair = f"{maze.parent}-{k}"
                base = variant(maze, side, k, False)
                meta = dict(task="maze", controller_id="maze_"+c["mode"],
                            parent_id=maze.parent, family_group=maze.family,
                            pair_id=pair, adapter="practice", side=side,
                            matched_probe=f"FLEX{k}", utility_verified=False)
                try:
                    exposure = navigate(frozen, base, seed+1, limits, side,
                                        mode=c["mode"], probe=k)
                    context = exposure[2]
                    contexts[role+pair] = dict(before=None, after=context)
                    record(dict(meta, subtype="exposure"), exposure)
                    recall = navigate(frozen, base, seed+2, limits, side,
                                      context, c["mode"], k)
                    record(dict(meta, subtype="recall"), recall)
                    verified = bool(info["checkpoint"] and
                                    exposure[0]["outcome"] and
                                    recall[0]["outcome"] and
                                    agent.kind in ("A", "B", "C", "recurrent")
                                    and not limits.get("forget"))
                    for changed in (False, True):
                        world = variant(maze, side, k, changed)
                        test = navigate(frozen, world, seed+3, limits, side,
                                        context, c["mode"], k)
                        record(dict(meta, probe_id=f"FLEX{k if changed else 0}",
                                    subtype=name if changed else "unchanged",
                                    familiar=verified, prior_exposures=1), test)
                except Infeasible:
                    for probe in (0, k):
                        record(dict(meta, probe_id=f"FLEX{probe}",
                                    subtype=name if probe else "unchanged"))
    torch.save(contexts, folder / "contexts.pt")
    save(folder / "trials.json", rows)


def run(c: dict, root: Path, model: str, seed: int, penalty: float,
        resume: bool = False) -> None:
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if c["input_mode"] != "abstract" or c["protocol_version"] != "2.0":
        raise ValueError("Matched audio is pending. Only abstract v2 is valid")
    if c["training_arm"] not in ("continuous", "self_paced"):
        raise ValueError("Invalid training arm")
    if not 0 <= penalty <= 1 or not 0 <= seed < 10000:
        raise ValueError("Invalid pressure or seed")
    stages = c["checkpoints"]
    if (stages != sorted(set(stages)) or len(stages) > 8
            or stages[0] != 0 or stages[-1] != 100 or c["early"] not in stages):
        raise ValueError("Expected acquisition, early and late checkpoints")
    if model not in c["native"] or c["mode"] not in ("smooth", "discrete"):
        raise ValueError("Unknown model or controller")
    plan = schedule(c, seed)
    tests = {str(p): [course(1000000 + 100*p + j, angle, speed=speed)
                      for speed in c["speeds"]
                      for j, angle in enumerate(c["angles"])]
             for p in c["checkpoints"]}
    split = dict(training=[w.meta for w in plan],
                 evaluation={p: [w.meta for w in ws] for p, ws in tests.items()})
    training = {w.meta["fingerprint"] for w in plan}
    if any(w.meta["fingerprint"] in training for ws in tests.values()
           for w in ws):
        raise ValueError("Training and assessment overlap")
    sources = {p.name: digest(p.read_text(encoding="utf8"))
               for p in Path(".").glob("*.py")}
    study = digest([sources, c, split, model, seed, penalty])
    info = dict(schema_version="2.0", protocol_version="2.0",
                scorer_version="2.0-dev", study_hash=study,
                model=model, seed=seed, penalty=penalty, input_mode="abstract",
                training_arm=c["training_arm"], split_hash=digest(split),
                phase="transfer", exposure_index=0, human_load=None,
                timing_quality="simulated", probe_id=None, parent_id=None,
                variant_id=None, pair_id=None, prior_exposures=0, level=None,
                turn_id=None, turn_angle_rad=None, speed_m_s=None,
                width_m=None, radius_m=None, scan_period_s=None,
                preview_m=4, reliability_id="clean", delay_s=0,
                units="m", axes="+x forward, +y left", course_seed=None,
                physics_hz=None, control_hz=None, yaw_max_rad_s=None,
                device_profile=None, guidance=False, goal_cue=False)
    maps = library()
    root.mkdir(parents=True, exist_ok=resume)
    manifest = root / "manifest.json"
    if resume:
        if json.loads(manifest.read_text())["study_hash"] != study:
            raise ValueError("Code or plan changed")
    else:
        checks = {w.meta["fingerprint"]: validate_course(w)
                  for w in plan + [w for ws in tests.values() for w in ws]}
        branches = [branch_check(maps["U", 11-i], 1 if seed % 2 else -1)
                    for i in range(len(stages))]
        save(root / "validation.json", dict(courses=checks, branches=branches))
        save(manifest, dict(info, config=c, sources=sources, command=sys.argv,
                            commit=subprocess.check_output(
                                ["git", "rev-parse", "HEAD"], text=True).strip(),
                            python=sys.version, torch=torch.__version__,
                            numpy=np.__version__, processor=platform.processor(),
                            threads=1, parameters_unit="dense MAC"))
        save(root / "plan.json", split)
        save(root / "fixtures.json", [fixture(k)[0] | {"schema_version": "2.0",
             "protocol_version": "2.0", "controller_id": "grid_proxy"}
             for k in range(9)])
    agent = SteeringAgent(model, c["pretrain"])
    opt = torch.optim.Adam(agent.parameters(), lr=c["lr"])
    baseline = 5.
    history = []
    paced = c["training_arm"] == "self_paced"
    for p in c["checkpoints"]:
        folder = root / f"cp{p:03}"
        checkpoint = folder / "state.pt"
        if (folder / "complete.json").exists():
            state = torch.load(checkpoint, weights_only=True)
            agent.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            baseline, history = state["baseline"], state["history"]
            continue
        if folder.exists():
            folder.rename(root / f"incomplete-{p}-{time.time_ns()}")
        folder.mkdir()
        with gzip.open(folder / "training.jsonl.gz", "xt") as log:
            for i in range(len(history), round(len(plan)*p/100)):
                row, trace, score = steer(agent, plan[i], seed+i, {}, paced, True)
                cost = objective(row, penalty, c["ref"])
                opt.zero_grad()
                ((cost-baseline)*score).backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 5)
                opt.step()
                baseline = .9*baseline + .1*cost
                history.append(dict(
                    row, cost=cost, episode=i, level=plan[i].meta["level"],
                    controller_id="paced_yaw" if paced else "auto_yaw",
                    task="continuous", training_arm=c["training_arm"],
                    scheduled_ticks=600, updates=1, gamma=0,
                    parameters_updated=sum(x.numel() for x in agent.parameters()
                                           if x.grad is not None)))
                log.write(json.dumps([i, trace])+"\n")
        save(folder / "history.json", history)
        torch.save(dict(model=agent.state_dict(), optimizer=opt.state_dict(),
                        baseline=baseline, history=history), checkpoint)
        stage = {0: "acquisition", c["early"]: "early", 100: "late"}.get(p, str(p))
        with torch.no_grad():
            evaluate(agent, c, dict(info, checkpoint=p, stage=stage,
                     dose=len(history), phase="transfer" if p else "acquisition"),
                     folder, tests[str(p)], maps)
        elapsed = time.perf_counter()-start
        save(folder / "complete.json", dict(elapsed_s=elapsed))
        print(folder, round(elapsed, 2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/steering.json"))
    parser.add_argument("--model", default="reactive")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--penalty", type=float, default=.01)
    parser.add_argument("--arm", choices=["continuous", "self_paced"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    c = json.loads(args.config.read_text())
    native = json.loads(Path("config/campaign.json").read_text())["native"]
    c["native"] = {key: v+7 for key, v in native.items()}
    c["smoke"] = args.smoke
    if args.arm:
        c["training_arm"] = args.arm
    if args.smoke:
        c.update(episodes=12, checkpoints=[0, 67, 100], early=67,
                 angles=[0, 45, -45, 90, -90, 60])
    run(c, args.out, args.model, args.seed, args.penalty, args.resume)
    if not (args.out / "analysis" / "summary.json").exists():
        from analyse_steering import analyse
        analyse(args.out)


if __name__ == "__main__":
    main()
