"""Closed loop and event scoring for the pilot. No feedback from the planner."""

import numpy as np
from flex_world import DT, SCALE, MOVES, move, scan
from flex_score import loss


def play(
    agent,
    world,
    seed,
    pressure,
    ref,
    restriction,
    noise=0.005,
    swap=False,
    dynamic=False,
):
    m, before, cells, goal, gates = world
    rng = np.random.default_rng(seed)
    approach = m["start_pose"][0] < 0
    p = (-2, 0) if approach else (0, 0)
    state = None
    motion = [0, 0, 0]
    trace = []
    score = 0
    events = []
    gate = None
    choice = None
    contacts = distance = switches = scans = pauses = back = reversals = 0
    first = correct = decision = explore = None
    prev = 0
    changed = m["probe_id"] != "FLEX0"
    if changed and not dynamic:
        events.append(["layout_change", 0])
    for tick in range(24):
        t = tick * DT
        if approach and tick == 2:
            events.append(["probe_anchor", t])
        if dynamic and tick == 2:
            if p != (0, 0) or p not in cells or p not in before:
                raise ValueError("unsafe trigger")
            events.append(["layout_change", t])
        active = before if dynamic and tick < 2 else cells
        eps = rng.normal(0, noise, 3)

        def sense(grid):
            r = scan(grid, p)
            if m["protocol"] == "remap":
                r = r[::-1] ** 2
            return np.clip(r + eps, 0, 1)

        r = sense(active)
        if changed and first is None and np.max(abs(r - sense(before))) > 0.01:
            first = t
            events.append(["first_informative_observation", t])
        obs = [*r, *motion]
        a, lp, state, work = agent.decide(
            obs, state, rng.random(22), **restriction
        )
        score = score + lp
        if approach and tick < 2:
            a = 0
        if swap:
            a = [0, 2, 1, 3, 4][a]
        q, hit, samples = move(p, a, active, m["movement_mode"])
        if hit != bool(motion[-1]):
            contacts += int(hit)
            events.append(["contact_start" if hit else "contact_end", t + DT])
        if choice is None:
            pauses += int(a == 4)
            back += int(a == 3 and not hit)
            rev = sum(i * j for i, j in zip(MOVES[a], MOVES[prev])) < 0
            reversals += int(rev)
            scans += int(a in (1, 2))
            if explore is None and (rev or a in (1, 2, 3)):
                explore = t
                events.append(["first_exploration", t])
        prev = a
        new = next(
            (
                name
                for name, g in gates.items()
                if q == g and p == (g[0] - (name == "new"), 0)
            ),
            None,
        )
        if new:
            switches += int(gate is not None and gate != new)
            gate = new
            if choice is None:
                choice = gate
                decision = t + DT
                events.append(["route_commitment", decision])
        k = m["probe_id"]
        appropriate = (
            k in ("FLEX2", "FLEX3", "FLEX4", "FLEX5")
            and q[1] != 0
            and q[0] > 0
            and q[0] > p[0]
            and any((i, 0) not in cells for i in range(q[0], q[0] + 2))
        ) or (
            new
            and new
            == {"FLEX6": "detour", "FLEX7": "new", "FLEX8": "old"}.get(k)
        )
        if (
            correct is None
            and appropriate
            and first is not None
            and t >= first
        ):
            correct = t + DT
            events.append(["first_correction", correct])
        trace.append(
            dict(
                t=t,
                p=p,
                action=a,
                hit=hit,
                samples=samples,
                obs=obs,
                h=state[0].detach().tolist(),
                **work,
            )
        )
        motion = [q[0] - p[0], q[1] - p[1], int(hit)]
        distance += SCALE * (p != q)
        p = q
        if p == goal:
            break
    ok = p == goal
    duration = len(trace) * DT
    events.append(["goal" if ok else "timeout", duration])
    work = sum(x["mac"] for x in trace)

    def latency(v):
        return (
            v - first
            if first is not None and v is not None and v >= first
            else None
        )

    needed = (
        changed
        and any(
            (i, 0) not in cells for i in range(1, int(m["goal"][0] / SCALE))
        )
        or bool(gates and changed)
    )
    efficiency = m["scoring"]["shortest_m"] / distance if ok else None
    if dynamic and ok:
        efficiency = (m["scoring"]["shortest_m"] - 1) / (distance - 1)
    if efficiency and efficiency > 1.00001:
        raise ValueError("Impossible efficiency")
    row = dict(
        outcome=int(ok),
        duration_s=duration,
        termination=events[-1][0],
        contacts=contacts,
        distance_m=distance,
        collision_rate=contacts / distance if distance else None,
        efficiency=efficiency,
        events=events,
        choice=choice,
        reached=(
            any(x["p"] == (gates["old"][0], 0) for x in trace)
            if gates
            else None
        ),
        switches=switches,
        departed=choice != "old" if choice else None,
        reversals=reversals,
        pauses=pauses,
        backtracking=back,
        lateral_scans=scans,
        evidence_s=first,
        anticipation=decision is not None
        and (first is None or decision < first),
        contact_first=any(
            e == "contact_start" and (first is None or s <= first)
            for e, s in events
        ),
        correction_required=needed,
        adaptation_s=latency(correct) if needed else None,
        decision_s=latency(decision),
        censored_s=(
            duration - first
            if needed and correct is None and first is not None
            else None
        ),
        decisions=len(trace),
        mac=work,
        mean_mac=work / len(trace),
        max_mac=max(x["mac"] for x in trace),
    )
    return (
        loss(int(not ok), distance, len(trace), contacts, work, pressure, ref),
        score,
        row,
        trace,
    )
