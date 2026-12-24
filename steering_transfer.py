"""Frozen response heads and polygon transfer for Experiment 2."""

from math import atan2, cos, dist, pi, sin

import numpy as np
import torch
from shapely.affinity import rotate, translate
from shapely.geometry import LineString, Point, box, mapping
from shapely.ops import unary_union

from geometry import BASE, make_maze
from steering import BODY, course, sense, wrap


def library() -> dict:
    """Recreate the uniform-width library in its original generation order."""
    rng = np.random.default_rng(20261215)
    return {(s, i): make_maze(s, i, rng) for s in BASE for i in range(12)}


def segment(maze, side: int, changed: bool) -> tuple:
    """First straight leg expressed in local +x coordinates."""
    p, q = list(maze.line.coords)[:2]
    angle = atan2(q[1] - p[1], q[0] - p[0])
    parent = rotate(translate(maze.polygon, -p[0], -p[1]),
                    -angle, origin=(0, 0), use_radians=True)
    # Move one wall 5 cm beyond the previous centre. A 30 degree
    # sidestep out and back clears the new edge even at minimum width.
    edge = .05 * side
    obstacle = box(2, -side * maze.width, 2.75, edge)
    area = parent.difference(obstacle) if changed else parent
    path = LineString([(.35, 0), (1.1, 0), (1.75, .375 * side),
                       (3, .375 * side), (3.65, 0), (4.35, 0)])
    if path.distance(area.boundary) <= BODY:
        raise ValueError("Unsafe local segment")
    if changed and area.covers(LineString([(.35, 0), (4.35, 0)])):
        raise ValueError("Trivial shift")
    return parent, area, (.35, 0., 0.), (4.35, 0.)


def full_route(maze) -> tuple:
    p, q = list(maze.line.coords)[:2]
    a = atan2(q[1] - p[1], q[0] - p[0])
    start = (*maze.line.interpolate(.35).coords[0], a)
    goal = maze.line.interpolate(-.35).coords[0]
    return maze.polygon, maze.polygon, start, goal


def variant(maze, side: int, k: int, changed: bool) -> tuple:
    """Static local copies. Branch trials use a common approach and goal."""
    parent, _, start, goal = segment(maze, side, False)
    if k == 2:
        return segment(maze, side, changed)
    if k == 1:
        modified = parent.difference(
            box(2, .38, 2.75, 2).union(box(2, -2, 2.75, -.38)))
    elif k == 3:
        modified = parent.difference(box(2, -2*side, 2.12, .04*side))
    elif k == 4:
        modified = parent.difference(Point(2.3, 0).buffer(.12))
    elif k == 5:
        # Isolate a local bend in a copy of the first leg. Both paths
        # terminate at the same location with different approach headings.
        goal = (2.85, side * 1.5)
        approach = parent.intersection(box(0, -.4, 1.1, .4))
        old = LineString([(1.1, 0), (2.85, 0), goal])
        new = LineString([(1.1, 0), goal])
        parent = approach.union(old.buffer(.45))
        modified = approach.union(new.buffer(.45))
    elif k in (6, 7, 8):
        goal = (2.85, 0.)
        approach = parent.intersection(box(0, -.24, 1.1, .24))

        def branch(sign, steps):
            dx = .125 * steps
            y = sign * dx * 3**.5
            return LineString([(1.1, 0), (1.1+dx, y),
                               (2.85-dx, y), goal]).buffer(.24)

        old = branch(-side, 3)
        detour = branch(side, 4)
        parent = unary_union([approach, old, detour])
        if k == 6:
            modified = approach.union(detour)
        else:
            endpoint = goal if k == 7 else (1.95, 0)
            modified = parent.union(LineString([(1.1, 0), endpoint]).buffer(.24))
    else:
        raise ValueError("Expected FLEX1 through FLEX8")
    return parent, modified if changed else parent, start, goal


def navigate(agent, world: tuple, seed: int, limits: dict,
             side: int = 0, state=None, mode: str = "discrete",
             probe: int = 2) -> tuple:
    """One 0.5 s decision per step. Blocked translations leave pose intact."""
    parent, area, pose, goal = world
    local = bool(side)
    changed = parent is not area
    rng = np.random.default_rng(seed)
    motion = [0., 0., 0.]
    trace = []
    events = [["layout_change", 0.]] if changed else []
    first = correction = None
    choice = decision = previous = None
    switches = 0
    reached = False
    distance = contacts = streak = pauses = back = scans = 0
    if local:
        events.append(["probe_anchor", 0.])
    step = .25 if mode == "discrete" else .3
    for tick in range(24 if local else 360):
        t = tick / 2
        x, y, a = pose
        features = sense(area, pose)
        if changed and first is None:
            base = sense(parent, pose)
            if max(abs(i-j) for i, j in zip(features, base)) > .01:
                first = t
                events.append(["first_informative_observation", t])
        obs = features + motion
        action, _, state, work = agent.decide(
            obs, state, rng.random(22), **limits)
        move = (1, 0, 0, -1, 0)[action]
        yaw = (0, 1, -1, 0, 0)[action]
        q = x + step * move * cos(a), y + step * move * sin(a)
        hit = bool(move and LineString([(x, y), q]).distance(
            area.boundary) < BODY - 1e-9)
        if hit != bool(motion[2]):
            contacts += int(hit)
            events.append(["contact_start" if hit else "contact_end", t+.5])
        if hit:
            q = x, y
        distance += dist((x, y), q)
        pauses += action == 4
        scans += abs(yaw)
        back += int(move < 0 and not hit)
        if scans == 1 and yaw:
            events.append(["first_exploration", t])
        streak = streak + 1 if side * (q[1] - y) > .05 and q[0] > x else 0
        if changed and probe in (2, 3) and streak == 2 and correction is None:
            correction = t - .5
            events.append(["first_correction", correction])
        if probe >= 6:
            reached |= q[0] >= 1.1 - 1e-8
            if x < 1.4 <= q[0]:
                gate = ("new" if abs(q[1]) < .2 else
                        "old" if side*q[1] < 0 else "detour")
                switches += int(previous is not None and gate != previous)
                previous = gate
                if choice is None:
                    choice = gate
                    decision = t + .5
                    events.append(["route_commitment", decision])
        new = *q, wrap(a + yaw * pi / 6)
        trace.append(dict(t=t, pose=pose, end_pose=new, obs=obs,
                          action=action, contact=hit, h=state[0].tolist(),
                          **work))
        pose = new
        motion = [0 if hit else move, yaw, int(hit)]
        ok = dist(q, goal) <= .35
        if ok:
            break
    duration = len(trace) / 2
    end = "goal" if ok else "timeout"
    events.append([end, duration])
    return dict(
        outcome=int(ok), termination=end, duration_s=duration, events=events,
        decisions=len(trace), mac=sum(r["mac"] for r in trace),
        distance_m=distance, contacts=contacts, zero_distance=distance == 0,
        collision_rate=contacts / distance if distance else None,
        pauses=pauses, backtracking=back, scans=scans, evidence_s=first,
        latency_s=None if None in (first, correction) else correction-first,
        censored_s=(duration if changed and probe in (2, 3)
                    and correction is None else None),
        choice=choice, reached=reached if probe >= 6 else None,
        switches=switches, decision_s=(None if None in (decision, first)
                                      else decision-first),
        start_pose=world[2], goal=goal, step_m=step, turn_rad=pi/6,
        polygons_before=mapping(parent), polygons_after=mapping(area),
        timeout_s=12 if local else 180, tolerance=.35,
        collision_rule="reject and stay",
    ), trace, state


def stimuli(seed: int, n: int):
    """Balanced binary spatial questions on separate static views."""
    for i in range(n):
        side = 1 if i % 2 else -1
        w = course(seed + i // 2, side * (45 if i % 4 < 2 else 90))
        rng = np.random.default_rng(seed+i)
        width = (1.8 if i % 4 in (1, 2) else 1.2) + rng.uniform(-.1, .1)
        hall = box(-1, -width/2, 6, width/2)
        door = hall.difference(box(1, -side, 1.2, rng.uniform(.05, .15)*side))
        for name, area, label in [
            ("direction", w.area, side > 0),
            ("angle", w.area, i % 4 >= 2),
            ("width", hall, width > 1.5),
            ("opening", door, side > 0),
        ]:
            yield name, sense(area, (.6, 0., 0.)) + [0.] * 3, int(label)


def practice(agent) -> dict:
    """Fixed ridge readouts. Only practice examples enter the fit."""
    samples = {}
    rng = np.random.default_rng(783)
    for task, obs, y in stimuli(800000, 16):
        samples.setdefault(task, []).append((obs, y))
    # Independent control practice. Turn to the more open side at a wall.
    for i in range(40):
        left, front, right = rng.uniform(.1, 1, 3)
        y = 0 if front > .5 else (1 if left > right else 2)
        if max(left, front, right) < .4:
            y = 3
        samples.setdefault("maze", []).append(
            ([left, front, right, 0., 0., 0.], y))
    heads = {}
    for task, pairs in samples.items():
        hidden = []
        for obs, _ in pairs:
            _, _, state, _ = agent.decide(obs, None, rng.random(22))
            hidden.append(state[0])
        x = torch.stack(hidden)
        x = torch.cat([x, torch.ones(len(x), 1)], dim=1)
        y = torch.tensor([label for _, label in pairs])
        targets = torch.nn.functional.one_hot(y, 5).float()
        coef = torch.linalg.solve(x.T @ x + .01 * torch.eye(x.size(1)),
                                  x.T @ targets)
        heads[task] = dict(weight=8 * coef[:-1].T, bias=8 * coef[-1])
    return heads
