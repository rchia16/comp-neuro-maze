"""Protocol 2.0. SI units, unwrapped positive-left yaw, fixed clocks."""

from dataclasses import dataclass
from math import cos, pi, sin, sqrt
from random import Random

import numpy as np
from shapely.geometry import LineString, Point, box, mapping

from flex_world import digest

DT = 0.02
BODY = 0.15
YAW = pi / 2
RAYS = np.deg2rad([90, 60, 30, 0, -30, -60, -90])


def wrap(a: float) -> float:
    return (a + pi) % (2 * pi) - pi


def arc(pose: tuple, u: float, speed: float, h: float) -> tuple:
    """Integrate one held command with a stable straight limit."""
    if not (-1 <= u <= 1 and speed >= 0 and h > 0):
        raise ValueError("Invalid command, speed or interval")
    x, y, a = pose
    half = u * YAW * h / 2
    d = speed * h * (sin(half) / half if half else 1)
    return x + d * cos(a + half), y + d * sin(a + half), a + 2 * half


def times(evidence: float | None, onset: float | None,
          gate: float | None) -> dict:
    return dict(
        latency_s=None if None in (onset, evidence) else onset - evidence,
        lead_s=None if None in (onset, gate) else gate - onset,
        pre_evidence=onset is not None and evidence is not None
        and onset < evidence,
        missing_evidence=evidence is None,
        non_crossing=gate is None,
    )


@dataclass
class Course:
    meta: dict
    line: LineString
    area: object
    straight: object
    commands: list


def course(seed: int, angle: int, level: int = 4,
           speed: float = 1., split: str = "development") -> Course:
    """Generate one or more signed bends. Angle argument in degrees."""
    if speed <= 0 or level not in range(1, 7):
        raise ValueError("Invalid speed or level")
    if split == "train" and abs(angle) not in (0, 45, 90):
        raise ValueError("Reserved angle")
    rng = Random(seed)
    width = rng.uniform(1.25, 1.55)
    distance = speed * DT
    approach = round(rng.uniform(1.1, 1.7) / distance)
    a = angle * pi / 180
    bends = [a]
    if level in (3, 6):
        bends.append(-a if level == 3 else -a / 2)
    commands = [0.] * approach
    radius = rng.uniform(1.45, 1.8) if level == 2 else 1.
    if speed > radius * YAW:
        raise ValueError("Infeasible turn radius")
    pose = (0., 0., 0.)
    points = [pose[:2]]
    for i, turn in enumerate(bends):
        if i:
            commands.extend([0.] * rng.randrange(35, 70))
        if turn:
            n = round(abs(turn) * radius / distance)
            if not n or abs(turn) > n * DT * YAW:
                raise ValueError("Unreachable turn")
            commands.extend([turn / (n * DT * YAW)] * n)
    commands.extend([0.] * round(1.7 / distance))
    if len(commands) > 600:
        raise ValueError("Deadline exceeded")
    for u in commands:
        pose = arc(pose, u, speed, DT)
        points.append(pose[:2])
    line = LineString(points)
    area = line.buffer(width / 2)
    straight = LineString([(0, 0), (15, 0)]).buffer(width / 2)
    offset = rng.uniform(-.25, .25) if level == 1 else 0
    if level == 5:
        side = rng.choice([-1, 1])
        x = approach * distance
        for sign in (side, -side):
            edge = sign * (.21 if sign == side else .45)
            obstacle = box(x, edge, x + rng.uniform(.15, .5), sign)
            area = area.difference(obstacle)
    if not line.is_simple or line.distance(area.boundary) <= BODY:
        raise ValueError("Unsafe reference")
    goal = pose[:2]
    def gate(x, y, heading):
        return [[x - s * sin(heading), y + s * cos(heading)]
                for s in (-width / 2, width / 2)]
    meta = dict(
        course_seed=seed, split=split, level=level, speed_m_s=speed,
        radius_m=radius if a else None, width_m=width,
        turn_angle_rad=a, turns_rad=bends, turn_id=seed if a else None,
        start_pose=[0, offset, 0], goal=goal, timeout_s=12,
        tangent_rad=pose[2], approach_m=approach * distance,
        gates=dict(entry=gate(0, 0, 0), turn=gate(approach * distance, 0, 0),
                   exit=gate(*pose)),
        polygons_before=mapping(area), polygons_after=mapping(area),
        family_group=f"level{level}-{abs(angle)}",
        fingerprint=digest([width, approach, list(map(abs, bends)), radius]),
        subtype=("novel_sequence" if len(bends) > 1 else
                 "heldout_angle" if abs(angle) in (30, 60, 120) else
                 "trained_angle" if angle else "straight"),
        collision_rule="stop", probe_id=None, physics_hz=100, control_hz=50,
        yaw_max_rad_s=YAW, body_radius=BODY, device_profile="joystick",
        thresholds=dict(evidence=.01, yaw_rad_s=.2, sustained_ticks=3),
    )
    return Course(meta, line, area, straight, commands)


def sense(area, pose: tuple, preview: float = 4.) -> list:
    """Pool seven unobstructed rays into left, front, right features."""
    origin = Point(pose[:2])
    boundary = area.boundary
    ranges = []
    for angle in RAYS + pose[2]:
        end = pose[0] + preview * cos(angle), pose[1] + preview * sin(angle)
        hit = LineString([pose[:2], end]).intersection(boundary)
        ranges.append(preview if hit.is_empty else origin.distance(hit))
    weights = (1/12, 1/12, 1/12, 1/4, 1/12, 1/12, 1/12)
    scaled = [w * r for w, r in zip(weights, ranges)]
    return [sum(scaled[:3]), scaled[3], sum(scaled[4:])]


def advance(world: Course, pose: tuple, u: float, speed: float) -> tuple:
    """Sweep two 10 ms chords inflated by an upper bound on arc sagitta."""
    m = world.meta
    x, y = m["goal"]
    a = m["tangent_rad"]
    clearance = float("inf")
    for i in (1, 2):
        q = arc(pose, u, speed, DT / 2)
        segment = LineString([pose[:2], q[:2]])
        margin = speed * abs(u) * YAW * (DT / 2)**2 / 8
        gap = segment.distance(world.area.boundary) - BODY - margin
        clearance = min(clearance, gap)
        if gap <= 0:
            return q, i, clearance, "contact"
        before = (pose[0] - x) * cos(a) + (pose[1] - y) * sin(a)
        after = (q[0] - x) * cos(a) + (q[1] - y) * sin(a)
        lateral = (q[1] - y) * cos(a) - (q[0] - x) * sin(a)
        if (before < -1e-9 and after >= -1e-9
                and abs(lateral) <= m["width_m"] / 2):
            return q, i, clearance, "exit"
        pose = q
    return pose, 2, clearance, None


def replay(world: Course, decide, paced: bool = False,
           preview: float = 4., assess: bool = True) -> tuple:
    """Only six causal features cross the policy boundary at tick start."""
    m = world.meta
    pose = tuple(m["start_pose"])
    motion = [0., 0., 0.]
    trace, events = [], []
    evidence = onset = crossing = first = remaining = None
    diff = streak = last = reversals = active = stopped = smooth = 0
    directional = 0
    direction_time = None
    sign = np.sign(m["turn_angle_rad"]).item()
    overshoot = progress = squared = 0.
    for tick in range(600):
        t = tick * DT
        features = sense(world.area, pose, preview)
        if assess and sign and (evidence is None or direction_time is None):
            ref = sense(world.straight, pose, preview)
            changed = max(abs(x-y) for x, y in zip(features, ref)) > .01
            diff = diff + 1 if changed else 0
            asymmetry = features[0]-features[2] - (ref[0]-ref[2])
            directional = directional + 1 if sign * asymmetry > .01 else 0
            if directional == 3 and direction_time is None:
                direction_time = t
            if diff == 3 and evidence is None:
                evidence = t
                events.append(["turn_evidence", t])
        obs = features + motion
        raw, forward, work = decide(obs, tick)
        enabled = forward or not paced
        u = max(-1., min(1., raw)) if enabled else 0.
        speed = m["speed_m_s"] if enabled else 0.
        smooth += (u - motion[1])**2
        motion = [float(enabled), u, 0.]
        direction = int(abs(u * YAW) >= .2) * (1 if u > 0 else -1)
        streak = streak + 1 if direction and last == direction else 1
        if direction and streak == 3:
            if first is None:
                first = [t - 2 * DT, direction]
            if direction == sign and onset is None:
                onset = t - 2 * DT
                remaining = m["approach_m"] - trace[-2]["station_m"]
                events.append(["turn_onset", onset])
        reversals += int(direction * last < 0)
        last = direction
        p = pose
        pose, steps, gap, end = advance(world, p, u, speed)
        dt = steps * DT / 2
        active += dt if enabled else 0
        stopped += 0 if enabled else dt
        if (sign and p[0] < m["approach_m"] <= pose[0] + 1e-10
                and crossing is None):
            if abs(pose[1]) <= m["width_m"] / 2:
                crossing = t + (.01 if arc(p, u, speed, .01)[0]
                                >= m["approach_m"] - 1e-10 else dt)
                events.append(["turn_start_crossing", crossing])
        station = world.line.project(Point(p[:2]))
        progress = min(progress + 2 * speed * dt, max(0., station))
        squared += Point(p[:2]).distance(world.line.interpolate(progress))**2
        overshoot = max(overshoot, sign * (pose[2] - m["tangent_rad"]))
        trace.append(dict(t=t, cue_index=tick, obs=obs, raw=raw, u=u,
                          yaw_rad_s=u * YAW, pose=p, end_pose=pose,
                          heading_rad=wrap(pose[2]), clearance_m=gap,
                          station_m=progress, contact=end == "contact",
                          forward=enabled, **work))
        if end:
            events.append(["exit_crossing" if end == "exit"
                           else "contact_start", t + dt])
            break
    duration = t + dt
    ok = end == "exit"
    error = wrap(pose[2] - m["tangent_rad"]) if ok else None
    events.append([end or "timeout", duration])
    return dict(
        outcome=int(ok), duration_s=duration, termination=end or "timeout",
        events=sorted(events, key=lambda item: item[1]), active_s=active,
        stopped_s=stopped, smoothness=smooth / 600, first_steering=first,
        wrong_way=bool(sign and first and first[1] != sign),
        false_turn=bool(not sign and first), reversals=reversals,
        clearance_m=min(r["clearance_m"] for r in trace),
        rms_m=sqrt(squared / len(trace)), heading_error_rad=error,
        absolute_error_rad=abs(error) if ok else None,
        overshoot_rad=overshoot if sign else None, remaining_m=remaining,
        censored_s=duration if sign and onset is None else None,
        evidence_s=evidence, direction_available_s=direction_time,
        onset_s=onset, crossing_s=crossing,
        decisions=len(trace), mac=sum(r.get("mac", 0) for r in trace),
        **times(evidence, onset, crossing),
    ), trace


def objective(row: dict, pressure: float, reference: int) -> float:
    """Five-point failure penalty dominates bounded resource savings."""
    if not 0 <= pressure <= 1 or reference <= 0:
        raise ValueError("Invalid pressure or reference")
    failed = 1 - row["outcome"]
    unused = 600 - row["decisions"]
    row["imputed_mac"] = failed * unused * reference
    cost = (row["mac"] + row["imputed_mac"]) / (600 * reference)
    return 5 * failed + pressure * min(cost, 4.)
