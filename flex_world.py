"""Discrete pilot fixtures. World x forward, y left. Scoring never enters policy."""

from collections import deque
from functools import lru_cache
import hashlib, json
import numpy as np

MOVES = ((1, 0), (0, 1), (0, -1), (-1, 0), (0, 0))
DT = 0.5
SCALE = 0.5
FAMILIES = {
    "L": [(0, 0), (5, 0), (5, 3)],
    "M": [(0, 0), (0, 4), (2, 4), (2, 2), (4, 2), (4, 4), (6, 4), (6, 0)],
    "W": [
        (0, 0),
        (0, -4),
        (2, -4),
        (2, -2),
        (4, -2),
        (4, -4),
        (6, -4),
        (6, 0),
    ],
    "S": [(0, 0), (4, 0), (4, 3), (8, 3)],
    "U": [(0, 0), (0, 3), (5, 3), (5, 0)],
}


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def step(p, d):
    return p[0] + d[0], p[1] + d[1]


def path(*vertices):
    cells = set()
    for (x, y), (u, v) in zip(vertices, vertices[1:]):
        cells.update(
            (i, j)
            for i in range(min(x, u), max(x, u) + 1)
            for j in range(min(y, v), max(y, v) + 1)
        )
    return cells


def shortest(cells, start, goal, blocked=()):
    q = deque([(start, 0)])
    seen = set(blocked)
    while q:
        p, n = q.popleft()
        if p in seen or p not in cells:
            continue
        if p == goal:
            return n
        seen.add(p)
        q.extend((step(p, d), n + 1) for d in MOVES[:4])
    return None


def rays(rows):
    """AudioMaze RayTrace rows in metres at +90, 0 and -90 degrees."""
    indexed = {r["azimuth_deg"]: r["range_m"] for r in rows}
    return np.array(
        [
            min(4.0, 4.0 if indexed[a] is None else indexed[a]) / 4
            for a in (90, 0, -90)
        ]
    )


@lru_cache(maxsize=50000)
def scan(cells, p):
    rows = []
    for a, d in zip((90, 0, -90), MOVES[1::-1] + (MOVES[2],)):
        q = p
        n = 0
        while step(q, d) in cells and n < 8:
            q = step(q, d)
            n += 1
        rows.append(dict(azimuth_deg=a, range_m=(n + 0.5) * SCALE))
    return rays(rows)


def polygons(cells):
    return [
        [
            [SCALE * (x + i), SCALE * (y + j)]
            for i, j in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
        ]
        for x, y in sorted(cells)
    ]


def fixture(
    k,
    side=1,
    variant=0,
    control=False,
    family="L",
    mapping="original",
    mode="discrete",
    pilot=False,
):
    if side not in (-1, 1) or k not in range(9):
        raise ValueError("invalid fixture")
    g = 3 + variant % 2
    end = 9 + variant // 2
    if pilot:
        # Mixed difficulty at the original clock and movement limits.
        g = (1 + 2 * variant) if k >= 6 else (2 + variant)
        end = (5 + 2 * variant) if k >= 6 else (6 + 2 * variant)
    goal = (end, 0)
    base = path((0, -1), (end, 1))
    changed = set(base)
    gates = {}
    subtype = [
        "unchanged",
        "narrow",
        "shift",
        "door",
        "obstacle",
        "bend",
        "closure",
        "short",
        "false",
    ][k]
    if k == 1:
        if variant % 2:
            changed |= path((g, -2), (g + 2, 2))
            subtype = "wide"
        else:
            changed -= {(x, y) for x in range(g, g + 3) for y in (-1, 1)}
    if k == 2:
        changed -= path((g + 1, -1), (g + 2, 0))
    if k == 3:
        kind = variant % 4
        subtype = ["introduce", "compress", "expand", "displace"][kind]
        if kind:
            base -= {(g + 1, -1)}
        if kind in (2, 3):
            base.discard((g + 1, 1))
        changed -= {
            (g + 1, y)
            for y in (-1, 0, 1)
            if y not in [(0,), (1,), (-1, 0, 1), (1,)][kind]
        }
    if k == 4:
        changed.remove((g + 1, 0))
    if k == 5:
        # Staircase diagonal versus a conventional right-angle approach.
        goal = (end, 3)
        base = path((0, 0), (end, 0), goal)
        changed = path(
            (0, 0),
            (g, 0),
            (g, 1),
            (g + 1, 1),
            (g + 1, 2),
            (g + 2, 2),
            (g + 2, 3),
            goal,
        )
    if k >= 6:
        approach = path((0, 0), (g, 0))
        old = path((g, 0), (g, -2), (end, -2), goal)
        alt = path((g, 0), (g, 3), (end, 3), goal)
        base = approach | old | alt
        gates = {"old": (g, -1), "detour": (g, 1), "new": (g + 1, 0)}
        changed = set(base)
        if k == 6:
            changed.remove((g, -1))
        else:
            changed |= path((g, 0), (end if k == 7 else end - 2, 0))
    if k == 0:
        vertices = FAMILIES[family]
        base = changed = path(*vertices)
        goal = vertices[-1]
    if k:
        base = base | {(-2, 0), (-1, 0)}
        changed = changed | {(-2, 0), (-1, 0)}

    def mirror(p):
        return (p[0], p[1] * side)

    before = frozenset(map(mirror, base))
    after = frozenset(map(mirror, changed))
    goal = mirror(goal)
    gates = {key: mirror(v) for key, v in gates.items()}
    goals = (
        [(end, 0), (end, -2 * side), (end, 3 * side)]
        if pilot and k >= 6
        else [goal]
    )

    def remaining(grid, p, blocked):
        ds = [shortest(grid, p, d, blocked) for d in goals]
        return min((d for d in ds if d is not None), default=None)

    lengths = {}
    for key, p in gates.items():
        if p in after:
            n = remaining(after, p, [(g, 0)])
            lengths[key] = None if n is None else n + 1
    if k == 6:
        assert "old" not in lengths and lengths["detour"] > 0
    if k == 7:
        assert lengths["new"] + 2 <= lengths["old"]
    if k == 8:
        assert lengths["new"] is None and lengths["old"] < lengths["detour"]
    cells = before if control else after
    start = (-2, 0) if k else (0, 0)
    n = remaining(cells, start, [])
    assert n is not None and n <= 24
    pair = f"{family}-{k}-{side}-{variant}-{mapping}"
    meta = dict(
        schema_version="1.0",
        family=family,
        parent_id=f"{family}-{g}-{end}-{side}-{min(k,6)}",
        pair_id=pair,
        variant_id=pair + str(control),
        probe_id=f"FLEX{0 if control else k}",
        subtype="unchanged" if control else subtype,
        units="m",
        axes="x forward,y left,positive left",
        origin=[0, 0],
        start_pose=[start[0] * SCALE, 0, 0],
        body_radius=0.15,
        goal=[x * SCALE for x in goal],
        tolerance=0.05,
        polygons_before=polygons(before),
        polygons_after=polygons(cells),
        trigger="static",
        choice_gates={key: [z * SCALE for z in v] for key, v in gates.items()},
        movement_mode=mode,
        step_m=SCALE,
        dt_s=DT,
        timeout_s=12,
        collision_rule="reject and stay",
        renderer="abstract-v1",
        protocol=mapping,
        range_m=4,
        guidance=False,
        goal_cue=False,
        contact_feedback=True,
        spatialisation=None,
        scan_timing="each decision",
        gain=1,
        scoring=dict(
            shortest_m=n * SCALE,
            branch_steps=(
                {
                    key: remaining(before, p, [(g, 0)]) + 1
                    for key, p in gates.items()
                    if p in before
                }
                if control
                else lengths
            ),
            anchor_s=1 if k else None,
            margin_m=1,
            threshold=0.01,
        ),
    )
    if pilot:
        meta["goal_cells"] = goals
        meta["finish"] = "any listed cell, grid indices × step_m"
    return meta, before, cells, goal, gates


def move(p, a, cells, mode):
    q = step(p, MOVES[a])
    if q not in cells:
        return p, True, [p]
    if mode not in ("smooth", "discrete"):
        raise ValueError(mode)
    count = 5 if mode == "smooth" else 1
    return (
        q,
        False,
        [
            [p[i] + (q[i] - p[i]) * t / count for i in range(2)]
            for t in range(1, count + 1)
        ],
    )
