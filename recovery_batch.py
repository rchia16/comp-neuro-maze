"""Batch execution of the six native policies for the local recovery pilot.

Execute optional modules and refinements only on the rows that requested
and can afford them. A scalar equivalence test guards the original policy.
"""

from functools import lru_cache
import numpy as np
import torch
from flex_world import fixture, MOVES, scan, step, shortest
from flex_policy import Infeasible


def draw(logits, u):
    logp = logits.log_softmax(1)
    ix = (
        (logits.detach().softmax(1).cumsum(1) < u[:, None])
        .sum(1)
        .clamp_max(logits.size(1) - 1)
    )
    return ix, logp.gather(1, ix[:, None]).flatten()


def policy(a, x, prev, zprev, u, cap=None, limit=16, remove=None):
    if a.name not in ("A", "B", "C", "feedforward", "reactive", "recurrent"):
        raise ValueError(a.name)
    w = a.width
    base = (
        11 * w
        + dict(
            A=18 + 3 * w,
            B=18 + 6 * w,
            C=18 + 6 * w,
            feedforward=6 * w,
            reactive=0,
            recurrent=w * w,
        )[a.name]
    )
    if cap is None:
        cap = 100000
    if cap < base:
        raise Infeasible
    n = len(x)
    mac = torch.full((n,), base, dtype=torch.long)
    steps = torch.zeros_like(mac)
    routes = torch.zeros_like(mac)
    lp = torch.zeros(n)
    h = a.enc(x)
    if a.name == "recurrent":
        h = h + a.memory(prev)
    h = h.tanh()
    z = zprev
    if a.name == "feedforward":
        h = a.expand(a.spatial(h).tanh()).tanh()
    if a.pc:
        if a.name != "A":
            z = a.init_z(h).sigmoid()
        if a.name == "C" and base + 4 * w + 9 <= cap:
            mac += 4 * w
            idx, v = draw(a.router(h), u[:, 1])
            lp = lp + v
            for j, mod in enumerate(a.bank):
                if j == remove:
                    continue
                sel = (
                    ((idx & (1 << j)).bool() & (mac + 9 <= cap))
                    .nonzero()
                    .flatten()
                )
                if len(sel):
                    z = z.index_copy(
                        0, sel, (z[sel] + mod(x[sel, :3]).sigmoid()) * 0.5
                    )
                    mac[sel] += 9
                    routes[sel] += 1 << j
        sensory = x[:, :3] if a.name != "A" else x[:, :3] + 0.1 * h[:, :3]
        inputs = torch.cat((sensory, torch.ones_like(sensory)), 1)
        state = a.gen.initialise(z)
        ones = torch.ones(n, 1)
        if a.name == "A":
            for _ in range(min(limit, (cap - base) // 72)):
                err = a.gen.errors(state, inputs, zprev, ones)
                state = a.gen.refine(state, err, ones)
                steps += 1
                mac += 72
            z = state[0]
        else:
            active = torch.arange(n)
            hidden = state[1]
            for i in range(limit):
                active = active[mac[active] + 84 <= cap]
                if not len(active):
                    break
                go, v = draw(
                    a.stop(torch.cat([z[active], x[active, :3]], 1)),
                    u[active, 2 + i],
                )
                lp = lp.index_add(0, active, v)
                mac[active] += 12
                active = active[go.bool()]
                if not len(active):
                    break
                st = (z[active], hidden[active])
                err = a.gen.errors(
                    st, inputs[active], zprev[active], ones[active]
                )
                zz, hh = a.gen.refine(st, err, ones[active])
                z = z.index_copy(0, active, zz)
                hidden = hidden.index_copy(0, active, hh)
                steps[active] += 1
                mac[active] += 72
        h = (a.expand(z) + (0 if a.name == "A" else h)).tanh()
    act, act_lp = draw(a.read(h), u[:, 0])
    return act, act_lp, lp, h, z, mac, steps, routes


@lru_cache(None)
def layout(k, side, v, ctrl, version, family="L"):
    if version == "diversion":
        if k != 8:
            raise ValueError("Only FLEX8 supports the connected variant")
        return diversion(side, v, ctrl)
    if version == "legacy" or not k:
        return fixture(k, side, v, ctrl, family)
    return fixture(k, side, v, ctrl, family, pilot=True)


@lru_cache(None)
def tables(cells, goal, gates, start):
    positions = sorted(cells)
    ids = {p: i for i, p in enumerate(positions)}
    after = np.array(
        [[ids.get(step(p, d), ids[p]) for d in MOVES] for p in positions]
    )
    ranges = np.array([scan(cells, p) for p in positions])
    match = np.array([p in goal for p in positions])
    gate = np.zeros((len(ids), 5), int)
    if gates:
        g = (dict(gates)["old"][0], 0)
        for i, key in enumerate(["old", "new", "detour"], 1):
            p = dict(gates)[key]
            if p in cells:
                gate[ids[g], MOVES.index((p[0] - g[0], p[1]))] = i

    def pad(a):
        return np.pad(a, [(0, 128 - len(a))] + [(0, 0)] * (a.ndim - 1))

    return (
        ids[start],
        pad(after),
        pad(ranges),
        pad(match),
        pad(gate),
        pad(np.array(positions)),
    )


@lru_cache(None)
def lookups(keys):
    items = []
    for key in keys:
        m, b, c, g, gates = layout(*key)
        goals = tuple(tuple(p) for p in m.get("goal_cells", [g]))
        items.append(
            tables(
                c, goals, tuple(gates.items()), (-2, 0) if key[0] else (0, 0)
            )
        )
    return tuple(np.stack(col) for col in zip(*items))


def rollout(agent, keys, randomness, cap=None, limit=16, remove=None):
    """Each row gets 24 independent ticks of three noises and 22 uniforms."""
    unique = list(dict.fromkeys(keys))
    index = {k: i for i, k in enumerate(unique)}
    world = np.array([index[k] for k in keys])
    scripted = np.array([k[0] != 0 for k in keys])
    start, trans, rays, goal, gates, xy = lookups(tuple(unique))
    p = start[world].copy()
    n = len(keys)
    motion = np.zeros((n, 3))
    h = torch.zeros(n, agent.width)
    z = torch.full((n, 3), 0.5)
    score = torch.zeros(n)
    done = np.zeros(n, bool)
    # Per-trial totals. No simulator state enters the readout.
    totals = np.zeros((n, 14), int)
    actions = np.full((n, 24), -1, int)
    for tick in range(24):
        ids = np.where(~done)[0]
        if not len(ids):
            break
        w = world[ids]
        pos = p[ids]
        rand = randomness[ids, tick]
        obs = np.column_stack(
            [(rays[w, pos] + rand[:, :3]).clip(0, 1), motion[ids]]
        )
        act, alp, lp, h1, z1, mac, steps, route = policy(
            agent,
            torch.Tensor(obs),
            h[ids],
            z[ids],
            torch.from_numpy(rand[:, 3:]),
            cap,
            limit,
            remove,
        )
        h = h.index_copy(0, torch.from_numpy(ids), h1)
        z = z.index_copy(0, torch.from_numpy(ids), z1)
        a = act.numpy().copy()
        forced = scripted[ids] & (tick < 2)
        a[forced] = 0
        score = score.index_add(
            0, torch.from_numpy(ids), lp + alp * torch.from_numpy(~forced)
        )
        actions[ids, tick] = a
        nxt = trans[w, pos, a]
        moved = nxt != pos
        hit = (~moved) & (a != 4)
        onset = hit & (motion[ids, 2] == 0)
        motion[ids, :2] = xy[w, nxt] - xy[w, pos]
        motion[ids, 2] = hit
        choice = gates[w, pos, a]
        totals[ids, :10] += np.column_stack(
            [
                np.ones(len(ids), int),
                moved,
                onset,
                mac.numpy(),
                steps.numpy(),
                (route.numpy() & 1) > 0,
                (route.numpy() & 2) > 0,
                a == 3,
                a == 4,
                (a == 1) | (a == 2),
            ]
        )
        totals[ids, 10] = np.maximum(totals[ids, 10], mac.numpy())
        totals[ids, 11] = np.where(
            totals[ids, 11] == 0, choice, totals[ids, 11]
        )
        if 2 <= tick < 6:
            totals[ids, 12] += mac.numpy()
        totals[ids, 13] += steps.numpy() >= 2
        p[ids] = nxt
        done[ids] = goal[w, nxt]
    return done, totals, actions, score


def streams(seed, n):
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [rng.normal(0, 0.005, (n, 24, 3)), rng.random((n, 24, 22))], axis=2
    )


NAMES = ["reactive", "feedforward", "recurrent", "A", "B", "C"]


def paired_panel(version="mixed", repeats=8, templates=(2, 7, 8), seed=91221):
    """Same random streams across policies and stages. Pair controls and 7/8."""
    variants = range(4) if version == "mixed" else range(1)
    keys = []
    noise = []
    for k in templates:
        arms = [
            (k, s, v, ctrl, version)
            for ctrl in (True, False)
            for v in variants
            for s in (1, -1)
            for _ in range(repeats)
        ]
        keys.extend(arms)
        noise.append(
            np.tile(streams(seed + min(k, 7), len(arms) // 2), (2, 1, 1))
        )
    return keys, np.concatenate(noise)


def training_panel(batch):
    # 8 groups, each with four independent attempts and the same template.
    keys = []
    for j, k in enumerate([0, 1, 2, 3, 4, 5, 6, 7]):
        family = ("L", "S", "U")[batch % 3] if k == 0 else "L"
        keys.extend(
            [(k, (-1) ** (batch + j), batch // 2 % 4, True, "mixed", family)]
            * 4
        )
    return keys


def fit_step(agent, opt, seed, batch, pressure):
    keys = training_panel(batch)
    done, t, _, logp = rollout(
        agent, keys, streams([seed, batch, 511], len(keys))
    )
    cost = (
        5 * (~done)
        + (t[:, 0] + t[:, 1] + t[:, 2] + pressure * t[:, 3] / 1338) / 24
    )
    # Independent leave-one-out return baseline for each group.
    advantage = 4 / 3 * (cost - cost.reshape(-1, 4).mean(1).repeat(4))
    opt.zero_grad()
    (logp * torch.Tensor(advantage)).mean().backward()
    torch.nn.utils.clip_grad_norm_(agent.parameters(), 5)
    opt.step()
    return float(done.mean()), float(cost.mean())


def diversion(side, v, ctrl):
    from flex_world import path, shortest, scan, polygons

    meta, before, after, g, gates = layout(8, side, v, ctrl, "mixed")
    if ctrl:
        return meta, before, after, g, gates
    junction = gates["old"][0]
    after = after | path((junction + 2, 0), (junction + 2, 3 * side))
    lengths = {}
    for name, pos in gates.items():
        routes = [
            shortest(after, pos, tuple(goal), [(junction, 0)])
            for goal in meta["goal_cells"]
        ]
        lengths[name] = 1 + min(d for d in routes if d is not None)
    if lengths["new"] <= lengths["old"]:
        raise ValueError("false branch must be worse")
    if not np.array_equal(
        scan(after, (junction, 0)),
        scan(layout(8, side, v, False, "mixed")[2], (junction, 0)),
    ):
        raise ValueError("changed cue")
    m = dict(
        meta,
        polygons_after=polygons(after),
        subtype="longer",
        variant_id=meta["variant_id"] + "-diversion",
        scoring=dict(meta["scoring"], branch_steps=lengths, margin_m=0.5),
    )
    return m, before, after, g, gates
