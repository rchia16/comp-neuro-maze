"""Independent closed-loop grid-maze sandbox with goals and route choices.

Training teachers and offline scoring may use the environment map. Agents
receive only noisy local observations, measured body motion, and a goal
in the starting reference frame. The original polygon replays are kept
unchanged; this grid benchmark is a separate, exploratory extension.
"""
import argparse
from collections import deque
import heapq
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from model_direct import DirectPolicy
from observations import encode, inverse
from spatial_belief import initial_belief
from spatial_data import CAP
from spatial_map import SpatialMap
from train import restore, seed_all

DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
FORWARD, LEFT, RIGHT = range(3)


def add(point, direction):
    return tuple(a + b for a, b in zip(point, direction))


def segment(a, b):
    """Integer axis-aligned path including both ends."""
    if a[0] != b[0] and a[1] != b[1]:
        raise ValueError('Grid paths must be axis aligned')
    return {(x, y) for x in range(min(a[0], b[0]), max(a[0], b[0]) + 1)
            for y in range(min(a[1], b[1]), max(a[1], b[1]) + 1)}


def layout(seed, split):
    """Independent topology/length variants; no overlap of parent seeds."""
    offsets = {'train': 0, 'validation': 10000, 'test_parent': 20000,
               'test_family': 30000}
    rng = np.random.default_rng(seed + offsets[split])
    a, b, c = map(int, rng.integers(4, 8, size=3))
    start = (0, 0)
    junction = (a, 0)
    top = (a, b)
    goal1 = (a + c, b)
    goal2 = (a, -b)
    paths = [(start, junction), (junction, top), (top, goal1),
             (junction, goal2)]
    # Optional alternate path around an obstacle. Test-family maps add a
    # second detour and branch not seen in policy training.
    if seed % 2 == 0 or split == 'test_family':
        corner = (a + c, 0)
        paths += [(junction, corner), (corner, goal1)]
    if split == 'test_family':
        far = (a + c, -b)
        paths += [(goal2, far), (far, (a + c, 0))]
        goal2 = far
    free = set().union(*(segment(p, q) for p, q in paths))
    return free, (goal1, goal2)


def shortest_path(free, start, goal):
    """Teacher/scorer only; never called with true map by learned agents."""
    queue = deque([start])
    parent = {start: None}
    while queue:
        point = queue.popleft()
        if point == goal:
            path = []
            while point is not None:
                path.append(point)
                point = parent[point]
            return path[::-1]
        for direction in DIRECTIONS:
            nxt = add(point, direction)
            if nxt in free and nxt not in parent:
                parent[nxt] = point
                queue.append(nxt)
    return []


def turn_action(heading, desired):
    change = (desired - heading) % 4
    return FORWARD if change == 0 else (RIGHT if change == 3 else LEFT)


class World:
    """Simulator owns truth. The agent is never handed a World instance."""
    def __init__(self, seed, split, noise=.03, motion_noise=.01,
                 mapping='mixed_log'):
        self.free, self.goals = layout(seed, split)
        self.position = (0, 0)
        self.heading = 0
        self.goal_index = 0
        self.movement = np.zeros(3)
        self.rng = np.random.default_rng(seed + 50000)
        self.noise = noise
        self.motion_noise = motion_noise
        self.mapping = mapping

    @property
    def goal(self):
        return self.goals[self.goal_index]

    def observe(self):
        ranges = []
        for relative in (1, 0, -1):
            direction = DIRECTIONS[(self.heading + relative) % 4]
            point = self.position
            distance = .5
            while add(point, direction) in self.free and distance < CAP:
                point = add(point, direction)
                distance += 1
            ranges.append(min(CAP, distance))
        signal = encode(np.asarray(ranges), CAP, self.mapping)
        signal += self.rng.normal(0, self.noise, 3)
        movement = self.movement.copy()
        if np.any(movement):
            movement += self.rng.normal(0, self.motion_noise, 3)
        x = np.concatenate([signal, np.ones(3),
                            movement / [CAP, CAP, np.pi]])
        return x.astype(np.float32), np.asarray(self.goal, dtype=float)

    def step(self, action):
        self.movement[:] = 0
        collision = False
        if action == FORWARD:
            nxt = add(self.position, DIRECTIONS[self.heading])
            if nxt in self.free:
                self.position = nxt
                self.movement[0] = 1
            else:
                collision = True
        elif action in (LEFT, RIGHT):
            turn = 1 if action == LEFT else -1
            self.heading = (self.heading + turn) % 4
            self.movement[2] = turn * np.pi / 2
        else:
            raise ValueError('Unknown action')
        return collision, self.position == self.goal

    def teacher(self):
        path = shortest_path(self.free, self.position, self.goal)
        if len(path) < 2:
            raise ValueError('Teacher needs a nonterminal state')
        direction = tuple(b - a for a, b in zip(path[0], path[1]))
        return turn_action(self.heading, DIRECTIONS.index(direction))


def policy_input(x, goal):
    return np.concatenate([x, goal / CAP, [1.]]).astype(np.float32)


def demonstrations(count, seed):
    """Both direct policies get exactly the same training trajectories."""
    episodes = []
    for i in range(count):
        world = World(seed * 100 + i, 'train')
        xs, ys = [], []
        for _ in range(200):
            x, goal = world.observe()
            action = world.teacher()
            xs.append(policy_input(x, goal))
            ys.append(action)
            _, reached = world.step(action)
            if reached:
                if world.goal_index == 1:
                    break
                world.goal_index = 1
        episodes.append((torch.tensor(np.asarray(xs)), torch.tensor(ys)))
    return episodes


def fit_policy(out, recurrent=False, seed=0, count=32, epochs=12,
               hidden=32):
    seed_all(seed)
    model = DirectPolicy(hidden, recurrent)
    examples = demonstrations(count, seed)
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    rng = np.random.default_rng(seed)
    history = []
    start = time.perf_counter()
    for epoch in range(epochs):
        errors = []
        for idx in rng.permutation(len(examples)):
            x, y = examples[idx]
            opt.zero_grad(set_to_none=True)
            if recurrent:
                state = None
                outputs = []
                for row in x:
                    logits, state = model(row[None], state)
                    outputs.append(logits)
                logits = torch.cat(outputs)
            else:
                logits, _ = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            errors.append(float(loss.detach()))
        history.append({'epoch': epoch, 'loss': np.mean(errors)})
    out.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), out / 'policy.pt')
    pd.DataFrame(history).to_csv(out / 'learning.csv', index=False)
    macs = policy_macs(model)
    meta = {'recurrent': recurrent, 'seed': seed, 'hidden': hidden,
            'episodes': count, 'epochs': epochs,
            'examples': sum(len(x) for x, _ in examples) * epochs,
            'optimizer_updates': count * epochs,
            'forward_macs': macs * sum(len(x) for x, _ in examples) * epochs,
            'seconds': time.perf_counter() - start,
            'training_split': 'train', 'supervision': 'oracle imitation'}
    (out / 'policy.json').write_text(json.dumps(meta, indent=2))
    return model


def policy_macs(model):
    h = model.hidden
    return (3 * h * (12 + h) + h * 3 if model.recurrent else 12 * h + h * 3)


def grid_plan(spatial, goal):
    """A* on the agent's own occupancy belief. Unknown space costs more."""
    start = tuple(spatial.cell(spatial.pose[:2]))
    target = tuple(spatial.cell(goal))
    if not (spatial.valid(np.asarray(target))
            and spatial.valid(np.asarray(start))):
        return [], 0
    def heuristic(cell):
        return sum(abs(a - b) for a, b in zip(cell, target))
    queue = [(heuristic(start), 0., start)]
    costs = {start: 0.}
    parent = {start: None}
    expanded = 0
    while queue:
        _, g, cell = heapq.heappop(queue)
        if g > costs[cell]:
            continue
        expanded += 1
        if cell == target:
            path = []
            while cell is not None:
                path.append(cell)
                cell = parent[cell]
            return path[::-1], expanded
        for direction in DIRECTIONS:
            nxt = add(cell, direction)
            if not spatial.valid(np.asarray(nxt)):
                continue
            spatial.map_reads += 2
            odds = spatial.logodds[nxt]
            if odds > .5:
                continue
            cost = g + (1. if spatial.visits[nxt] else 2.)
            if cost < costs.get(nxt, np.inf):
                costs[nxt] = cost
                parent[nxt] = cell
                heapq.heappush(queue, (cost + heuristic(nxt), cost, nxt))
    return [], expanded


class MapAgent:
    def __init__(self, model=None, seed=0, particles=1, mapping='mixed_log'):
        self.model = model
        self.state = initial_belief(1, 'cpu')
        self.map = SpatialMap(resolution=1., particles=particles, seed=seed)
        self.rng = torch.Generator().manual_seed(seed)
        self.mapping = mapping
        self.previous_action = None

    def act(self, x, goal):
        motion = x[6:9] * [CAP, CAP, np.pi]
        if self.model is None:
            ranges = inverse(x[:3], CAP, self.mapping)
            macs, steps = 9, 0
        else:
            with torch.no_grad():
                result = self.model.infer(torch.from_numpy(x[None]),
                                          self.state, self.rng)
            self.state = result['belief']
            ranges = result['ranges'][0].numpy() * CAP
            macs, _, steps, *_ = result['cost'][0].tolist()
        self.map.propagate(motion, ranges)
        self.map.update(ranges)
        heading = int(round(self.map.pose[2] / (np.pi / 2))) % 4
        # Failed measured forward movement supplies collision evidence.
        # No simulator collision flag is passed to this agent.
        if self.previous_action == FORWARD and abs(motion[0]) < .3:
            cell = add(tuple(self.map.cell(self.map.pose[:2])),
                       DIRECTIONS[heading])
            if self.map.valid(np.asarray(cell)):
                self.map.add(cell, 5.)
        path, expanded = grid_plan(self.map, goal)
        if len(path) >= 2:
            direction = tuple(b - a for a, b in zip(path[0], path[1]))
            action = turn_action(heading, DIRECTIONS.index(direction))
        else:
            # No known route: acquire another observation by turning.
            action = LEFT
        self.previous_action = action
        return action, {'macs': macs, 'iterations': steps,
                        'planner_nodes': expanded,
                        'map_reads': self.map.map_reads,
                        'map_writes': self.map.map_writes,
                        'pose_updates': self.map.pose_updates}


class PolicyAgent:
    def __init__(self, model):
        self.model = model
        self.state = None

    def act(self, x, goal):
        with torch.no_grad():
            logits, self.state = self.model(torch.from_numpy(
                policy_input(x, goal)[None]), self.state)
        return int(logits.argmax()), {'macs': policy_macs(self.model),
                                     'iterations': 0, 'planner_nodes': 0,
                                     'map_reads': 0, 'map_writes': 0,
                                     'pose_updates': 0}


def episode(agent, world, max_steps=160, oracle=False):
    """Score externally; goal relocation preserves the agent's memory."""
    records = []
    start = world.position
    optimal = len(shortest_path(world.free, start, world.goal)) - 1
    phase_start = 0
    moved = 0
    for step in range(max_steps):
        x, goal = world.observe()
        before = time.perf_counter_ns()
        if oracle:
            action = world.teacher()
            cost = {'macs': 0, 'iterations': 0, 'planner_nodes': 0,
                    'map_reads': 0, 'map_writes': 0, 'pose_updates': 0}
        else:
            action, cost = agent.act(x, goal)
        latency = (time.perf_counter_ns() - before) / 1e6
        collision, reached = world.step(action)
        moved += int(action == FORWARD and not collision)
        records.append(dict(step=step, goal=world.goal_index, action=action,
                            x=world.position[0], y=world.position[1],
                            collision=int(collision), reached=int(reached),
                            phase_steps=step - phase_start + 1,
                            path_length_m=moved, optimal_m=optimal,
                            latency_ms=latency, **cost))
        if reached:
            if world.goal_index == 1:
                break
            world.goal_index = 1
            phase_start = step + 1
            moved = 0
            optimal = len(shortest_path(world.free, world.position,
                                        world.goal)) - 1
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run', type=Path)
    group.add_argument('--policy', type=Path)
    group.add_argument('--train-policy', choices=['reactive', 'recurrent'])
    group.add_argument('--bayesian', action='store_true')
    group.add_argument('--oracle', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--split', choices=['validation', 'test_parent',
                                            'test_family'],
                        default='validation')
    parser.add_argument('--episodes', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--max-steps', type=int, default=160)
    parser.add_argument('--particles', type=int, default=24)
    parser.add_argument('--noise', type=float, default=.03)
    parser.add_argument('--motion-noise', type=float, default=.01)
    args = parser.parse_args()
    seed_all(args.seed)
    if args.train_policy:
        fit_policy(args.out, args.train_policy == 'recurrent', args.seed,
                   args.episodes, args.epochs)
        return
    model = restore(args.run)[0] if args.run else None
    policy = None
    if args.policy:
        meta = json.loads((args.policy / 'policy.json').read_text())
        policy = DirectPolicy(meta['hidden'], meta['recurrent'])
        policy.load_state_dict(torch.load(args.policy / 'policy.pt',
                                          weights_only=True))
        policy.eval()
    args.out.mkdir(parents=True, exist_ok=False)
    summaries = []
    for i in range(args.episodes):
        seed = args.seed * 100 + i
        world = World(seed, args.split, args.noise, args.motion_noise)
        if policy is not None:
            agent = PolicyAgent(policy)
        else:
            particles = args.particles if args.bayesian else 1
            agent = MapAgent(model, seed, particles)
        frame = episode(agent, world, args.max_steps, args.oracle)
        frame.to_csv(args.out / f'episode_{i:03d}.csv', index=False)
        for goal, part in frame.groupby('goal'):
            last = part.iloc[-1]
            summaries.append(dict(episode=i, goal=goal,
                                  success=int(last.reached),
                                  collisions=part.collision.sum(),
                                  steps=len(part),
                                  path_length_m=last.path_length_m,
                                  optimal_m=last.optimal_m,
                                  route_efficiency=(last.optimal_m / max(
                                      last.path_length_m, 1) if last.reached
                                      else 0.),
                                  local_macs=part.macs.sum(),
                                  planner_nodes=part.planner_nodes.sum(),
                                  latency_ms=part.latency_ms.mean(),
                                  attempted=1))
        if frame.goal.max() == 0:
            summaries.append(dict(episode=i, goal=1, success=0,
                                  attempted=0))
    result = pd.DataFrame(summaries)
    result.to_csv(args.out / 'summary.csv', index=False)
    (args.out / 'config.json').write_text(json.dumps(vars(args), default=str,
                                                      indent=2))
    print(result.to_string(index=False))


if __name__ == '__main__':
    main()
