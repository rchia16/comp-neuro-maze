"""Sequential representation probes on existing maze polygons and revisits.

Replay observations include noisy odometry, first-hit geometry and missing
mixed sensor channels. Only the simulator/scorer sees true geometry.
All learned local models use the same downstream occupancy-map update.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pandas as pd
import torch
from shapely.geometry import Point, Polygon
from shapely.affinity import rotate, translate

from geometry import raycast
from observations import encode, inverse
from spatial_belief import initial_belief
from spatial_data import CAP, DEFAULT_DATA, load_replays
from spatial_map import SpatialMap, wrap
from train import restore, seed_all


def relative_pose(poses):
    delta = poses[:, :2] - poses[0, :2]
    theta = poses[0, 2]
    rot = np.array([[np.cos(theta), -np.sin(theta)],
                    [np.sin(theta), np.cos(theta)]])
    return np.column_stack([delta @ rot, wrap(poses[:, 2] - theta)])


def replay_probe(rows, polygon, seed, noise=.05, missing=.2,
                 movement_noise=.025, mapping='mixed_log', revisit=True):
    """Create a reversible traversal; noise is independent of true labels."""
    poses = rows[['x_m', 'y_m', 'heading_rad']].to_numpy()
    if revisit:
        reverse = poses[::-1].copy()
        reverse[:, 2] = wrap(reverse[:, 2] + np.pi)
        poses = np.vstack([poses, reverse])
    truth = relative_pose(poses)
    maze = SimpleNamespace(polygon=polygon)
    ranges = np.stack([raycast(maze, p[:2], p[2], cap=CAP)[0]
                       for p in poses])
    movement = np.zeros_like(poses)
    for i in range(1, len(poses)):
        theta = poses[i - 1, 2]
        delta = poses[i, :2] - poses[i - 1, :2]
        movement[i] = [delta @ [np.cos(theta), np.sin(theta)],
                       delta @ [-np.sin(theta), np.cos(theta)],
                       wrap(poses[i, 2] - theta)]
    rng = np.random.default_rng(seed)
    motion = movement + rng.normal(0, movement_noise, movement.shape)
    motion[0] = 0
    features = encode(ranges, CAP, mapping)
    features += rng.normal(0, noise, features.shape)
    mask = rng.random(features.shape) >= missing
    features *= mask
    x = np.column_stack([features, mask,
                         motion / np.array([CAP, CAP, np.pi])])
    return x.astype(np.float32), ranges, truth, motion, poses[0]


def map_metrics(spatial, polygon, origin):
    """Offline map quality near the corridor; unknown cells are explicit."""
    local = translate(polygon, -origin[0], -origin[1])
    local = rotate(local, -origin[2], origin=(0, 0), use_radians=True)
    region = local.buffer(2 * spatial.resolution)
    xmin, ymin, xmax, ymax = region.bounds
    low = spatial.cell([xmin, ymin]).clip(0, spatial.size - 1)
    high = spatial.cell([xmax, ymax]).clip(0, spatial.size - 1)
    free_tp = free_union = wall_tp = wall_union = known = total = 0
    for i in range(low[0], high[0] + 1):
        for j in range(low[1], high[1] + 1):
            point = Point(spatial.point([i, j]))
            if not region.covers(point):
                continue
            total += 1
            free = local.covers(point)
            observed = spatial.visits[i, j] > 0
            known += int(observed)
            pred_free = observed and spatial.logodds[i, j] < -.2
            pred_wall = observed and spatial.logodds[i, j] > .2
            free_tp += int(free and pred_free)
            free_union += int(free or pred_free)
            wall_tp += int(not free and pred_wall)
            wall_union += int(not free or pred_wall)
    return {'free_iou': free_tp / max(1, free_union),
            'wall_iou': wall_tp / max(1, wall_union),
            'coverage': known / max(1, total)}


def evaluate_episode(model, x, truth, pose, motion, spatial, seed,
                     mapping='mixed_log'):
    state = initial_belief(1, 'cpu')
    rng = torch.Generator().manual_seed(seed)
    output = []
    with torch.no_grad():
        for i, row in enumerate(x):
            start = time.perf_counter_ns()
            if model is None:
                # Mapping-known analytic baseline, with no map or pose
                # oracle. Missing mixed channels are zero-filled.
                ranges = inverse(row[:3], CAP, mapping)
                macs = 9  # Fixed inverse linear mix; log transform extra.
                steps = 0
            else:
                result = model.infer(torch.from_numpy(row[None]), state, rng)
                state = result['belief']
                ranges = result['ranges'][0].numpy() * CAP
                macs, _, steps, *_ = result['cost'][0].tolist()
            spatial.propagate(motion[i], ranges)
            remembered = spatial.predict_scan()
            spatial.update(ranges, confidence=max(.2, row[3:6].mean()))
            known = np.isfinite(remembered)
            error = (np.abs(remembered[known] - truth[i, known]).mean()
                     if known.any() else np.nan)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            output.append({'frame': i, 'range_mae_m': np.abs(
                ranges - truth[i]).mean(), 'remembered_mae_m': error,
                'remembered_fraction': known.mean(), 'pose_error_m':
                np.linalg.norm(spatial.pose[:2] - pose[i, :2]),
                'heading_error_rad': abs(wrap(spatial.pose[2] - pose[i, 2])),
                'pose_x_m': spatial.pose[0], 'pose_y_m': spatial.pose[1],
                'truth_x_m': pose[i, 0], 'truth_y_m': pose[i, 1],
                'local_macs': macs, 'iterations': steps,
                'latency_ms': elapsed, 'map_reads': spatial.map_reads,
                'map_writes': spatial.map_writes,
                'pose_updates': spatial.pose_updates})
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--data', default=DEFAULT_DATA, type=Path)
    parser.add_argument('--split', default='validation')
    parser.add_argument('--limit', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--particles', type=int, default=1)
    parser.add_argument('--noise', type=float, default=.05)
    parser.add_argument('--missing', type=float, default=.2)
    parser.add_argument('--movement-noise', type=float, default=.025)
    parser.add_argument('--mapping', default='mixed_log')
    args = parser.parse_args()
    seed_all(args.seed)
    model = restore(args.run)[0] if args.run else None
    data = load_replays(args.data)
    layouts = {r['maze_id']: Polygon(r['polygon']) for r in json.loads(
        (args.data / 'mazes.json').read_text())}
    chunks = data.indices(args.split)
    # Keep matched episode draws across mechanisms.
    rng = np.random.default_rng(args.seed + 111)
    selection = rng.choice(len(chunks), min(len(chunks), args.limit), False)
    args.out.mkdir(parents=True, exist_ok=False)
    summaries = []
    for i in selection:
        rows = data.rows.iloc[chunks[i]]
        first = rows.iloc[0]
        polygon = layouts[first.maze_id]
        # Same parent/replay noise across siblings, not across unrelated
        # parents; Python's hash is intentionally avoided.
        key = sum((k + 1) * ord(c) for k, c in enumerate(
            first.parent + first.episode_id.rsplit('_', 1)[-1]))
        x, ranges, pose, motion, origin = replay_probe(
            rows, polygon, args.seed + key, args.noise, args.missing,
            args.movement_noise, args.mapping)
        spatial = SpatialMap(particles=args.particles, seed=args.seed)
        frame = evaluate_episode(model, x, ranges, pose, motion, spatial,
                                 args.seed, args.mapping)
        frame.to_csv(args.out / (first.episode_id + '.csv'), index=False)
        np.savez_compressed(args.out / (first.episode_id + '_map.npz'),
                            logodds=spatial.logodds, visits=spatial.visits,
                            resolution=spatial.resolution)
        metrics = frame.mean(numeric_only=True).to_dict()
        for field in ('map_reads', 'map_writes', 'pose_updates'):
            metrics[field] = int(frame[field].iloc[-1])
        metrics['total_local_macs'] = int(frame.local_macs.sum())
        summaries.append(dict(episode=first.episode_id, parent=first.parent,
                              **map_metrics(spatial, polygon, origin),
                              **metrics))
    result = pd.DataFrame(summaries)
    result.to_csv(args.out / 'summary.csv', index=False)
    (args.out / 'config.json').write_text(json.dumps(vars(args), default=str,
                                                      indent=2))
    print(result.to_string(index=False))


if __name__ == '__main__':
    main()
