#!/usr/bin/env python3
"""Create paired spatial replays with separate observations and targets."""
import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from geometry import BASE, WidthFeature, make_maze, raycast, replay
from geometry import with_width_feature
from observations import encode, inverse

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / 'data/synthetic/variable_width_v1'
CONDITIONS = ('uniform', 'narrowing', 'widening', 'doorway')

# First eight parents: full 2 x 2 x 2 design (width, door, end).
# Each remaining split has two complementary settings. This balances each
# factor marginally within each split, but does not cross all interactions
# in the two-parent validation and test-parent sets.
DESIGN = [(v % 2, (v // 2) % 2, (v // 4) % 2) for v in range(8)]
DESIGN += [(0, 0, 1), (1, 1, 0), (0, 1, 0), (1, 0, 1)]


def save_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_config(cfg):
    """The initial balanced design has fixed parent and replay counts."""
    if cfg['variants_per_shape'] != len(DESIGN):
        raise ValueError('Balanced design requires 12 parents per shape')
    offsets = cfg['replay_offset_fractions']
    if (cfg['replays_per_variant'] != 3 or len(offsets) != 3
            or offsets[0] != 0 or not -.5 < offsets[1] < 0
            or not np.isclose(offsets[1], -offsets[2])):
        raise ValueError('Use three symmetric replays including the center')
    base, door = cfg['base_widths_m'], cfg['door_widths_m']
    change = cfg['taper_change_m']
    if (len(base) != 2 or len(door) != 2 or not 0 < base[0] < base[1]
            or not 0 < door[0] < door[1] < base[0]
            or not 0 < change < base[0]):
        raise ValueError('Invalid two-level width design')
    if cfg['rays_deg'] != [90, 0, -90]:
        raise ValueError('Current observation function requires three rays')


def make_profiles(shape, variant, rng, cfg):
    """One parent geometry, crossed with four local width conditions."""
    width_level, door_level, end_level = DESIGN[variant]
    base = cfg['base_widths_m'][width_level]
    door = cfg['door_widths_m'][door_level]
    parent = make_maze(shape, variant, rng, cfg['variants_per_shape'],
                       cfg['heldout_family'], width_m=base)
    vertices = np.asarray(parent.line.coords)
    segment = 0 if end_level == 0 else len(vertices) - 2
    length = np.linalg.norm(vertices[segment + 1] - vertices[segment])
    from_end = cfg['feature_from_end_m']
    center = from_end if end_level == 0 else length - from_end
    profiles = [parent]
    for condition in CONDITIONS[1:]:
        if condition == 'doorway':
            width, span, ramp = door, cfg['door_length_m'], 0.
        else:
            change = cfg['taper_change_m']
            width = (base - change if condition == 'narrowing'
                     else base + change)
            span, ramp = cfg['taper_length_m'], cfg['taper_ramp_m']
        feature = WidthFeature(condition, segment, float(center), width,
                               span, ramp)
        profiles.append(with_width_feature(parent, feature))
    return profiles, end_level, door


def frame_rows(maze, path, noise, cfg, rep):
    """Use paired teacher poses and noise; keep profile labels out of inputs."""
    mapping, cap = cfg['observation_mapping'], cfg['range_cap_m']
    vertices = np.asarray(maze.line.coords)
    last = None
    for t, ((seg, xy, heading), perturbation) in enumerate(zip(path, noise)):
        d, censored = raycast(maze, xy, heading, cfg['rays_deg'], cap)
        clean = encode(d, cap, mapping)
        observed = clean + perturbation
        est = inverse(observed, cap, mapping)
        assert np.allclose(inverse(clean, cap, mapping), d, atol=1e-9)
        delta = np.zeros(2) if last is None else xy - last[0]
        old_heading = heading if last is None else last[1]
        turn = (heading - old_heading + np.pi) % (2 * np.pi) - np.pi
        last = (xy, heading)
        key = dict(episode_id=f'{maze.maze_id}_r{rep}', frame=t,
                   split=maze.split)
        obs = dict(
            key, feature_0=float(observed[0]), feature_1=float(observed[1]),
            feature_2=float(observed[2]),
            forward_increment_m=float(delta @ [np.cos(old_heading),
                                                np.sin(old_heading)]),
            left_increment_m=float(delta @ [-np.sin(old_heading),
                                             np.cos(old_heading)]),
            turn_rad=float(turn),
        )
        station = float((xy - vertices[seg]) @
                        [np.cos(heading), np.sin(heading)])
        feature = maze.feature
        in_feature = (feature is not None and seg == feature.segment
                      and feature.start_m <= station <= feature.end_m)
        truth = dict(
            key, parent=maze.parent, maze_id=maze.maze_id, shape=maze.shape,
            family=maze.family, seg=seg, x_m=float(xy[0]), y_m=float(xy[1]),
            heading_rad=float(heading), station_m=station,
            width_condition=maze.condition, base_width_m=maze.width,
            profile_width_m=maze.profile_width(seg, station),
            in_width_feature=int(in_feature),
        )
        for i, name in enumerate(('left', 'front', 'right')):
            truth[f'{name}_range_m'] = float(d[i])
            truth[f'{name}_censored'] = int(censored[i])
        yield obs, truth, np.abs(est - d), censored


def update_metrics(metrics, group, error, censored):
    m = metrics.setdefault(group, dict(
        abs_error_sum=0., uncensored_count=0, capped_count=0,
        capped_abs_error_sum=0., frames=0))
    m['abs_error_sum'] += float(error[~censored].sum())
    m['uncensored_count'] += int((~censored).sum())
    m['capped_count'] += int(censored.sum())
    m['capped_abs_error_sum'] += float(error[censored].sum())
    m['frames'] += 1


def finish_metrics(metrics):
    for m in metrics.values():
        m['uncensored_mae_m'] = (m['abs_error_sum'] /
                                 max(1, m['uncensored_count']))
        m['capped_mae_m'] = (m['capped_abs_error_sum'] /
                             max(1, m['capped_count']))


def generate(cfg, out):
    """Generate the versioned benchmark and record balance and file hashes."""
    validate_config(cfg)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg['seed'])
    noise_rng = np.random.default_rng(cfg['seed'] + 1)
    observations, targets, mazes = [], [], []
    by_split, by_condition, balance = {}, {}, {}
    # One absolute offset scale for the entire benchmark, independent of
    # a particular parent or aperture. Teacher motion cannot label widths.
    reference = min(min(cfg['door_widths_m']),
                    min(cfg['base_widths_m']) - cfg['taper_change_m'])
    for shape in BASE:
        for v in range(cfg['variants_per_shape']):
            profiles, end_level, door = make_profiles(shape, v, rng, cfg)
            parent = profiles[0]
            # Use identical teacher poses and noise for each paired profile.
            paths = []
            for frac in cfg['replay_offset_fractions']:
                path = list(replay(parent, cfg['step_m'], frac,
                                   reference_width_m=reference))
                noise = noise_rng.normal(0, cfg['feature_noise_sd'],
                                         (len(path), 3))
                paths.append((path, noise))
            for maze in profiles:
                mazes.append(dict(
                    parent=maze.parent, maze_id=maze.maze_id, shape=shape,
                    family=maze.family, split=maze.split, width_m=maze.width,
                    width_condition=maze.condition,
                    feature=(None if maze.feature is None
                             else asdict(maze.feature)),
                    paired_feature_end=('start' if end_level == 0
                                        else 'finish'),
                    paired_door_width_m=door, replay_reference_width_m=reference,
                    centerline=list(maze.line.coords),
                    polygon=list(maze.polygon.exterior.coords),
                ))
                group = f'{maze.split}/{shape}/{maze.condition}'
                balance[group] = balance.get(group, 0) + 1
                for rep, (path, noise) in enumerate(paths):
                    for obs, truth, error, censored in frame_rows(
                            maze, path, noise, cfg, rep):
                        observations.append(obs)
                        targets.append(truth)
                        update_metrics(by_split, maze.split, error, censored)
                        update_metrics(by_condition, maze.condition, error,
                                       censored)
    (out / 'mazes.json').write_text(json.dumps(mazes, indent=2) + '\n')
    save_csv(out / 'observations.csv', observations)
    save_csv(out / 'targets.csv', targets)
    finish_metrics(by_split)
    finish_metrics(by_condition)
    names = ('mazes.json', 'observations.csv', 'targets.csv')
    summary = dict(
        note=('Known inverse sanity check only; '
              'no learned inference or navigation.'),
        config=cfg, n_parents=len({m['parent'] for m in mazes}),
        n_mazes=len(mazes),
        n_episodes=len({r['episode_id'] for r in observations}),
        n_frames=len(observations), by_split=by_split,
        by_condition=by_condition, maze_counts=balance,
        sha256={name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                for name in names},
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--mapping', choices=['mixed_log', 'mixed_linear'],
                        help='Use a separate output directory for remapping.')
    args = parser.parse_args()
    cfg = json.loads((ROOT / 'config/benchmark.json').read_text())
    if args.mapping:
        cfg['observation_mapping'] = args.mapping
    if (args.out.resolve() == DEFAULT_OUT.resolve()
            and cfg['observation_mapping'] != 'mixed_log'):
        parser.error('Use a separate --out directory for an alternate mapping')
    existing = args.out / 'summary.json'
    if existing.exists():
        old_config = json.loads(existing.read_text()).get('config')
        if old_config != cfg:
            parser.error('Output contains a different benchmark '
                         'configuration; choose a new --out directory')
    print(json.dumps(generate(cfg, args.out), indent=2))


if __name__ == '__main__':
    main()
