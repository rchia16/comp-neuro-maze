"""Regression tests for balanced, paired width profiles and input separation."""
from collections import Counter, defaultdict
import json

import numpy as np
import pytest
from shapely.geometry import Point

from geometry import BASE, WidthFeature, make_maze, raycast, replay
from geometry import with_width_feature
from make_benchmark import CONDITIONS, ROOT, frame_rows, make_profiles
from make_benchmark import validate_config
from observations import encode


@pytest.fixture
def config():
    return json.loads((ROOT / 'config/benchmark.json').read_text())


def test_width_geometry_and_controls(config):
    rng = np.random.default_rng(config['seed'])
    balance = defaultdict(Counter)
    parents = defaultdict(set)
    for shape in BASE:
        for variant in range(12):
            profiles, end, door = make_profiles(shape, variant, rng, config)
            parent = profiles[0]
            balance[(shape, parent.split)]['parents'] += 1
            balance[(shape, parent.split)][('width', parent.width)] += 1
            balance[(shape, parent.split)][('door', door)] += 1
            balance[(shape, parent.split)][('end', end)] += 1
            assert [m.condition for m in profiles] == list(CONDITIONS)
            for maze in profiles:
                assert maze.parent == parent.parent
                assert maze.split == parent.split
                assert maze.line.equals_exact(parent.line, 0)
                assert maze.polygon.is_valid and not maze.polygon.interiors
                assert maze.polygon.buffer(1e-8).covers(maze.line)
                assert maze.polygon.geom_type == 'Polygon'
                assert (maze.split == 'test_family') == (shape in 'MW')
                parents[maze.parent].add(maze.split)
                balance[(shape, parent.split)][maze.condition] += 1
                if maze.feature is None:
                    continue
                feature = maze.feature
                vertices = np.asarray(maze.line.coords)
                a, b = vertices[feature.segment:feature.segment + 2]
                unit = (b - a) / np.linalg.norm(b - a)
                normal = np.array([-unit[1], unit[0]])
                heading = np.arctan2(unit[1], unit[0])
                # Sample interior ramp, plateau and adjacent uniform sections.
                positions = np.linspace(feature.start_m + .01,
                                        feature.end_m - .01, 9)
                positions = np.r_[feature.start_m - .1, positions,
                                  feature.end_m + .1]
                for station in positions:
                    w = maze.profile_width(feature.segment, station)
                    for offset in (-.24, 0., .24):
                        xy = a + station * unit + offset * normal
                        d, censored = raycast(maze, xy, heading)
                        assert not censored[[0, 2]].any()
                        assert np.allclose(d[[0, 2]],
                                           [w / 2 - offset, w / 2 + offset],
                                           atol=1e-7)
                # A positive or negative width change is restricted to its
                # footprint, rather than accidentally affecting other turns.
                area = ((feature.width_m - parent.width) *
                        (feature.length_m - feature.ramp_m))
                assert np.isclose(maze.polygon.area - parent.polygon.area,
                                  area, atol=1e-7)
    assert len(parents) == 60
    assert all(len(splits) == 1 for splits in parents.values())
    for counts in balance.values():
        n = counts['parents']
        assert all(counts[c] == n for c in CONDITIONS)
        for key, levels in [('width', config['base_widths_m']),
                            ('door', config['door_widths_m']),
                            ('end', [0, 1])]:
            assert all(counts[(key, level)] == n / 2 for level in levels)


def test_paired_replay_and_mapping(config):
    rng = np.random.default_rng(9)
    profiles, _, _ = make_profiles('M', 3, rng, config)
    parent = profiles[0]
    path = list(replay(parent, .35, .3, reference_width_m=.8))
    noise = rng.normal(0, .02, (len(path), 3))
    results = []
    for maze in profiles:
        assert all(maze.polygon.contains(Point(xy)) for _, xy, _ in path)
        rows = list(frame_rows(maze, path, noise, config, 2))
        obs, truth, _, _ = zip(*rows)
        assert len(obs) == len(path)
        assert set(obs[0]) == {
            'episode_id', 'frame', 'split', 'feature_0', 'feature_1',
            'feature_2', 'forward_increment_m', 'left_increment_m', 'turn_rad',
        }
        features = np.array([[row[f'feature_{i}'] for i in range(3)]
                             for row in obs])
        ranges = np.array([[row[f'{side}_range_m']
                            for side in ('left', 'front', 'right')]
                           for row in truth])
        assert np.allclose(features - encode(ranges), noise)
        movement = [[row[k] for k in ('forward_increment_m',
                                     'left_increment_m', 'turn_rad')]
                    for row in obs]
        results.append((movement, ranges))
        if maze.feature is not None:
            assert any(row['in_width_feature'] for row in truth)
    assert all(np.array_equal(m, results[0][0]) for m, _ in results)
    assert all(not np.array_equal(d, results[0][1]) for _, d in results[1:])
    alternate = dict(config, observation_mapping='mixed_linear')
    a = list(frame_rows(parent, path, noise, config, 0))
    b = list(frame_rows(parent, path, noise, alternate, 0))
    assert [row[1] for row in a] == [row[1] for row in b]
    assert any(x[0]['feature_0'] != y[0]['feature_0'] for x, y in zip(a, b))


def test_reject_invalid_profile_and_design(config):
    maze = make_maze('L', 0, np.random.default_rng(5), width_m=1.6)
    invalid = WidthFeature('doorway', 0, .1, .8, .7, 0.)
    with pytest.raises(ValueError, match='within a straight segment'):
        with_width_feature(maze, invalid)
    invalid = WidthFeature('doorway', 0, 2., 2., .7, 0.)
    with pytest.raises(ValueError, match='does not match'):
        with_width_feature(maze, invalid)
    with pytest.raises(ValueError, match='12 parents'):
        validate_config(dict(config, variants_per_shape=11))
