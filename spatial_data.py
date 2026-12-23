"""Load paired geometry replays without exposing targets to inference.

Features: three sensor channels, three visibility flags, forward/left
motion (scaled by range cap), turn (scaled by pi). Targets are three capped
ray ranges, scaled by the same cap. All frames of a parent stay together.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from observations import encode

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / 'data/synthetic/variable_width_v1'
INPUT_DIM = 9
CAP = 8.0


@dataclass
class Replays:
    rows: pd.DataFrame
    x: np.ndarray
    y: np.ndarray
    episodes: list
    provenance: dict

    def indices(self, split):
        values = self.rows.split.to_numpy()
        return [idx for idx in self.episodes if values[idx[0]] == split]


def load_replays(path=DEFAULT_DATA, mapping='original', noise=0.,
                 missing=0., movement_noise=0., seed=0):
    path = Path(path)
    obs = pd.read_csv(path / 'observations.csv')
    target = pd.read_csv(path / 'targets.csv')
    keys = ['episode_id', 'frame', 'split']
    rows = obs.merge(target, on=keys, validate='one_to_one', sort=False)
    if len(rows) != len(obs) or len(rows) != len(target):
        raise ValueError('Observation and target keys differ')
    if rows.groupby('parent').split.nunique().max() != 1:
        raise ValueError('Parent leakage across splits')
    rows = rows.sort_values(['episode_id', 'frame']).reset_index(drop=True)
    y = rows[['left_range_m', 'front_range_m', 'right_range_m']].to_numpy()
    rng = np.random.default_rng(seed)
    # Pair perturbation draws across width-profile siblings by parent,
    # replay and frame. These keys are used only by the data generator.
    replay = rows.episode_id.str.rsplit('_', n=1).str[-1]
    keys = pd.MultiIndex.from_arrays([rows.parent, replay, rows.frame])
    group, unique = pd.factorize(keys)
    n_groups = len(unique)
    source_config = json.loads((path / 'summary.json').read_text())['config']
    original_mapping = source_config['observation_mapping']
    if mapping == 'original':
        features = rows[['feature_0', 'feature_1', 'feature_2']].to_numpy()
    else:
        features = encode(y, CAP, mapping)
        # Retain the original residual noise across mappings.
        features += (rows[['feature_0', 'feature_1', 'feature_2']].to_numpy()
                     - encode(y, CAP, original_mapping))
    features += rng.normal(0, noise, (n_groups, 3))[group]
    visible = rng.random((n_groups, 3))[group] >= missing
    features *= visible
    movement = rows[['forward_increment_m', 'left_increment_m',
                     'turn_rad']].to_numpy() / np.array([CAP, CAP, np.pi])
    perturbation = rng.normal(0, movement_noise, (n_groups, 3))[group]
    perturbation[rows.frame.to_numpy() == 0] = 0
    movement += perturbation
    x = np.column_stack([features, visible, movement]).astype(np.float32)
    episodes = [g.index.to_numpy() for _, g in rows.groupby('episode_id',
                                                            sort=False)]
    provenance = {'path': str(path), 'mapping': mapping, 'noise': noise,
                  'missing': missing, 'movement_noise': movement_noise,
                  'seed': seed}
    for name in ('observations.csv', 'targets.csv'):
        digest = hashlib.sha256((path / name).read_bytes())
        provenance[name] = digest.hexdigest()
    return Replays(rows, x, (y / CAP).astype(np.float32), episodes,
                   provenance)


def windows(data, split, length, rng, limit=None):
    """Non-overlapping contiguous windows, shuffled only at window level."""
    chunks = []
    for episode in data.indices(split):
        chunks.extend(episode[i:i + length]
                      for i in range(0, len(episode), length))
    rng.shuffle(chunks)
    return chunks if limit is None else chunks[:limit]


def batches(data, chunks, size, device):
    """Yield padded sequences; mask padding before cost or loss accounting."""
    for start in range(0, len(chunks), size):
        group = chunks[start:start + size]
        length = max(map(len, group))
        index = np.full((len(group), length), -1, dtype=int)
        for row, chunk in enumerate(group):
            index[row, :len(chunk)] = chunk
        safe = index.clip(min=0)
        x = torch.as_tensor(data.x[safe], device=device)
        y = torch.as_tensor(data.y[safe], device=device)
        yield x, y, index
