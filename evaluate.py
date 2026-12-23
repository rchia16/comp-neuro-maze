"""Evaluate frozen local models, perturbations, and causal module ablations.

No model fitting, checkpoint selection or matching takes place here.
Use validation for engineering and freeze the analysis before test runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from model_c import ROUTES, ROUTE_NAMES
from pretrain_modules import NAMES
from spatial_data import DEFAULT_DATA, load_replays
from train import restore, score, seed_all, summary


def export_rdms(frame, out, maximum=256):
    """Pair probes by row ID; Euclidean distances of estimated ranges.

    These RDMs describe the explicit spatial state, not every hidden unit.
    Raw estimates, uncertainties and computation traces remain in CSV.
    """
    cols = [f'{side}_pred_m' for side in ('left', 'front', 'right')]
    truth = [c.replace('_pred_', '_true_') for c in cols]
    mean = frame.groupby('row')[cols + truth].mean().sort_index()
    rng = np.random.default_rng(20261216)
    idx = np.sort(rng.choice(len(mean), min(maximum, len(mean)), False))
    selected = mean.iloc[idx]
    z = selected[cols].to_numpy()
    y = selected[truth].to_numpy()
    def rdm(value):
        return np.linalg.norm(value[:, None] - value[None, :], axis=-1)
    np.savez_compressed(out, row=selected.index.to_numpy(), estimated=z,
                        truth=y, spatial_rdm=rdm(z), target_rdm=rdm(y))



def rdm_comparison(out, splits, conditions):
    """Quantify stability only for the same matched stimulus row IDs."""
    records = []
    for split in splits:
        base = out / f'{split}_reference_rdm.npz'
        if not base.exists():
            continue
        with np.load(base) as reference:
            rows = reference['row']
            tri = np.triu_indices(len(rows), 1)
            rdm = reference['spatial_rdm'][tri]
            target = reference['target_rdm'][tri]
        for condition in conditions:
            path = out / f'{split}_{condition}_rdm.npz'
            with np.load(path) as other:
                if not np.array_equal(rows, other['row']):
                    raise ValueError('Unmatched RDM probe rows')
                vector = other['spatial_rdm'][tri]
            def correlation(a, b):
                if len(a) < 2 or a.std() == 0 or b.std() == 0:
                    return np.nan
                return np.corrcoef(a, b)[0, 1]
            records.append(dict(split=split, condition=condition,
                                reference_r=correlation(rdm, vector),
                                geometry_r=correlation(target, vector),
                                probe_rows=len(rows)))
    if records:
        pd.DataFrame(records).to_csv(out / 'rdm_similarity.csv', index=False)

def evaluate_run(run_path, out, data_path, splits, conditions=None,
                 ablations=False, limit=None, challenge=False):
    model, meta = restore(run_path)
    cfg = meta['config']
    seed = meta['seed']
    seed_all(seed)
    out.mkdir(parents=True, exist_ok=False)
    conditions = cfg['conditions'] if conditions is None else conditions
    records = []
    training_mapping = meta.get('mapping', 'original')
    if challenge:
        source = json.loads((Path(data_path) / 'summary.json').read_text())
        declared = source['config'].get('challenge', {})
        reference = declared.get('reference_targets_sha256')
        if reference != meta['data']['targets.csv']:
            raise ValueError('Challenge does not match training benchmark')
        if 'validation' in splits:
            raise ValueError('Challenge evaluation is held-out only')
    for split in splits:
        for condition, settings in conditions.items():
            settings = dict(settings)
            settings.setdefault('mapping', training_mapping)
            if (condition == 'remapped'
                    and settings['mapping'] == training_mapping):
                settings['mapping'] = 'mixed_log'
            data = load_replays(data_path, seed=seed + 707, **settings)
            for key in ('observations.csv', 'targets.csv'):
                if not challenge and data.provenance[key] != meta['data'][key]:
                    raise ValueError('Benchmark hash mismatch')
            frames = [score(model, data, split, cfg, seed, limit,
                            draw=draw) for draw in range(cfg['eval_draws'])]
            frame = pd.concat(frames, ignore_index=True)
            stem = f'{split}_{condition}'
            frame.to_csv(out / f'{stem}.csv.gz', index=False)
            export_rdms(frame, out / f'{stem}_rdm.npz')
            records.append(dict(split=split, condition=condition,
                                **summary(frame)))
            # Causal interventions: compare deterministic inference with
            # route exclusion (reselections allowed) and zeroed output
            # (unchanged routing, module still executes). Gate activity
            # alone is descriptive, not mechanistic evidence.
            is_c = meta['model'].startswith('C')
            if ablations and is_c and condition == 'reference':
                reference = score(model, data, split, cfg, seed, limit,
                                  deterministic=True)
                reference.to_csv(out / f'{stem}_deterministic.csv.gz',
                                 index=False)
                records.append(dict(split=split, condition='deterministic',
                                    **summary(reference)))
                for i, name in enumerate(NAMES):
                    for mode in ('exclude', 'zero'):
                        if mode == 'exclude' and meta['model'] == 'C_fixed':
                            continue
                        frame = score(model, data, split, cfg, seed, limit,
                                      ablate=(i, mode), deterministic=True)
                        frame.to_csv(out / f'{stem}_{mode}_{name}.csv.gz',
                                     index=False)
                        records.append(dict(split=split,
                                            condition=f'{mode}_{name}',
                                            **summary(frame)))
            if ablations and meta['model'] not in ('direct', 'recurrent'):
                frame = score(model, data, split, cfg, seed, limit,
                              deterministic=True, forced_steps=0)
                records.append(dict(split=split,
                                    condition=condition + '_zero_step',
                                    **summary(frame)))
                frame.to_csv(out / f'{stem}_zero_step.csv.gz', index=False)
    result = pd.DataFrame(records)
    result.to_csv(out / 'summary.csv', index=False)
    rdm_comparison(out, splits, conditions)
    (out / 'evaluation.json').write_text(json.dumps({
        'source_run': str(run_path), 'seed': seed, 'splits': splits,
        'conditions': conditions, 'episode_limit': limit,
        'ablations': ablations, 'challenge': challenge,
        'routes': list(ROUTE_NAMES),
        'route_modules': ROUTES, 'data': data.provenance}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--splits', nargs='+', default=['validation'],
                        choices=['validation', 'test_parent', 'test_family'])
    parser.add_argument('--conditions', nargs='+')
    parser.add_argument('--ablations', action='store_true')
    parser.add_argument('--challenge', action='store_true')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    _, meta = restore(args.run)
    conditions = (None if args.conditions is None else
                  {k: meta['config']['conditions'][k]
                   for k in args.conditions})
    result = evaluate_run(args.run, args.out, args.data, args.splits,
                          conditions, args.ablations, args.limit,
                          args.challenge)
    print(result.to_string(index=False))


if __name__ == '__main__':
    main()
