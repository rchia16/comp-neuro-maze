"""Validation-only cost matching, paired uncertainty, and break-even tables."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def pareto(frame, x='macs', y='mae_m'):
    """Nondominated points: lower cost and lower error are better."""
    a = frame[[x, y]].to_numpy()
    keep = []
    for i, value in enumerate(a):
        dominated = ((a <= value).all(axis=1) & (a < value).any(axis=1))
        keep.append(not dominated.any())
    return frame.loc[keep].sort_values(x)


def paired_interval(a, b, field='mae_m', n=2000, seed=0):
    """Crossed seed/parent bootstrap of paired seed-parent differences.

    Input has one row per seed/parent. Equal parent and seed weighting.
    Complete shared cells are required; no frame-level pseudoreplication.
    """
    joined = a.merge(b, on=['seed', 'parent'], suffixes=('_a', '_b'),
                     validate='one_to_one')
    joined['difference'] = joined[field + '_a'] - joined[field + '_b']
    table = joined.pivot(index='seed', columns='parent', values='difference')
    if table.empty or table.isna().any().any():
        raise ValueError('Paired bootstrap needs complete shared seed/parents')
    values = table.to_numpy()
    rng = np.random.default_rng(seed)
    result = np.empty(n)
    for i in range(n):
        rows = rng.integers(len(values), size=len(values))
        cols = rng.integers(values.shape[1], size=values.shape[1])
        result[i] = values[np.ix_(rows, cols)].mean()
    low, high = np.quantile(result, [.025, .975])
    return {'difference': values.mean(), 'ci_low': low, 'ci_high': high,
            'seeds': len(values), 'parents': values.shape[1]}


def match(frame, error_tol=.05, cost_tol=.1):
    """Choose validation matches, never use final test outcomes.

    Report all target points against each comparator family, including
    non-overlap. Match the closer validation cost or accuracy then choose
    lower complementary metric. Tolerances are provisional design choices.
    """
    results = []
    targets = frame[frame.model.isin(['B', 'C'])]
    for _, row in targets.iterrows():
        alternatives = frame[(frame.seed == row.seed)
                             & (frame.model != row.model)]
        for name, group in alternatives.groupby('model'):
            for mode in ('accuracy', 'compute'):
                if mode == 'accuracy':
                    ok = group[(group.mae_m - row.mae_m).abs() <= error_tol]
                    order = 'macs'
                else:
                    ok = group[(group.macs - row.macs).abs()
                               <= cost_tol * row.macs]
                    order = 'mae_m'
                entry = dict(target=row.run, comparator=name, mode=mode,
                             error_tolerance_m=error_tol,
                             cost_relative_tolerance=cost_tol,
                             matched=False)
                if not ok.empty:
                    ref = ok.sort_values(order).iloc[0]
                    saving = ref.macs - row.macs
                    extra = (row.learning_cost_macs_approx
                             - ref.learning_cost_macs_approx)
                    # Only meaningful for an accuracy match.
                    breakeven = (max(0., extra / saving)
                                 if saving > 0 and mode == 'accuracy'
                                 else np.nan)
                    sunk = (row.learning_cost_sunk_bank_macs_approx
                            - ref.learning_cost_sunk_bank_macs_approx)
                    sunk_break_even = (max(0., sunk / saving)
                                       if saving > 0 and mode == 'accuracy'
                                       else np.nan)
                    entry.update(matched=True, reference=ref.run,
                                 error_difference_m=row.mae_m - ref.mae_m,
                                 mac_difference=row.macs - ref.macs,
                                 break_even_observations=breakeven,
                                 sunk_bank_break_even=sunk_break_even)
                results.append(entry)
    return pd.DataFrame(results)


def analyze(directory):
    data = pd.read_csv(directory / 'validation_summary.csv')
    # Selected checkpoint cost, including common generator, pretraining,
    # and adaptation. Backprop dense estimate is 2x forward, not measured.
    data['learning_cost_macs_approx'] = 3 * (
        data.generator_forward_macs + data.pretrain_forward_macs
        + data.adaptation_forward_macs)
    data['learning_cost_sunk_bank_macs_approx'] = 3 * (
        data.generator_forward_macs + data.adaptation_forward_macs)
    data.to_csv(directory / 'accounted_validation.csv', index=False)
    frontier = []
    for seed, group in data.groupby('seed'):
        frontier.append(pareto(group))
    pd.concat(frontier).to_csv(directory / 'pareto_validation.csv',
                               index=False)
    match(data).to_csv(directory / 'validation_matches.csv', index=False)
    # Retain parent means for paired analyses (including distinct profiles).
    parents = []
    episodes = []
    for _, row in data.iterrows():
        frames = pd.read_csv(directory / row.run / 'validation.csv.gz')
        fields = ['mae_m', 'macs', 'iterations', 'module_calls']
        mean = frames.groupby(['parent', 'width_condition'])[fields].mean()
        mean = mean.reset_index()
        mean['seed'] = row.seed
        mean['run'] = row.run
        mean['model'] = row.model
        mean['penalty'] = row.penalty
        parents.append(mean)
        totals = frames.groupby(['parent', 'episode_id', 'draw'])[[
            'macs', 'logical_elements', 'iterations', 'recurrent_updates',
            'module_calls', 'router_calls']].sum().reset_index()
        totals['run'] = row.run
        totals['seed'] = row.seed
        episodes.append(totals)
    pd.concat(episodes).to_csv(directory / 'episode_costs.csv', index=False)
    pd.concat(parents).to_csv(directory / 'parent_metrics.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    analyze(args.directory)


if __name__ == '__main__':
    main()
