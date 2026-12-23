"""Reproducible exploratory validation plots from machine-readable data."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from analyze_results import pareto


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.directory / 'validation_summary.csv')
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, group in data.groupby('model'):
        ax.scatter(group.macs, group.mae_m, label=name, s=24, alpha=.8)
    for _, group in data.groupby('seed'):
        front = pareto(group)
        ax.plot(front.macs, front.mae_m, color='0.5', alpha=.4, zorder=0)
    ax.set(xlabel='Executed dense MACs per observation',
           ylabel='Mean range error (m)', title='Validation only')
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(args.directory / 'cost_accuracy.png', dpi=180)
    plt.close(fig)
    for name in ('B', 'C'):
        selected = data[data.model == name]
        if selected.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        for (seed, penalty), group in selected.groupby(['seed', 'penalty']):
            row = group.iloc[0]
            history = pd.read_csv(args.directory / row.run / 'learning.csv')
            ax.plot(history.training_observations, history.iterations,
                    label=f'seed={seed}, penalty={penalty:g}')
        ax.set(xlabel='Target-task training observations',
               ylabel='Executed refinement steps',
               title=f'{name}: validation learning curves')
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(args.directory / f'{name}_learning.png', dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    main()
