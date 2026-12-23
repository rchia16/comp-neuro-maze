"""Remap sensors with identical geometry and frozen primitive banks.

Compare a warm-started model to reset learned target-task weights under
matched adaptation exposure. Fit using training parents only. No test
score is used to select an adaptation checkpoint.
"""
import argparse
from copy import deepcopy
from pathlib import Path

from train import restore, run
from spatial_data import DEFAULT_DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--data', default=DEFAULT_DATA, type=Path)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--calibration-epochs', type=int, default=1)
    parser.add_argument('--windows', type=int, default=128)
    parser.add_argument('--mapping', choices=['mixed_linear', 'mixed_log'],
                        default='mixed_linear')
    args = parser.parse_args()
    _, meta = restore(args.source)
    cfg = deepcopy(meta['config'])
    cfg['epochs'] = args.epochs
    cfg['generator_epochs'] = args.calibration_epochs
    cfg['train_windows'] = args.windows
    for reset in (False, True):
        suffix = 'reset' if reset else 'warm'
        run(meta['model'], cfg, args.out / suffix, meta['seed'],
            meta['penalty'], meta['adaptation_penalty'], args.data,
            steps=meta['steps'], mapping=args.mapping,
            initial_run=args.source, reset_learned=reset)


if __name__ == '__main__':
    main()
