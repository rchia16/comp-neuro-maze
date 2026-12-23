"""Factorial local-model comparison; training/validation only by default."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import pandas as pd

from pretrain_modules import fit_bank, fit_monolithic
from spatial_data import DEFAULT_DATA, load_replays
from train import fit_generator, run, seed_all, bank_kind

ROOT = Path(__file__).resolve().parent


def configurations(cfg, smoke=False):
    yield 'direct', 0., 0., None, None
    yield 'recurrent', 0., 0., None, None
    for steps in cfg['a_steps']:
        yield 'A', 0., 0., steps, None
    for penalty in cfg['penalties']:
        for gamma in cfg['adaptation_penalties']:
            for name in ('B', 'C', 'C_generalist', 'C_random',
                         'C_unrelated', 'C_fixed', 'B_capacity',
                         'B_pretrained'):
                yield name, penalty, gamma, None, None
            # Budget-spanning nonmodular controls, matched on validation.
            widths = [64] if smoke else [16, 64, 128, 192]
            for width in widths:
                yield 'B_compute', penalty, gamma, None, width


def execute(cfg, out, data_path, smoke=False, only=None, resume=False):
    if resume:
        saved = json.loads((out / 'config.json').read_text())
        if saved != cfg:
            raise ValueError('Resume requires the original configuration')
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / 'config.json').write_text(json.dumps(cfg, indent=2))
    records = []
    if resume and (out / 'validation_summary.csv').exists():
        previous = pd.read_csv(out / 'validation_summary.csv')
        records = previous.to_dict('records')
    for seed in cfg['seeds']:
        seed_all(seed)
        data = load_replays(data_path, noise=cfg['train_noise'],
                            missing=cfg['train_missing'],
                            movement_noise=cfg['train_movement_noise'],
                            seed=seed + 400)
        validation = load_replays(data_path)
        generator = fit_generator(data, cfg, seed)
        banks = {}
        for name, penalty, gamma, steps, width in configurations(cfg, smoke):
            if only is not None and name not in only:
                continue
            kind = bank_kind(name)
            bank = None
            if name.startswith('C') or name == 'B_capacity':
                if kind not in banks:
                    banks[kind] = fit_bank(kind, seed + 500,
                                           cfg['pretrain_steps'],
                                           cfg['pretrain_batch'])
                bank = banks[kind]
            if name == 'B_pretrained':
                if name not in banks:
                    banks[name] = fit_monolithic(seed + 500,
                                                 cfg['pretrain_steps'],
                                                 cfg['pretrain_batch'])
                bank = banks[name]
            run_cfg = deepcopy(cfg)
            if width is not None:
                run_cfg['compute_control_hidden'] = width
            label = (f'{name}_s{seed}_l{penalty:g}_g{gamma:g}'
                     f'_k{steps if steps is not None else "default"}'
                     f'_h{width if width is not None else "default"}')
            destination = out / label
            if resume and (destination / 'run.json').exists():
                meta = json.loads((destination / 'run.json').read_text())
                if (meta['config'] != run_cfg
                        or meta['data'] != data.provenance
                        or not (destination / 'model.pt').exists()):
                    raise ValueError(f'Resume metadata mismatch: {label}')
            else:
                if resume and destination.exists():
                    # Preserve interrupted files instead of overwriting.
                    attempt = 1
                    archive = out / f'{label}.interrupted_{attempt}'
                    while archive.exists():
                        attempt += 1
                        archive = out / f'{label}.interrupted_{attempt}'
                    destination.rename(archive)
                meta = run(name, run_cfg, destination, seed, penalty, gamma,
                           data_path, generator, bank, steps,
                           val_limit=8 if smoke else None,
                           replay_cache=(data, validation))
            item = dict(run=label, model=name, seed=seed, penalty=penalty,
                        gamma=gamma, steps=steps, width=width,
                        parameters=meta['parameters'],
                        trainable_parameters=meta['trainable_parameters'],
                        generator_forward_macs=meta['generator'][
                            'forward_macs'],
                        pretrain_forward_macs=meta['bank']['forward_macs'],
                        **meta['selected'])
            records = [record for record in records
                       if record['run'] != label]
            records.append(item)
            pd.DataFrame(records).to_csv(out / 'validation_summary.csv',
                                         index=False)
            print(f'{label}: MAE={item["mae_m"]:.3f} m, '
                  f'MACs={item["macs"]:.0f}, '
                  f'updates={item["iterations"]:.2f}', flush=True)
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=ROOT / 'config/mechanisms.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cfg = json.loads((ROOT / 'config/smoke.json' if args.smoke
                      else args.config).read_text())
    execute(cfg, args.out, args.data, args.smoke, args.only, args.resume)


if __name__ == '__main__':
    main()
