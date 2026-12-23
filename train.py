"""Train and select local-inference mechanisms using training/validation.

Test partitions are never scored here. Every run records configuration,
seed, data hashes, learning work and validation checkpoint selection.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from model_a import GenerativeModel, ModelA
from model_b import COST_UNIT, ModelB, MonolithicHybrid
from model_c import ModelC, ROUTES
from model_direct import DirectSpatial, RecurrentSpatial
from pretrain_modules import fit_bank, fit_monolithic, NAMES, Specialist
from resource_cost import ForwardCounter, FIELDS
from spatial_belief import Belief, initial_belief
from spatial_data import CAP, DEFAULT_DATA, batches, load_replays, windows

ROOT = Path(__file__).resolve().parent
MODELS = ('direct', 'recurrent', 'A', 'B', 'C', 'C_generalist',
          'C_random', 'C_unrelated', 'C_fixed', 'B_capacity',
          'B_compute', 'B_pretrained')


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def fit_generator(data, cfg, seed, initial=None):
    seed_all(seed + 17)
    gen = (GenerativeModel(cfg['generator_hidden']) if initial is None
           else deepcopy(initial).requires_grad_(True))
    counter = ForwardCounter(gen)
    opt = torch.optim.Adam(gen.parameters(), lr=.01)
    rng = np.random.default_rng(seed + 18)
    indices = np.concatenate(data.indices('train'))
    updates = 0
    start = time.perf_counter()
    for _ in range(cfg['generator_epochs']):
        rng.shuffle(indices)
        for i in range(0, len(indices), 256):
            idx = indices[i:i + 256]
            x = torch.from_numpy(data.x[idx])
            z = torch.from_numpy(data.y[idx])
            opt.zero_grad(set_to_none=True)
            residual = (gen(z) - x[:, :3]) * x[:, 3:6]
            loss = residual.square().sum() / x[:, 3:6].sum().clamp_min(1)
            loss.backward()
            opt.step()
            updates += 1
    gen.requires_grad_(False)
    counter.close()
    info = {'forward_macs': counter.macs,
            'backward_macs_approx': 2 * counter.macs,
            'optimizer_updates': updates,
            'examples': cfg['generator_epochs'] * len(indices),
            'seconds': time.perf_counter() - start}
    with torch.no_grad():
        for split in ('train', 'validation'):
            idx = np.concatenate(data.indices(split))
            x = torch.from_numpy(data.x[idx])
            z = torch.from_numpy(data.y[idx])
            error = ((gen(z) - x[:, :3]) * x[:, 3:6]).square()
            info[split + '_feature_mse'] = float(error.sum()
                                                / x[:, 3:6].sum())
    return gen, info



def calibrate_direct(model, data, cfg, seed):
    """Same labelled calibration rows and epochs as the generator.

    The recurrent control starts each calibration sample from zero state;
    its subsequent target-task windows train sequence gradients.
    """
    counter = ForwardCounter(model)
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    rng = np.random.default_rng(seed + 18)
    indices = np.concatenate(data.indices('train'))
    start = time.perf_counter()
    updates = manual = 0
    for _ in range(cfg['generator_epochs']):
        rng.shuffle(indices)
        for i in range(0, len(indices), 256):
            idx = indices[i:i + 256]
            x = torch.from_numpy(data.x[idx])
            y = torch.from_numpy(data.y[idx])
            state = initial_belief(len(idx), 'cpu')
            opt.zero_grad(set_to_none=True)
            loss, _, _ = model.objective(x, y, state, 0.)
            loss.backward()
            opt.step()
            updates += 1
            if isinstance(model, RecurrentSpatial):
                h = model.hidden
                manual += len(idx) * (9 * 3 * h + h * 3 * h)
    counter.close()
    work = counter.macs + manual
    return {'kind': 'matched_direct_calibration', 'forward_macs': work,
            'backward_macs_approx': 2 * work,
            'optimizer_updates': updates,
            'examples': cfg['generator_epochs'] * len(indices),
            'seconds': time.perf_counter() - start}

def build_model(name, cfg, gen=None, bank=None, steps=None):
    hidden = cfg['recognition_hidden']
    maximum = cfg['max_steps'] if steps is None else steps
    if name == 'direct':
        return DirectSpatial(hidden)
    if name == 'recurrent':
        return RecurrentSpatial(hidden)
    if name == 'A':
        return ModelA(gen, maximum, cfg['a_tolerance'])
    if name == 'B_pretrained':
        return MonolithicHybrid(gen, bank, maximum, hidden)
    if name in ('B', 'B_capacity', 'B_compute'):
        if name == 'B_compute':
            hidden = cfg.get('compute_control_hidden', 64)
        if name == 'B_capacity':
            # Match TOTAL parameter count, not executed work or trainable
            # count; the bank is frozen. Report all three independently.
            target = parameter_count(ModelC(deepcopy(gen), bank,
                                            maximum, hidden))
            base = parameter_count(ModelB(deepcopy(gen), maximum, 1))
            increment = (parameter_count(ModelB(deepcopy(gen), maximum, 2))
                         - base)
            hidden = max(1, round((target - base) / increment + 1))
        return ModelB(gen, maximum, hidden)
    if name.startswith('C'):
        return ModelC(gen, bank, maximum, hidden,
                      fixed_route=6 if name == 'C_fixed' else None)
    raise ValueError(name)


def bank_kind(name):
    return {'C_generalist': 'generalist', 'C_random': 'random',
            'C_unrelated': 'unrelated'}.get(name, 'specialised')


def select_belief(belief, keep):
    return Belief(belief.ranges[keep], belief.pose[keep], belief.seen[keep],
                  None if belief.hidden is None else belief.hidden[keep])


def merge_belief(belief, keep, state):
    # Local spatial estimates are detached; GRU state retains gradients
    # across the current training window.
    belief.ranges[keep] = state.ranges
    belief.pose[keep] = state.pose
    belief.seen[keep] = state.seen
    if state.hidden is not None:
        if belief.hidden is None:
            belief.hidden = state.hidden.new_zeros((len(keep),
                                                    state.hidden.shape[-1]))
        index = torch.where(keep)[0]
        belief.hidden = belief.hidden.index_copy(0, index, state.hidden)


def score(model, data, split, cfg, seed, limit=None, ablate=None,
          draw=0, deterministic=False, forced_steps=None):
    """Score complete episodes; no target values enter the model."""
    chunks = data.indices(split)
    if not chunks:
        raise ValueError(f'No episodes for {split}')
    if limit is not None:
        # Deterministic subsample of entire episodes, not individual frames.
        rng = np.random.default_rng(seed + 901)
        chosen = rng.choice(len(chunks), min(limit, len(chunks)),
                            replace=False)
        chunks = [chunks[i] for i in sorted(chosen)]
    rng = (None if deterministic else
           torch.Generator().manual_seed(seed + 9000 + draw))
    records = []
    model.eval()
    old_steps = getattr(model, 'max_steps', None)
    if forced_steps is not None and old_steps is not None:
        model.max_steps = forced_steps
    try:
        with torch.no_grad():
            for x, y, index in batches(data, chunks,
                                       cfg['eval_batch_episodes'], 'cpu'):
                belief = initial_belief(len(x), 'cpu')
                for t in range(index.shape[1]):
                    keep = index[:, t] >= 0
                    keep = torch.as_tensor(keep)
                    state = select_belief(belief, keep)
                    start = time.perf_counter_ns()
                    result = model.infer(x[keep, t], state, rng, ablate)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    merge_belief(belief, keep, result['belief'])
                    idx = index[keep.numpy(), t]
                    truth = y[keep, t].numpy() * CAP
                    pred = result['ranges'].numpy() * CAP
                    frame = pd.DataFrame({'row': idx,
                                          'draw': draw})
                    for i, name in enumerate(('left', 'front', 'right')):
                        frame[name + '_pred_m'] = pred[:, i]
                        frame[name + '_true_m'] = truth[:, i]
                    frame['mae_m'] = np.abs(pred - truth).mean(axis=1)
                    frame['mse_norm'] = np.square(
                        (pred - truth) / CAP).mean(axis=1)
                    span_pred = pred[:, 0] + pred[:, 2]
                    span_true = truth[:, 0] + truth[:, 2]
                    frame['ray_span_error_m'] = np.abs(span_pred - span_true)
                    frame['ray_midpoint_error_m'] = np.abs(
                        (pred[:, 0] - pred[:, 2] - truth[:, 0]
                         + truth[:, 2]) / 2)
                    frame['energy'] = result['energy'].numpy()
                    frame['uncertainty'] = result['uncertainty'].numpy()
                    frame['route'] = result['route'].numpy()
                    for k, field in enumerate(FIELDS):
                        frame[field] = result['cost'][:, k].numpy()
                    frame['batch_ms_per_frame'] = elapsed / len(idx)
                    for k, name in enumerate(('pose_x', 'pose_y', 'heading')):
                        frame[name] = result['belief'].pose[:, k].numpy()
                    columns = ['parent', 'episode_id', 'frame',
                               'width_condition', 'split', 'family',
                               'in_width_feature', 'left_censored',
                               'front_censored', 'right_censored']
                    meta = data.rows.iloc[idx][columns].reset_index(drop=True)
                    records.append(pd.concat([frame, meta], axis=1))
    finally:
        if old_steps is not None:
            model.max_steps = old_steps
    return pd.concat(records, ignore_index=True)


def summary(frame):
    # Each parent has equal weight, irrespective of maze length.
    fields = ['mae_m', 'mse_norm', 'ray_span_error_m', 'ray_midpoint_error_m',
              'macs', 'logical_elements', 'iterations', 'module_calls',
              'router_calls', 'recurrent_updates', 'batch_ms_per_frame',
              'energy', 'uncertainty']
    by_parent = frame.groupby('parent')[fields].mean()
    result = {k: float(v) for k, v in by_parent.mean().items()}
    result.update({'parents': len(by_parent), 'frames': len(frame),
                   'episodes': frame.episode_id.nunique(),
                   'zero_iterations': float((frame.iterations == 0).mean()),
                   'bypass_fraction': float((frame.route == 0).mean())})
    # Route identities are retained at each learning checkpoint.
    for route in range(len(ROUTES)):
        fraction = (frame.route == route).mean()
        result[f'route_{route}_fraction'] = float(fraction)
    return result


def run(name, cfg, out, seed, penalty, adaptation_penalty=0.,
        data_path=DEFAULT_DATA, generator_cache=None, bank_cache=None,
        steps=None, val_limit=None, mapping="original", initial_run=None,
        reset_learned=False, replay_cache=None):
    """One run. Validation selects adaptation duration, with no test tuning."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    seed_all(seed)
    if replay_cache is None:
        train_data = load_replays(data_path, mapping=mapping,
                                  noise=cfg['train_noise'],
                                  missing=cfg['train_missing'],
                                  movement_noise=cfg['train_movement_noise'],
                                  seed=seed + 400)
        val_data = load_replays(data_path, mapping=mapping)
    else:
        train_data, val_data = replay_cache
    gen = bank = None
    previous = None
    if initial_run is not None:
        previous, previous_meta = restore(initial_run)
        if previous_meta['model'] != name:
            raise ValueError('Warm start must use the same architecture')
        if getattr(previous, 'generator', None) is not None:
            gen = previous.generator
        bank = getattr(previous, 'bank', None)
        if name == 'B_pretrained':
            bank = previous.pretrained
    gen_info = bank_info = {'forward_macs': 0, 'backward_macs_approx': 0,
                            'optimizer_updates': 0}
    if name not in ('direct', 'recurrent'):
        if generator_cache is None:
            gen, gen_info = fit_generator(train_data, cfg, seed, gen)
        else:
            gen, gen_info = deepcopy(generator_cache)
    if name == 'B_pretrained' and previous is None:
        if bank_cache is None:
            bank, bank_info = fit_monolithic(seed + 500,
                                             cfg['pretrain_steps'],
                                             cfg['pretrain_batch'])
        else:
            bank, bank_info = deepcopy(bank_cache)
    if name == 'B_capacity' and previous is not None:
        bank = nn.ModuleList(Specialist() for _ in NAMES)
    if (name.startswith('C') or name == 'B_capacity') and bank is None:
        if bank_cache is None:
            bank, bank_info = fit_bank(bank_kind(name), seed + 500,
                                       cfg['pretrain_steps'],
                                       cfg['pretrain_batch'])
        else:
            bank, bank_info = deepcopy(bank_cache)
        # B_capacity uses bank size only, not weights or pretraining cost.
        if name == 'B_capacity':
            bank_info = {'forward_macs': 0, 'backward_macs_approx': 0,
                         'optimizer_updates': 0}
    # A/B/C share generator weights and B/C share initial recognition seed.
    seed_all(seed + 31)
    if previous is not None and not reset_learned:
        model = previous
        if gen is not None:
            model.generator = gen
    else:
        model = build_model(name, cfg, gen, bank, steps)
    if name in ('direct', 'recurrent'):
        gen_info = calibrate_direct(model, train_data, cfg, seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg['learning_rate']) if params else None
    counter = ForwardCounter(model)
    history = []
    selected = None
    updates = seen = train_macs = parameter_writes = 0
    rng = np.random.default_rng(seed + 200)
    start = time.perf_counter()
    best = float('inf')
    epochs = 0 if name == 'A' else cfg['epochs']
    for epoch in range(epochs + 1):
        if epoch:
            model.train()
            chunks = windows(train_data, 'train', cfg['window'], rng,
                             cfg['train_windows'])
            for x, y, index in batches(train_data, chunks,
                                       cfg['batch_episodes'], 'cpu'):
                belief = initial_belief(len(x), 'cpu')
                opt.zero_grad(set_to_none=True)
                losses = []
                valid = 0
                for t in range(index.shape[1]):
                    keep = torch.as_tensor(index[:, t] >= 0)
                    rows = int(keep.sum())
                    before = counter.macs
                    loss, state, manual = model.objective(
                        x[keep, t], y[keep, t], select_belief(belief, keep),
                        penalty)
                    # Recurrent direct GRU affine execution is not hooked.
                    if name == 'recurrent':
                        h = model.hidden
                        manual += rows * (9 * 3 * h + h * 3 * h)
                    train_macs += counter.macs - before + manual
                    losses.append(loss * rows)
                    valid += rows
                    merge_belief(belief, keep, state)
                loss = sum(losses) / valid
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.)
                opt.step()
                updates += 1
                seen += valid
                parameter_writes += sum(p.numel() for p in params)
        # Validation is inference only; counter changes here are excluded
        # from training work by measuring deltas inside the training loop.
        val = score(model, val_data, 'validation', cfg, seed, val_limit)
        metrics = summary(val)
        # Explicit discrete adaptation-cost optimisation over checkpoints.
        # Count dense forward plus approximate backward; divide by the
        # full training-frame count, not by validation or test size.
        n_train = sum(map(len, train_data.indices('train')))
        adapt = 3 * train_macs / (n_train * COST_UNIT)
        objective = (metrics['mse_norm']
                     + penalty * metrics['macs'] / COST_UNIT
                     + adaptation_penalty * adapt)
        history.append(dict(epoch=epoch, objective=objective,
                            training_observations=seen,
                            adaptation_forward_macs=train_macs,
                            adaptation_backward_macs_approx=2 * train_macs,
                            optimizer_updates=updates,
                            parameter_writes=parameter_writes, **metrics))
        if objective < best:
            best = objective
            selected = history[-1].copy()
            torch.save(model.state_dict(), out / 'model.pt')
            val.to_csv(out / 'validation.csv.gz', index=False)
    counter.close()
    pd.DataFrame(history).to_csv(out / 'learning.csv', index=False)
    meta = {'model': name, 'seed': seed, 'penalty': penalty,
            'adaptation_penalty': adaptation_penalty, 'steps': steps,
            'mapping': mapping, 'initial_run': str(initial_run) if initial_run
            else None, 'reset_learned': reset_learned,
            'config': cfg, 'data': train_data.provenance,
            'generator': gen_info, 'bank': bank_info,
            'parameters': parameter_count(model),
            'trainable_parameters': sum(p.numel() for p in params),
            'selected': selected,
            'training_seconds': time.perf_counter() - start,
            'actual_training_forward_macs': train_macs,
            'actual_total_forward_macs': train_macs + gen_info['forward_macs']
            + bank_info['forward_macs'],
            'actual_training_optimizer_updates': updates,
            'actual_training_parameter_writes': parameter_writes,
            'validation_episode_limit': val_limit,
            'python': platform.python_version(), 'torch': torch.__version__,
            'hardware': platform.platform(),
            'commit': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                     capture_output=True,
                                     text=True).stdout.strip()}
    # JSON null for metrics not defined for a particular mechanism.
    (out / 'run.json').write_text(json.dumps(finite_json(meta), indent=2,
                                             allow_nan=False))
    return meta



def finite_json(value):
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite_json(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value

def restore(run_path):
    path = Path(run_path)
    meta = json.loads((path / 'run.json').read_text())
    cfg = meta['config']
    gen = (None if meta['model'] in ('direct', 'recurrent')
           else GenerativeModel(cfg['generator_hidden']).requires_grad_(False))
    bank = None
    if meta['model'] == 'B_pretrained':
        bank = Specialist(120)
    if meta['model'].startswith('C') or meta['model'] == 'B_capacity':
        bank = nn.ModuleList(Specialist() for _ in NAMES)
    model = build_model(meta['model'], cfg, gen, bank, meta['steps'])
    model.load_state_dict(torch.load(path / 'model.pt', weights_only=True,
                                     map_location='cpu'))
    model.eval()
    return model, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--penalty', type=float, default=0.)
    parser.add_argument('--adaptation-penalty', type=float, default=0.)
    parser.add_argument('--config', type=Path,
                        default=ROOT / 'config/mechanisms.json')
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--steps', type=int)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    result = run(args.model, cfg, args.out, args.seed, args.penalty,
                 args.adaptation_penalty, args.data, steps=args.steps)
    print(json.dumps(result['selected'], indent=2))


if __name__ == '__main__':
    main()
