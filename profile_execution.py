"""Optional CPU operator profiler for one actually executed inference path.

PyTorch reports operator FLOP estimates and allocated bytes, not all
arithmetic or physical memory traffic. Profiling overhead is not latency.
Use the unprofiled evaluation timing for comparative inference latency.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from spatial_belief import initial_belief
from spatial_data import DEFAULT_DATA, load_replays
from train import restore, seed_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    model, meta = restore(args.run)
    seed_all(meta['seed'])
    data = load_replays(args.data)
    idx = data.indices('validation')[0][:16]
    x = torch.from_numpy(data.x[idx])
    belief = initial_belief(len(x), 'cpu')
    args.out.mkdir(parents=True, exist_ok=False)
    with torch.no_grad():
        model.infer(x, belief)
        with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU],
                record_shapes=True, profile_memory=True,
                with_flops=True) as prof:
            result = model.infer(x, belief)
    records = []
    for item in prof.key_averages():
        records.append({'operator': item.key, 'calls': item.count,
                        'self_cpu_us': item.self_cpu_time_total,
                        'profiler_flops_estimate': item.flops,
                        'self_allocated_bytes_net':
                            item.self_cpu_memory_usage})
    pd.DataFrame(records).to_csv(args.out / 'operators.csv', index=False)
    (args.out / 'summary.json').write_text(json.dumps({
        'model': meta['model'], 'observations': len(x),
        'ledger_macs': int(result['cost'][:, 0].sum()),
        'note': 'Profiler allocations are not memory traffic.'}, indent=2))


if __name__ == '__main__':
    main()
