"""Generate independent geometry/width challenge data without editing v2.

Width-only retains parent centerlines and feature placements. Geometry-only
changes the RNG seed while preserving width design. Both changes each.
Evaluate held-out partitions only; never use challenges to select models.
"""
import argparse
import hashlib
import json
from pathlib import Path

from make_benchmark import generate
from spatial_data import DEFAULT_DATA

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['width', 'geometry', 'both'],
                        required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((ROOT / 'config/benchmark.json').read_text())
    source_hash = hashlib.sha256((DEFAULT_DATA / 'targets.csv').read_bytes())
    cfg['challenge'] = {'kind': args.kind,
                        'reference_targets_sha256': source_hash.hexdigest()}
    cfg['version'] = '3.0-challenge-' + args.kind
    if args.kind in ('geometry', 'both'):
        cfg['seed'] += 1701
    if args.kind in ('width', 'both'):
        cfg['base_widths_m'] = [1.4, 2.8]
        cfg['door_widths_m'] = [.7, 1.0]
        # Preserve the original absolute lateral offsets (0.24 m).
        cfg['replay_offset_fractions'] = [0., -.24 / .7, .24 / .7]
    args.out.mkdir(parents=True, exist_ok=False)
    result = generate(cfg, args.out)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
