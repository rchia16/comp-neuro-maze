#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="${1:-results/local_recovery}"
for stage in pilot repeat; do
  config=config/recovery.json
  if [[ $stage == repeat ]]; then config=config/recovery_repeat.json; fi
  python recovery_pilot.py --config "$config" --out "$out/$stage" --workers "${WORKERS:-5}"
  python analyse_recovery.py "$out/$stage"
  python branch_check.py "$out/$stage"
done
if [[ -n "${2:-}" ]]; then
  python audit_recovery.py "$2" "$out/audit"
  python pilot_report.py "$out/pilot" "$out/repeat" "$out/audit" "$out/summary"
fi
