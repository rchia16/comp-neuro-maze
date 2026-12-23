#!/bin/bash
# Run from the root of a shared checkout.
set -euo pipefail
set -- "${1:-pilot}" "${2:-}"
case "${1:-pilot}" in
 pilot|development|campaign) CONFIG="config/$1.json" ;;
 *) echo 'Use bash submit.sh pilot|development|campaign [output]' >&2; exit 2 ;;
esac
DEST="${2:-results/$1}"
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"
export DEST CONFIG PYTHON_BIN
count=$("$PYTHON_BIN" experiment2.py --config "$CONFIG" --out "$DEST" --plan)
if [[ "$1" == campaign ]]; then
 "$PYTHON_BIN" - "$DEST" <<'PY'
import json,sys,pathlib
root=pathlib.Path(sys.argv[1])
if not (root/'approval.json').exists() or json.loads((root/'approval.json').read_text())['validated_study']!=json.loads((root/'manifest.json').read_text())['study_hash']:
    sys.exit("Confirmation locked. See docs/runbook.md")
PY
fi
if [[ -n "${INDEX:-}" ]]; then
 export INDEX
 qsub -v CONFIG,DEST,PYTHON_BIN,INDEX cetus.pbs
 exit
fi
id=$(qsub -v CONFIG,DEST,PYTHON_BIN -J "0-$((count-1))" cetus.pbs)
echo "$id" | tee -a "$DEST/pbs.ids"
export ACTION=report
qsub -l select=1:ncpus=1:mem=32gb -v DEST,PYTHON_BIN,ACTION -W "depend=afterok:$id" cetus.pbs | tee -a "$DEST/pbs.ids"
