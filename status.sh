#!/bin/bash
set -eu
python - "${1:-results/pilot}" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1])
jobs=json.loads((p/'manifest.json').read_text())['jobs']
incomplete=[]
for i,job in enumerate(jobs):
    root=p/f'job-{i:04}'
    if not (root/'done.json').exists():
        incomplete.append(i)
        if root.exists():print(i,job,'last complete',max((v.name for v in root.glob('p[0-9]*')),default='none'))
print(len(jobs)-len(incomplete),'of',len(jobs),'complete')
print('Pending or incomplete:',incomplete)
print('Analysis:',(p/'analysis/figure4.png').exists())
PY
