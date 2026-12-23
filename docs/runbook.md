# CompNeuro 0.4 | Pilot and CETUS runbook

See [the updated local diagnostic](recovery.md) before running any scheduler jobs.

**Historical v0.4 commands.** This package includes a
working pilot and a candidate factorial plan. The confirmation gate is closed.
See [results and blockers](pilot.md), [methods](navigation_methods.md) and
[the supplied specification](protocol_v1.md). No human data are used.

## Upload to the existing repository

Extract the source ZIP. From the directory containing the extracted folder,
clone the existing remote into a fresh second folder. The ZIP includes the
remote Python ignore rules and project-specific exclusions. These commands
preserve the remote history and do not delete files.

```bash
git clone https://github.com/rchia16/comp-neuro-maze.git checkout
cd checkout
git rev-parse HEAD
# Expected 91837947c09b14ee0aad12c56eff656497d6cde6. If newer, inspect changes first.
cp -R ../comp-neuro-maze/. .
git add .
git diff --cached --stat
git diff --cached --check
git commit -m "Retain supervised benchmark and add FLEX navigation pilot"
git push origin main
```

Keep the separate pilot evidence archive outside the checkout. The destination
is public. Review the staged files before publishing. Do not add private data,
generated checkpoints or personal configuration.

## Install

Use a shared, writable checkout and Linux x86-64 Python 3.12 for the tested
CPU stack. No GPU, external dataset or AudioMaze installation is required.
Choose the site-approved Python environment on CETUS. If package downloads
are restricted, prepare the environment or wheelhouse on an allowed host.
Run substantial work on compute nodes only.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r config/tested-cpu.txt
python -m pip install -e '.[model,test]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q
```

The constraints capture the main tested dependencies. They are not a
complete transitive lockfile. Experiment 2 uses POSIX file locks. For a Mac
install the project extras with native PyTorch in place of the Linux wheel.

## Independent local runs

```bash
# Experiment 1, fresh checkout only. Keep any previous benchmark.
python make_benchmark.py
python compare_models.py --smoke --out results/local_smoke
python analyze_results.py results/local_smoke
python plot_results.py results/local_smoke

# Experiment 2, all pilot jobs then analysis
python experiment2.py --config config/pilot.json --out results/pilot
bash status.sh results/pilot
python analyse_flex.py results/pilot

# Inspect proposed plans without training
python experiment2.py --config config/development.json --out results/dev --plan
python experiment2.py --config config/campaign.json --out results/confirm --plan
```

## CETUS PBS Professional

UTS documents [PBS](https://cetus.hpc.uts.edu.au/pbs/) and
[job submission](https://cetus.hpc.uts.edu.au/pbs/job_scripts/).
Run from the shared checkout root. The submitter uses .venv/bin/python by
default. For an existing environment export PYTHON_BIN as its absolute Python
executable. Keep paths free of commas and whitespace. Choose a new output
path for each different revision or configuration.

```bash
bash submit.sh pilot results/cetus-pilot
qstat -t -u "$USER"
cat results/cetus-pilot/pbs.ids
bash status.sh results/cetus-pilot
# After reviewing the pilot on CETUS
bash submit.sh development results/cetus-dev
```

The array runs one independent job per index, one CPU, 5 GB and two hours per
job. A dependent report job requests 32 GB. These are proposed requests.
Test a single index first if site limits are unknown. The submission command
prints both IDs. Use qstat -f with the quoted ID for details. Read the merged
PBS stdout/stderr in the submission directory. Logs show job, checkpoint
percent and elapsed worker seconds. Validate queue permissions, limits,
filesystem locking and environment visibility on CETUS. No live PBS
submission has been made. The two queue calls were checked with a mock.

If an array member fails, inspect its PBS log and status. After it exits,
resubmit that index. Once all members are complete, resubmit the report if
the dependency was cancelled or held. Replace 3 with the affected index.

```bash
INDEX=3 bash submit.sh pilot results/cetus-pilot
export DEST=results/cetus-pilot ACTION=report PYTHON_BIN="$PWD/.venv/bin/python"
qsub -l select=1:ncpus=1:mem=32gb -v DEST,ACTION,PYTHON_BIN cetus.pbs
unset ACTION
```

A completed job is skipped. Each atomic checkpoint contains weights, Adam
state, moving baseline and exposure. Episode randomness is indexed by seed
and exposure. A partial checkpoint restarts from the last completed one.
A nonblocking lock prevents two writers for one index. A manifest mismatch
stops execution. Keep the checkout unchanged until all jobs have ended.
Use the same software environment on resume.

## Confirmation gate

The 800-job plan is a candidate, not an approved power calculation. The
submission and worker both check for a review file named approval.json in
the output directory with validated_study equal to the manifest study_hash.
It is intentionally absent. A matching hash records an investigator's
decision and does not validate science. Before authorising, address the
limitations in pilot.md, replicate binding and learning on development data,
freeze the early stage, resource references, margins and comparisons, justify
seed counts, verify local scheduler limits and test report memory on a
representative subset. Regenerate the plan after any source/config change.
Only after that review would the command be
`bash submit.sh campaign results/confirm`.

## Output map

- manifest.json lists jobs in array-index order, effective config, source
  digest, available Git revision, Python, Torch and NumPy versions.
- fixtures.jsonl contains the shared template geometry. Join trials using
  manifest_hash. The trial record supplies the episode-specific metadata.
- job-NNNN/pPPP contains state.pt, train.jsonl, trials.jsonl.gz,
  trace.jsonl.gz, decoders.json and transfer.jsonl.gz. The final checkpoint
  also contains components.jsonl.gz. R/H traces include every action, pose,
  feature, hidden vector, route and cost breakdown. Set all_traces before
  planning for the other interventions. Only load trusted checkpoints.
- analysis contains curves.csv, contrasts.json, intervals.json, secondary.csv,
  shortcuts.json, model_recovery.json, predictions.csv and figure1–4.png.
  The predictions are model outputs for later freezing. No human comparison
  is fitted. Rebuild with python analyse_flex.py followed by the output path.
- The trial-level report loads records into memory. At full scale, benchmark
  memory, walltime and disk first. Split reporting by model if necessary.
