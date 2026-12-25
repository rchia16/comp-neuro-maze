Archived README from 77972e8, 25 December 2026. See the [current guide](../README.md).

# Experiment 2 | Continuous steering development

The [v2 pilot](steering.md) implements an abstract engineering test
alongside the historical pilots. The auditory comparison and confirmatory
campaign remain pending. From the root in the comp-neuro Conda environment
run the following commands with a fresh output path.

```powershell
conda activate comp-neuro
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m pytest -q
python run_steering.py --smoke --model B --out results/steering_example
```

The output includes the plan, validated key sequences, model states,
trial rows, replay logs and six descriptive figures. Experiment 1 retains
its independent commands and dependencies below.

# CompNeuro Maze | Targeted mechanistic validation

The [diagnostic audit](mechanistic_validation.md) reports the
[requested checks](targetted_mechanistic_validation.md) on odometry,
sensory correction and specialist transfer. With the model and test
extras installed, run from the repository root.

```bash
python run_mechanistic.py
```

Each run creates a fresh `results/mechanistic_*` folder. It checks
observability first, reuses local pilot weights when present and runs
only the selected fresh-seed verification contrasts. Use `--pilot-only`
to omit verification. No navigation, grid analysis or job submission
is included.

# CompNeuro Maze | Representation-first development

The [governing specification](CompNeuro_Representation_First_Implementation.md)
defines a separate local study. See the [pilot audit](representation.md)
for development gates, measurements, limitations and evidence files.
Autonomous Experiment 2 and CETUS confirmation remain suspended.

Use the existing Python environment with the model and test extras, or
install them with the original setup below. Run from the repository root.

```bash
python -m pytest -q
python run_representation.py
```

The runner prints a fresh directory under `results/representation_*`.
It stops on failure of either scientific prerequisite. No server job,
final-test evaluation or automatic expansion follows. The v0.4.1 and
Experiment 1 commands below are historical, independent entry points.

# CompNeuro Maze | v0.4.1

**Local recovery rerun complete.** More starts resolved the exact primary
floor and ceiling effects. The six policies remain difficult to identify
from behaviour. The 800-job campaign remains locked.

- [Current results, protocol and replication](recovery.md)
- [Git upload and environment setup](runbook.md)

After installation, run the local diagnostic from this directory.

```bash
python -m pytest -q
bash rerun_recovery.sh
```

This runs both new seed panels. The old engineering pilot below is kept
for comparison. Neither submission to CETUS nor a Git push is required.

## Historical v0.4 engineering pilot

**Can practice reduce processing demands while preserving responses to
unexpected changes?** Experiment 1 measures supervised spatial estimation.
Experiment 2 trains navigation policies from episode returns. It evaluates
the same frozen agents under independent computational restrictions.

**Pilot release. Confirmation remains locked.** The software produced all
four figures. The small pilot did not distinguish the mechanisms.

- [Start here – Git upload, environment and CETUS](runbook.md)
- [Pilot results, timing and outstanding work](pilot.md)
- [Implemented methods and limitations](navigation_methods.md)
- [Requested comparison protocol](protocol_v1.md)

After installation, run these from the checkout root.

```bash
python -m pytest -q
python experiment2.py --out results/pilot
bash status.sh results/pilot
```

The independent Experiment 1 commands below are retained from v3.
Generated data and results are excluded from Git. Regenerate the benchmark
on a fresh checkout before running the supervised experiment.

## Experiment 1 | BLVMob

**Research question:** Under what conditions does learning reduce the computational cost of constructing and updating spatial representations, and does adaptive reuse of previously learned spatial computations provide an additional advantage?

This is a mechanism-first study, motivated by sensory augmentation but not an attempt to simulate the exact human auditory experiment. The computational environment uses synthetic L/M/W/S/U mazes as a controlled spatial task. The sensory observation function is modality-neutral by default; an auditory adapter is optional for later experiments. A maze replay is not an agent navigation result, and this benchmark does not replicate the original AudioMaze apparatus.

## Historical research sequence

1. Reproduce the original standard and hybrid predictive coding results in Pybrid on MNIST. Reproduce Zhang et al.'s modular navigation analysis on its original tasks and checkpoints. No auditory adaptation is required for either reproduction.
2. Isolate iterative versus amortized inference on a controlled spatial estimation task using the same abstract observations, generative model, training information and accuracy criterion.
3. Extend to sequential spatial belief construction: integrate observations over movement, estimate pose and local/global layout, and generalize beyond familiar views and maze families. Add noise, ambiguity and revisits to distinguish map inference from trivial path integration or cue lookup.
4. Test whether access to pretrained spatial computations adds value beyond equally pretrained generalist or irrelevant modules. Compare learning, error and actual executed cost; verify that benefits are specific to the relevant computations.
5. Evaluate navigation using a shared controller with matched goals and access to observations. Compare with reactive and Bayesian map-based baselines. Relate model predictions to human behavior and EEG/fMRI only later; add an auditory observation adapter if useful.

See [research design](research_goal.md), [energy accounting](energy.md), [dataset priorities](datasets.md), and [reproduction instructions](../reproduction/README.md).

## Repository layout

See [AGENTS.md](../AGENTS.md) for coding, research and contribution conventions.

```text
comp-neuro/
  AGENTS.md             # coding and research conventions
  README.md
  download_data.py       # acquire explicitly selected public datasets
  preprocess_data.py     # inventory and basic file preprocessing
  make_benchmark.py      # generate shared synthetic spatial observations
  geometry.py            # maze geometry and teacher trajectories
  observations.py        # modality-neutral synthetic observation functions
  auditory_encoding.py   # optional future adapter (not used by default)
  pyproject.toml
  config/                # settings and dataset sources
  data/                  # raw, processed, synthetic; local only
  docs/                  # hypotheses, datasets, costs, citations, verification
  reproduction/          # upstream fetch and reproduction instructions
  tests/                 # checks
  results/               # logs and checkpoints; local only
```

The v0.3 implementation adds these root modules and scripts:

```text
  model_direct.py        # MLP / GRU estimators and direct policies
  model_a.py             # hierarchical iterative predictive coding
  model_b.py             # amortised inference and adaptive refinement
  model_c.py             # routed frozen specialist bank
  pretrain_modules.py    # independent primitive training and controls
  spatial_data.py        # shared replay preparation and parent splits
  spatial_belief.py      # relative motion and temporal warm-start
  spatial_map.py         # occupancy and approximate particle belief
  resource_cost.py       # executed dense work and logical access counts
  train.py               # train and select on validation only
  compare_models.py      # factorial penalty/control/seed sweep
  evaluate.py            # frozen evaluation, ablations, spatial RDMs
  adapt_mapping.py       # equal-exposure remapping adaptation
  challenge.py           # independent width/layout challenges
  analyze_results.py     # matching, Pareto and paired uncertainty tools
  plot_results.py        # reproducible validation plots
  sequential.py          # out-and-back replay and map metrics
  navigation.py          # separate closed-loop branching grid sandbox
  profile_execution.py   # optional CPU operator profiling
```

See [implementation and limitations](implementation.md) and
[prospective hypotheses](mechanistic_hypotheses.md). The original
upstream reproductions remain separate and still need to be executed.

## Original Experiment 1 setup

Use Python 3.10+ on the research machine with the project volume mounted. Each original publication requires its own compatible legacy environment.

```bash
cd comp-neuro-maze
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,model]'
# Optional external dataset import: pip install -e '.[preprocess]'
python make_benchmark.py
python -m pytest -q
python download_data.py --list
bash reproduction/fetch_upstream.sh
```

For Pybrid, obtain its original MNIST data using the documented commands in `reproduction/README.md`. For Zhang et al., acquire the author-provided Dryad archive manually (5.25 GB), place it in `data/raw/zhang/`, and follow the reproduction instructions. These are higher priority than auditory/EEG datasets for the mechanism study. To inspect a small external behavioral dataset later:

```bash
python download_data.py --ids dodsworth
python preprocess_data.py --ids dodsworth
```

No source data are included except the generated synthetic benchmark. Raw files and third-party archives remain local. Acquisition and preprocessing preserve provenance and report missing files/failures. Scientific variable adapters require inspecting the actual codebooks.

## Benchmark inputs and targets (v2.2)

The default benchmark crosses 60 parent layouts (12 per L/M/W/S/U shape)
with four width profiles. Uniform corridors remain the matched control.
All four profiles of a parent stay in the same data split. M/W remain
held out together as the zigzag family. See the [research design](research_goal.md)
for the limits of this paired design.

| Profile | Width and placement |
|---|---|
| Uniform | Baseline width: 1.6 or 2.4 m |
| Narrowing | Taper to baseline minus 0.4 m, then return |
| Widening | Taper to baseline plus 0.4 m, then return |
| Doorway | Abrupt 0.8 or 1.2 m aperture, then return |

Tapers are 1.8 m long (0.65 m ramps); doorways are 0.7 m long. Features
are centered 2 m from the entrance or exit on a straight segment. Each
shape and split balances the two baseline widths, two aperture widths,
and entrance/exit placements marginally. The eight training parents per
training shape cross all eight combinations. The two-parent validation
and test-parent splits cannot independently estimate every interaction.
The values are simulation settings, not accessibility specifications.

Each parent has three teacher replays at fixed lateral offsets of 0 and
+/-0.24 m, shared exactly across the four profiles. Noise draws are paired
across profiles as well. The fixed offset scale does not depend on the
particular doorway width. Geometry, width profile and feature location
are analysis targets, never model input features.

Outputs default to `data/synthetic/variable_width_v1/`:

- `observations.csv`: noisy dimensionless features and body-relative
  motion, unchanged input columns. Episode ID, frame and split are keys,
  not model inputs.
- `targets.csv`: true capped ranges, pose, family, parent and profile
  labels, nominal profile width and feature-region flag. Nominal width
  is not the actual lateral ray span at bends.
- `mazes.json`: true polygons, shared parent ID, unique maze ID, baseline
  width and feature parameters. Use `parent` for split/grouping and
  `maze_id` for the individual width variant.
- `summary.json`: counts, per-condition/per-split inverse-check errors,
  effective configuration and file hashes.

The previous uniform-width dataset remains at `data/synthetic/` if
present. It is not overwritten by default. For the alternative mapping:

```bash
python make_benchmark.py --mapping mixed_linear \
    --out data/synthetic/variable_width_linear
```

The abstract features are not audio or neural activity. Three rays
may not reveal a doorway ahead until the model approaches it; predicting
unobserved geometry requires memory, uncertainty and richer probes in a
later stage. Replay is not closed-loop navigation. Compare matched
parent/profile pairs and report feature-region as well as whole-maze
outcomes: a short doorway occupies fewer frames than a longer taper.
Do not interpret taper-versus-doorway performance as a pure effect of
abruptness; aperture and feature length also differ.

## Run the mechanistic experiments

From the repository root after installing the `model` and `test` extras:

```bash
# Short engineering check; do not use as a scientific result.
python compare_models.py --smoke --out results/local_smoke
python analyze_results.py results/local_smoke
python plot_results.py results/local_smoke

# Full proposed five-seed factorial grid (validation selection only).
python compare_models.py --out results/local_factorial
python analyze_results.py results/local_factorial
python plot_results.py results/local_factorial

# Single-model run; penalty 0 is the architecture-only control.
python train.py --model B --penalty 0.01 --out results/B_example
python train.py --model C --penalty 0.01 --out results/C_example
python evaluate.py results/C_example --out results/C_validation --ablations
python adapt_mapping.py results/C_example --out results/C_adaptation
python sequential.py --run results/C_example --out results/C_revisit

# Challenge datasets are not used for tuning.
python challenge.py --kind width --out data/synthetic/challenge_width
# Only after freezing hypotheses, settings and validation matches:
python evaluate.py results/C_example --out results/C_width_test \
    --data data/synthetic/challenge_width --challenge \
    --splits test_parent test_family

# Independent closed-loop sandbox (not original continuous maze task).
python navigation.py --train-policy reactive --out results/reactive
python navigation.py --train-policy recurrent --out results/recurrent
python navigation.py --policy results/recurrent --out results/rec_nav
python navigation.py --run results/C_example --out results/C_nav
python navigation.py --bayesian --out results/bayes_nav
python navigation.py --oracle --out results/oracle_nav
```

Do not reuse an existing output path; runs are immutable by default.
Use `--resume` with the same sweep configuration after an interruption.
Completed run files are retained; incomplete directories are archived.
Use a fresh directory for scientific changes or a different code revision.
Store checkpoints, metrics and configs locally. The smoke release
records engineering runs, not fitted human results. The full grid and
final held-out tests are intentionally not run during development.

## Historical v0.3 status

- Implemented: local A/B/C and direct estimators, resource objectives,
  specialist controls, learning curves, discrete executed-cost ledger,
  perturbations, ablations, remapping, validation matching, RDM export,
  sequential occupancy/revisit probes, and closed-loop grid sandbox.
- Implemented infrastructure is not a demonstrated mechanistic result.
  Scientific model comparison, exact upstream reproduction, full
  factorial experiments, continuous closed-loop geometry, matched
  navigation supervision and human/EEG/fMRI validation remain open.
- See [verification](verification.md) for actual runs and blockers.
