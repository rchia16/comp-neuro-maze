# Verification | v0.2 mechanism-first revision

## What changed
- Flattened our own main scripts and helper modules into the repository root; removed `src/` and our `scripts/` folder. Kept upstream repository layout unchanged.
- Replaced the required auditory feature stream with modality-neutral normalized mixed spatial features. The earlier pulse-rate functions remain in `auditory_encoding.py`, as an optional adapter only.
- Separated input observations and ground-truth targets/layouts to reduce accidental target leakage. IDs, family and split are not model inputs. The benchmark remains a teacher replay, not navigation or a full map-learning experiment.
- Prioritized reproducing Pybrid and Zhang in their original domains; deferred auditory/EEG linkage until after mechanism testing. Updated the research goal, model sequence, source priorities and instructions.

## Executed in this revision
- `python make_benchmark.py`: success, 60 maze variants, 180 episodes, 11,082 observations. Both M/W are held out together. Known inverse reconstructs noiseless capped ranges. Under illustrative abstract feature noise, known-mapping uncensored MAE is approximately 0.106–0.112 m across splits. This is a mathematical sanity check, not model learning, human behavior, or a comparable auditory result. See `benchmark_summary.json`.
- `python -m pytest -q tests`: 4 passed (abstract inverse and alternative mapping; optional auditory inverse; polygon/ray and split integrity; aligned width).
- CSV check: 11,082 aligned observation/target rows; unique episode/frame keys; input whitelist contains no truth columns.
- `python download_data.py --list` and `python preprocess_data.py`: success, external datasets explicitly absent. No external data downloaded in this revision.
- `bash -n reproduction/fetch_upstream.sh`: syntax check passed.

## Prior verification and blockers
Original v0.1 checks included workbook export, safe ZIP extraction, rejection of path traversal, and attempted external download / Pybrid clone. The earlier downloads and clone failed due to network restrictions. The original pinned upstream revisions were inspected via the GitHub connector; numerical reproduction was not performed. This revision has not retried remote acquisition. Source codebooks, legacy environments and external preprocessing remain unverified. No write to the user's `/projects/BLVMob/comp-neuro` volume and no GitHub remote creation/push. The new mapping, sample counts, parent holdout, and geometry are proposed engineering defaults. They can be changed before training and then frozen/versioned. No A/B/C training, map inference, closed-loop navigation, or biological energy estimates are claimed.

- Python compilation passed. An alternate-mapping smoke test generated identical targets and layouts (SHA256 verified) with different observations.

## v0.2.2 | Balanced variable-width extension

- Preserved the 60 original parent centerlines and their split memberships.
  The original v2 uniform-width CSV and JSON files are retained unchanged.
  Verified their SHA256 hashes against the original summary.
- Crossed each parent with four profiles: uniform, narrowing, widening,
  and doorway. Generated 240 maze variants, 720 teacher replay episodes,
  and 44,328 aligned observations/targets (11,082 per profile).
- Balanced the two base widths, two doorway apertures, and two feature
  locations marginally within each shape and split. The first eight
  parent settings cross all three factors. Two-parent validation and
  test-parent sets are not full factorial.
- Used shared teacher poses, fixed absolute lateral offsets and paired
  noise for each parent. Verified exact paired motion/pose equality and
  unique, aligned observation/target keys across the complete output.
- Validated all polygons, intended local widths, area changes, side-ray
  clearance, split membership and rejection of invalid profiles.
- `python -m pytest -q`: 7 passed, including three new regression tests.
- Generated the full alternate `mixed_linear` benchmark separately.
  Layout and target hashes matched the default mapping; observation
  hashes differed, as intended.
- The new benchmark writes to `data/synthetic/variable_width_v1/`.
  Incompatible existing configurations are rejected by the CLI.
- No external data, upstream reproduction, learned model training or
  biological energy evaluation was performed. Three-ray teacher replays
  are not closed-loop navigation. Doorway and taper lengths and apertures
  differ, so an abruptness-only inference requires a matched contrast.
- No GitHub push or write to the user's project volume was performed.

## v0.3 | Mechanistic implementation and engineering checks

Release code adds the direct and recurrent estimators, A/B/C, resource
penalty, frozen primitive banks and controls, training/selection runner,
perturbation and remapping evaluation, RDMs, map probes and a separate
closed-loop grid sandbox. See `implementation.md` for scope and assumptions.

### Executed checks

- Original v2 uniform and paired datasets verified against their saved
  SHA256 digests. No edits to geometry definitions or original datasets.
- `python -m pytest -q`: 17 passed, including seven original tests and
  ten new checks of explicit PC gradients, actual dense path accounting,
  resource-penalty gradients, split/noise pairing, matched pretraining,
  frozen banks, direct/recurrent costs, motion, memory and navigation.
- Width challenge generation completed; all 240 parent-variant centerlines
  match the reference; widths and apertures differ. Challenge files are
  reproducible locally. Final challenge outcomes were not scored.
- Original Pybrid fetch retry failed: `Could not resolve host: github.com`.
  No original MNIST/Pybrid or Zhang/Dryad reproduction is claimed.

### Actual training and evaluation runs (not confirmatory)

`results/release_smoke_s0/validation_summary.csv` contains 13 completed
runs at commit `fe30ab4` (one seed, two target epochs, three calibration
passes, eight validation episodes). Direct estimators received the same
labelled calibration rows/epochs as the observation generator. The wider
sweep was interrupted by the execution limit; `B_compute` and the rest
of its scheduled conditions were not completed in this sweep. Completed
zero-penalty conditions are retained; no final held-out scores were used.

Illustrative mean range error and executed dense MACs per observation:

| Model | MAE (m) | MACs |
| --- | ---: | ---: |
| Direct | 0.263 | 288 |
| Recurrent | 0.368 | 2448 |
| A, 12 max updates | 0.381 | 987 |
| B | 1.604 | 860 |
| C specialised | 1.462 | 2013 |
| C generalist | 1.470 | 2012 |
| C random | 1.456 | 2006 |
| C unrelated | 1.496 | 2011 |
| C fixed | 1.415 | 1969 |
| B capacity | 1.171 | 4225 |
| B pretrained monolith | 1.280 | 3626 |

The direct model is strongest among the above short-run local estimates.
Specialised C does not outperform the random-module control. B/C have
very limited target-task training (about 380 observations), different
architecture and learning costs; these values do not establish a general
mechanism ranking. The full scientific grid has not been run.

`results/two_seed_penalty_smoke/` contains eight completed B/C runs with
two independent seeds, lambda 0/0.02, a single target epoch, one generator
calibration pass, eight short training windows and five primitive updates
per slot. Seed 0: B MACs 811 -> 810, C 1985 -> 1965. Seed 1: selected
checkpoints gave no change at this resolution (B 838, C 2070). Thus the
penalty is wired into the objective but no consistent empirical strategy
change is established. No generalisation or automaticity claim follows.
Both sweeps preserve configurations, actual run metadata and frame data.

Other engineering checks: C route exclusion and zero-output ablations
executed on two validation episodes with noise/remapping; the sequential
B probe executed on one out-and-back validation maze; the remapping warm
start ran one target epoch. Both direct policy types trained for one epoch
on two teacher trajectories and executed ten evaluation decisions. An
oracle grid trial reached both goals at shortest path length. The short
Bayesian trial reached the initial goal but not the relocated goal in 40
steps. These were smoke tests of code paths, not scientific comparisons.
Older pre-release engineering runs used initial, unmatched calibration
exposure and are not part of the reported matched smoke table.

### Remaining validation and limitations

- Reproduce the published models on the original tasks after obtaining
  source archives, dependencies and data; no external data retrieved.
- Run and freeze the full five-seed penalty/control grid, including
  adaptation penalty, adequate training, budget matching and seed-parent
  statistical comparisons. Smoke data are not power or effect-size
  evidence. Do not tune final test partitions. Actual full physical
  arithmetic/memory traffic and metabolic energy remain unmeasured.
- Validate every specialist's independent primitive skill and full
  remapping controls, run final geometry challenges and inference
  ablations, including combinations of width features in one polygon.
- Sequential map integration is shared and hand-designed, not learned
  end-to-end. Grid navigation is separate from original continuous
  polygons and has different supervision between policy/representation
  agents. A scientifically matched H6 comparison remains outstanding.
- No human model fit, anatomical assignment, EEG/fMRI validation, or
  remote GitHub push/project-volume installation has been performed.
