# CompNeuro engineering brief v0.1 | Sensory correction

25 December 2026. **REVISE before scaling.** This local development test
asks whether refinement improves first-return position error over a
recurrent estimate with the same calibrated correction. One correction
already accounts for most of the apparent benefit. Both approaches can
amplify misleading cues.

## Scope and provenance

SF-05 and DL-11 govern document authority. SF, DL, CN, RM, XP and SP are
the supplied 25 December revision 1.1 snapshots. CN-01, CN-03, CN-05–09,
XP-02 and RM-02–03 motivate the controls and stop rules. Six hashes match
the handoff. Contrary to START_HERE, RS identifies itself as revision 1.2
and already covers the [representation pilot](representation.md),
[diagnostic](mechanistic_validation.md) and [steering](steering.md).
Its SHA-256 is
`1e4e26d8967dc2c1733bda397a705c5c4f9297c9ad24e368a3462f267c012bec`
instead of the listed `57769586…`. Treat RS-04/04a/05/08 as unverified
context pending reconciliation. The historical representation and
diagnostic manifests and weights were absent locally. Their observations
remain REPORTED TEST. No numbered reference was changed.

## Development contract

Use [the pilot configuration](../config/correction_v01.json) over
[the base settings](../config/representation.json). From the checkout
root follow the [environment instructions](../README.md) and use a fresh
output directory. These were the commands for the recorded check.

```powershell
python -m pytest -q
python run_correction.py --out results/mechanistic_correction_v01
```

[The runner](../run_correction.py) uses the existing
[blackout generator](../diagnostic_correction.py) and
[training and manifest code](../run_representation.py). Each seed uses
parent zero of its own split-3 square draw. Training/development seeds
601/701 and 602/702 separate both sizes and trajectory streams before
fitting. These are development splits only. No checkpoint selection.

- Each independent training trajectory contributes one first-return
  window, cycling restored, continuous, missing. Evaluation pairs all
  five views of each path with shared sensor and motion noise. Misleading
  means an independent location (old ambiguous), remapped means unseen
  mixing (old unfamiliar). Neither appears during fitting.
- Frame 0 anchors displacement. Frames 1–2 have 0.035 m translation SD
  per axis, 3–5 have 0.18 m and frame 6 is stationary. The blackout hides
  3–5 except on continuous trials. Missing also hides 6. Sensor SD is
  0.025 in mixed feature units. The learner sees only a right-aligned
  9 × 8 prefix ending at 6, with two leading zero rows. Each row contains
  four masked features, visibility and noisy forward/left translation
  in metres plus yaw in radians. No future rows, condition, identity,
  wall size or true pose enter inference.
- [All learners](../correction_models.py) add the same form of trainable
  6-to-3 linear adjustment to odometry. Inputs are integrated pose and
  nominal SDs from the five translations and zero rotation. Fit the 2 × 4
  Jacobian J by regressing first-to-last cue change on true displacement
  using the 480 visible training pairs alone. For position p add
  `(cue_change - p J) G` on visible rows, where
  `G = Jᵀ (J Jᵀ + 2 sensor_variance / motion_variance I)⁻¹`.
  The analytic observer applies this once to raw odometry. It assumes
  independent Gaussian errors, aligned walls and a stable valid mapping.
  The rank and restored-error/variance gate checks development
  observability before fitting. Failure stops the run and retains evidence.
- The cache stores 720 training targets and 74-value keys (flattened
  prefix plus integrated x/y). It returns the first Euclidean nearest
  neighbour without feature scaling. The observer predicts position only.
  Neither reference has a trainable capacity match.
- Recurrent controls reset a single GRU per window. Hidden widths
  4/8/9/10/30 have 276/612/711/816/4176 parameters with linear readout.
  A (653) starts from adjusted pose and the last prior cue backprojection.
  B (4170) adds a learned 72–40–7 residual to that prior. Both refine
  three pose and four range values using the existing range generator
  and temporal pull. A executes the cap. B selects once from
  0/1/2/4/8/16 with a 12–16–6 network and clips to the cap. No state
  persists between windows.
- Train once per model and seed, Adam at 0.008 for 30 batches of 24,
  zero resource pressure. Use [spatial_loss](../train_representation.py)
  on nine means and nine log variances for pose, five normalised ranges
  and return bearing. Linear squared errors and circular errors include
  0.02-weighted likelihood terms. Exclude bearing within 0.05 m of start.
  The GRU trains directly, A with 16 coupled steps and B with expected
  loss across step choices. Supervision and order match. Exposure to the
  update during optimisation differs, limiting architectural attribution.
- Freeze weights. Cross caps 0/2/16 with no pose correction, one fixed
  correction after readout and correction inside each refinement after
  temporal pull. GRUs have only none/fixed. Fixed leaves other outputs
  unchanged. In-loop pose feeds the next pull and final readout, but the
  range gradient is independent of pose. Repeated use of the same
  innovation can act like a change in gain. No independent new evidence,
  online stopping or persistent map is demonstrated.

## Outputs and scoring

The manifest records source, settings, environment, command, duration,
state and file hashes. Each seed stores split metadata, windows, gate,
weights and training losses, elapsed time and forward MACs. The
[report](../correction_report.py) uses the following files.

- `windows.csv` records Euclidean displacement error and mean absolute
  error across four cardinal boundaries in metres, predictions, actual
  steps and cost components. Success means a finite output. Keep failed
  attempts and their costs. A blank cap is inapplicable. The analytic
  boundary error is undefined. `cells.csv` aggregates by seed.
- `contrasts.csv` gives cap 0 minus cap 16 error for each condition of
  interest, then restored minus missing, by matched window. Positive
  values favour selective correction. Incomplete quartets invalidate
  the seed contrast. `uncertainty.csv` uses SD and standard error across
  seed means. Windows are repeated measures.
- `matches.csv` compares full-cap models against controls within seed
  and condition. Deltas subtract the control. Separate exploratory flags
  use 10% of control parameters, 5% of control MACs and 0.05 m position
  error difference. Retain unmatched comparisons. These tolerances do
  not establish equivalence.
- Preparation costs 36 rotation MACs plus 18 for learned adjustment.
  Count dense and GRU products, 32 per executed range step, 16 per pose
  correction and 304 for B's budget including its residual even at zero
  cap. No routing, pretraining or adaptation. The analytic code executes
  both products even if masked. Cache search charges 720 × 74 squared
  differences as MAC equivalents, plus odometry. Cache setup costs
  25,920 MACs. Training counts every forward branch via hooks and manual
  products. Calibration, matrix setup, scalar operations, indexing,
  backward pass, optimiser, memory traffic and evaluation overhead lack
  MAC estimates. These counts cannot measure biological energy.

## Development evidence

**RS entry, 25 December 2026 | VALIDATED engineering and local simulation.**
On main at `77972e87c0a63249b90d676dd21dec5bbc0728e6` plus the source
hashes in the manifests, Windows 11, AMD64 Family 23 Model 113, one CPU
thread, Python 3.12.16, Torch 2.6.0+cpu, NumPy 2.3.5 and pandas 2.2.3.
The commands above used OMP and MKL thread counts of one.

1. Initial suite passed 124/124 in 45.06 s. See
   `results/mechanistic_correction_checks/`.
2. Pilot completed once in 6.38 s inside the runner. Both gates passed.
   Verified source and artefact hashes, all 9,600 window position errors,
   cap bounds, cost sums, 300 cell means, 810 sets of matching flags and
   12 seed contrasts. No nonfinite predictions.
   See `results/mechanistic_correction_v01/manifest.json`.
   Effective config SHA-256
   `26e4ce66b972d9a9b9f3c319a9da61c6390ace2f0eb6e96baae6f7608dcde260`.
   Window archive hashes begin `94747a6d` and `7b33e901`.
3. Pandas warned about concatenating missing values. The executed runner
   is preserved in `results/mechanistic_correction_source/run_correction.py`.
   Switched undefined numeric fields to explicit NaNs and tested that
   change without repeating the experiment. Final suite passed 125/125
   in 43.12 s. Both test directories contain manifest, log and status.
   Final evidence is in `results/mechanistic_correction_checks_final/`.
   Tests use synthetic fixtures and seeds in the hashed test sources.

Each cell below gives mean position error in metres for 601/602, 32
paired windows each. A and B use loop mode with cap 16. GRUs use fixed.

| Model | Continuous | Missing | Restored | Misleading | Remapped |
|---|---|---|---|---|---|
| A | .116/.128 | .336/.339 | .116/.128 | 1.428/1.344 | .727/1.020 |
| B | .116/.128 | .314/.301 | .116/.128 | 1.428/1.338 | .727/1.016 |
| GRU4 | .111/.127 | .321/.310 | .111/.127 | 1.331/1.259 | .689/.958 |
| GRU9 | .110/.127 | .318/.317 | .110/.127 | 1.332/1.260 | .687/.960 |
| Analytic | .113/.128 | .385/.382 | .113/.128 | 1.328/1.258 | .685/.955 |
| Cache | .388/.408 | .438/.446 | .434/.369 | .544/.463 | .431/.385 |

Selective gains were .221/.212 m for A and .196/.168 m for B (seed
SE .005 and .014 m). With one fixed correction the corresponding gains
were zero for A and .030/.007 m for B. B used four then two steps across
all conditions. Cap 2 had no effect on seed 602 relative to cap 16.

On restored trials A cost 1,414 versus GRU4's 1,438 MACs and B cost
4,302/4,206 versus GRU9's 4,363. Both corrected GRUs had slightly lower
position error. Restored boundary MAE was .401/.313 m for A, .214/.302
for B, .413/.546 for GRU4 and .303/.433 for GRU9. Capacity comparisons
also matched position within tolerance (A against GRU8/9, B against
GRU30). Only 76/810 comparisons matched compute, 180 matched capacity
and 414 matched accuracy. Cache and analytic costs were unmatched.

**Stop at development.** Additional steps saturated, cue validity did
not change B's step choice and unreliable cues caused harm. A matched
direct control weakens the need for iteration here. No ranking follows
from two seeds. Consider a separate history probe with identical endpoints
and different informative intervening evidence. No rotations, cross-family
transfer, final testing or independent model/parameter recovery ran.
Before scaling, freeze noise, budgets, seed plan, meaningful margins and
recovery criteria, then report independent confusion and parameter bias
(DL-10, XP-06). Synthetic contrast recovery alone cannot clear this gate.

**C remains diagnostic.** [Earlier interface checks](mechanistic_validation.md)
reported native/ideal/learned boundary MAE .306/.303/1.625 m, no downstream
benefit from forced access and 0/128 ordinary verification primary calls.
The competence and use prerequisites failed. Preserve the existing checks
and defer removal interpretation and expansion until both pass. Then
compare relevant and unrelated removal on history-required versus
current-sufficient trials with generalist, random, fixed and bypass controls.
See the separate [steering evidence audit](steering.md#archived-turn-audit).

## Proposed DL entry | 25 December 2026

For development under CN-01, CN-05–06 and XP-02, cross a single
training-calibrated endpoint update with frozen refinement caps and
retain the same update inside the loop as a separate intervention.
The earlier post-loop dose tied the number of corrections to K. That
confounds a better endpoint estimate with the benefit of iteration.
Alternatives include leaving the earlier coupling alone or adding a
learned reliability gate. The first retains the confound and the second
introduces another mechanism before direct sufficiency is assessed.
Keep all thresholds provisional under DL-10. No XP or SP change.
