# Model recovery audit and local rerun | v0.4.1

**Decision.** Keep the 800-job campaign closed. The revised local experiment
resolves the coarse primary measurement. It does not reliably identify the
six generating policies. The causal checks show why more trials alone will
not solve that problem. No CETUS or human results were used.

## What failed in v0.4

The original score was the closest mean success vector among six policies,
leaving out an entire seed at once. Each candidate mean was one other run.
Every input probability was 0, 0.5 or 1. At p = 0.5 two independent trials
have a 50% probability of a unanimous response. Requiring all eight cells
to be interior is therefore an especially severe diagnostic. The actual
cells share randomness and are correlated.

The replay reproduced all 288 component probabilities exactly. Of 96
primary cells, 39 were zero and 27 were one. Of 12 nearest-centroid
predictions three tied and nine missed outright. There were zero successes
on both unchanged branching templates and FLEX8 in the original comparison.
The two branch controls were duplicates by construction. These 12 constant
dimensions out of 24 supplied no information to the distance calculation.
Permuting the matches between the two seed sets exhaustively gave zero
unique correct calls in 160 of 720 assignments. The original result alone
was weak evidence about identifiability.

### Frozen-weight measurement check

Reuse the original 24 early/late checkpoints, one original layout and both
sides. Replaying 32 times per side per cell removed all exact primary
extremes. The independent evaluation schedules gave 2/12 recovery. Using
one common schedule across seeds gave 3/12. The latter is a sensitivity
check only. The original branch control remained below 2% success on
average in both. These changes do not require retraining.

## Revised design

This is a separate diagnostic experiment retaining the v0.4 campaigns and
all six native policies. It does not change the locked confirmatory protocol.
One calibration seed (70) informed the engineering choices. The pilot uses
seeds 201–208 and the repeat uses fresh seeds 301–308. Each seed trains all
six policies. No result from the repeat was used to choose its settings.

- Collect 128 starts per model, seed, checkpoint, template, probe and cap.
  The mixed panel crosses four variants with two sides and 16 stochastic
  starts. These are repeated observations, never independent trained agents.
  Use the same schedules across policies within each seed, early and late,
  unrestricted R and capped H, control and change, and FLEX7 and FLEX8.
  Schedules differ between seeds. The two branch controls are deliberately
  paired. The original 24-component score retains them for comparability.
  The nonduplicated and richer analyses remove the second copy.
- Keep 12 seconds, 0.5 m steps, 0.5 s decisions, 334 MACs for H, reference
  1,338, lambda 0.01, the five actions and the same navigation loss.
  Compare original and mixed layouts with the same frozen trained policies.
  The legacy panel uses 64 repeats per side. The panels have different
  draws, so this is a comparison of means, not matched individual draws.
- For local segments, mix 6, 8, 10 and 12 cells after the anchor with a
  range of gate locations. For branches, mix 5, 7, 9 and 11 cells. The
  branch task ends at a common downstream cross-section on any traversable
  lane, removing a return to a single central square. The goal set is
  identical for both alternatives within a pair. The shortest available
  route through the new opening saves two steps on FLEX7. FLEX8 initially
  retains the dead end. No movement guidance or branch utility enters
  the policy. Absolute results are specific to this modified task.
- Use 24 updates of 32 episodes, including eight unchanged training
  templates with four draws each. The early assessment follows 256
  episodes, when both sides and all four variants have been presented.
  Late follows 768. Sample the acquisition baseline before any learning.
  REINFORCE uses the other three returns for the same template as a
  baseline. Adam learning rate is 0.006. Forward logit offset is +1.1
  instead of +1.3. Exclude the scores of the two forced approach actions
  from the gradient while retaining the computation choices. No changed
  geometry is reinforced. These training changes are bundled, so their
  separate causal effects are unknown.
- Run secondary interventions at early and late stages. K0 removes
  refinement. C additionally omits each frozen module separately. Coupled
  action uniforms allow a paired outcome flip rate. A flip may be a gain
  or a loss. Those rates and resource counters are excluded from recovery.

## Findings

| Outcome | Pilot | Independent repeat |
|---|---:|---:|
| Primary cells exactly 0% or 100% | 0/384 | 0/384 |
| Primary cells ≤5% or ≥95% | 2/384 | 17/384 |
| Original score, revised layouts | 11/48 | 9/48 |
| Original score, legacy layouts | 12/48 | 12/48 |
| Remove duplicate branch control, revised | 12/48 | 9/48 |
| Primary success cells alone | 14/48 | 9/48 |
| Additional observable behaviours | 15/48 | 10/48 |
| Additional behaviours, unrestricted only | 8/48 | 8/48 |
| B versus C, additional behaviours | 9/16 | 8/16 |

Chance expectations are 8/48 and 8/16, respectively, without ties. For the
original score on mixed layouts, the upper-tail seed-block permutation
probabilities were 0.126 and 0.388. Permute the labels inside each seed,
preserve the complete vector and refit all folds for 1,999 randomisations.
Exploratory analyses are unadjusted. Additional behaviours are the normalised
duration, movement, contacts, backward actions, pauses, lateral actions and
unconditional entry rates for the new and practised branches. Scales are
fixed in advance by the clock and valid starts. No model names, gate
activations, operation counts or architecture-specific ablations enter the
classifier. A second check fits the centroids once on the pilot and applies
them to the repeat. It yields 13/48 original and 12/48 extended. These checks
concern a particular classifier and six implementations. They cannot rule
out other representations or classifiers.

### Does the challenge remove useful computation?

Under H the maximum possible A refinement drops from 16 to two updates.
B can perform one and C cannot afford a refinement after routing. The
first update adjusts the hidden layer before the upper state can move.
The B and C policies also have a direct sensory path to the action head.
Thus H can change dense compute substantially with little effect on actions.
In the repeat the paired R/H success outcome changed on 13.72% of primary
starts for A, 1.00% for B and 0.98% for C. The direct policies have no
binding challenge. C recruited the spatial module on about 47% of decisions,
yet removing it flipped only 0.68% of primary outcomes compared with 1.59%
for the other module. Its input is already three ranges, and span and
offset are simple transformations of those same inputs. The other module
also carries range information. Current behaviour gives little evidence of
selective dependence on the spatial computation.

Across the 16 seeds and all six native policies, unrestricted success was
48.0% early and 71.1% late on unchanged segments. It was 16.9% and 24.4%
on shifted segments. Both improved. The gap increased. Under H the
between-condition penalty also grew on average within each of A, B and C.
A smaller processing dependence coupled to flexible transfer was not
demonstrated. Do not interpret a small cost difference at both time points
as acquired automaticity.

### Branch verification

On a separate frozen-weight schedule use 256 starts per cell, paired across
a true shortcut, a dead end and a connected alternative that is one step
longer than the old path. The connected alternative changes only the
downstream exit of the false opening. At the gate its rays equal those of
the dead end. Check every first commitment is identical between the two
false variants. The forward range distinguishes these from the true route.
The repeat had 91/192 near-extreme dead-end cells versus 14/192 connected.
Mean success rose from 5.2% to 8.9%. Mean conditional entry was 74.6% for
the true opening and 73.8% for the false opening. Changing the endpoint
helped completion without demonstrating selective route choice. FLEX5 and
FLEX6 also remain difficult. Do not pool them into the primary assessment.

## Decision before further computation

Prioritise one held-out task where history or boundary integration is
necessary. Establish competent navigation first, then test whether removing
the relevant computation selectively hurts that task relative to matched
controls. Keep the direct residual path available as a falsifiable
alternative. Do not tune architecture labels into the observations to
improve the classifier. Do not use this pilot to assert neural recruitment,
perceptual experience or metabolic savings.

## Reproduction

Run from the extracted repository after the Linux CPU install in runbook.md.
The one-command diagnostic below uses the local CPU. The optional audit
requires the original checkpoints supplied in the separate evidence ZIP.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q
bash rerun_recovery.sh results/local_recovery /path/to/extracted/evidence/original
```

Omit the second argument to run just the two new seed panels and their
analyses. Use a fresh output directory when changing code. Local worker
times with five workers were about 34 and 33 seconds per panel, excluding
analysis and branch replay. Worker completion is atomic by model and seed.
The main run stores raw actions, weights, batch training summaries, config,
geometry and source hashes. Analysis scripts can be rerun independently.
The older experiment2.py and submit.sh pilot still run the historical
engineering check. They do not invoke this recovery study. The existing
PBS campaign remains locked and unsubmitted.

### Evidence file guide

- original/ contains the 24 previous checkpoints and original scores needed
  for the audit. audit/ contains the reproduced and resampled cells.
- pilot/ and repeat/ contain design.json, geometry.jsonl and one directory
  per model and seed. report/cells.csv is the starting point for analysis.
  The contrasts file preserves nominal differences even when binding is
  false. Only interpret resource dependence for a binding challenge.
- NPZ grid columns are template, side, variant, control indicator and draw.
  R, H and intervention matrices contain success, ticks, moves, contact
  onsets, total MACs, total refinements, first and second module executions,
  backward actions, pauses, lateral actions, peak MACs, first choice
  (0 missing, 1 old, 2 new, 3 detour), four-decision post-anchor MAC sum,
  count of decisions with two or more updates and 24 action columns
  (−1 after goal). Branch replay files stack dead end, longer and shorter
  blocks of 256 in that order, variant then side (+1 before −1) then draw.
- summary/ contains the four-panel figure, per-seed outcomes, intervention
  means, original null distribution and independent predictions. Use trusted
  checkpoints only. No human data are included.
