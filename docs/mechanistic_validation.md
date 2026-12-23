# Targeted mechanistic validation

**Recommendation — revise C and pause its expansion.** Sharing odometry
substantially closed the pose gap. Restored boundaries corrected position
once sensory errors could update pose. The learned translator degraded
the boundary specialist, and supplying ideal inputs alone failed to help
the downstream estimator. Prioritise the direct versus iterative comparison
with explicit sensory correction. Keep C as a diagnostic control until its
interface preserves competence and improves downstream use on held-out
examples. These data cannot establish equivalence or rule out useful
specialisation in other architectures.

## Scope and evidence

This implements the [targeted protocol](targetted_mechanistic_validation.md)
separately from the [previous pilot](representation.md). The original
training code, estimators, saved evidence and FLEX tests remain intact.
No external data, navigation, grid analysis or scheduler jobs were used.

- The pilot reused the two saved prior banks, paired A/B and motion-only
  windows, target data and 22 final checkpoints from seeds 401 and 402.
  They include the direct models, A, B, C, C_general and C_random.
  The motion comparison refit only changed models. Windows, noise,
  supervision, order and 80 updates of 48 windows were matched.
- Each panel has 64 trajectories per seed. The pilot tested penalties 0
  and 0.01. Fixed-cost models need only one fit since the penalty adds a
  constant. Verification used fresh seeds 501 and 502, independent paths,
  fresh pretraining and zero penalty. It repeated recurrent/B/C motion
  comparisons, A/B/C correction and B/C/generalist interface checks.
- Results below average paired seed means, then available penalties.
  Penalties, steps and windows are repeated measurements. These are small
  descriptive checks. No tuning or additional seed search followed.
  The verification changes square sizes and trajectories within the same
  family, with the same mapping parameters. It does not test new families.

## A. Who benefits from odometry?

The original A/B/C prior integrates every motion increment. A's position
was exactly the analytical estimate. Direct models had no such calculation.
The old range refinement had zero direct sensory gradient on pose.

The shared condition supplies every estimator with the same integrated
pose and marginal SDs. A zero-initialised linear adjustment sees all six
values. Direct models add this estimate to the predicted pose. A/B/C use
it in their temporal prior. The raw condition retains noisy increments and
uses a learned linear motion prior for A/B/C while keeping the earlier
cue backprojection. The GRU receives the whole window. The current MLP
remains a last-row control. SDs linearise turn noise over the remaining
displacement with nominal noise from training. Parameter counts and the
way the side input enters each model still differ.

| Motion-only pilot | Raw drift m | Shared drift m | Raw / shared heading rad |
|---|---:|---:|---:|
| Current MLP | 0.823 | 0.120 | 0.256 / 0.044 |
| GRU | 0.367 | 0.125 | 0.249 / 0.041 |
| A | 0.460 | 0.120 | 0.146 / 0.038 |
| B | 0.213 | 0.134 | 0.068 / 0.046 |
| C | 0.227 | 0.143 | 0.091 / 0.065 |
| C_general | 0.221 | 0.140 | 0.070 / 0.052 |

Analytical drift was 0.120 m, or 0.074 m per metre travelled. C drift
per metre fell from 0.140 to 0.088 with shared odometry. Verification
repeated the GRU improvement (0.320 to 0.124 m), B (0.243 to 0.152 m)
and C (0.273 to 0.225 m). Analytical drift was 0.124 m there.

**Removing analytical integration did not reveal specialist utility.**
Acute primary removal reduced pilot drift by 0.009 m raw and 0.005 m
shared. The changes were decreases of 0.004 and 0.005 m on fresh seeds.
Forcing the pair increased raw pilot drift to 0.322 m. The learned raw
prior is a limited linear baseline and still competes with the path module.

At the exploratory 0.05 m position margin C matched B on all eight
pilot seed × penalty × motion comparisons under blackout. C cost an
extra 1,486 MACs/window raw and 1,495 shared on average. With costs
matched within 5% against C_general, C had 0.0064 m more raw error and
0.0032 m more shared error. In verification C cost 4,590 more MACs
at matched raw accuracy. Neither shared comparison matched B's accuracy.

## B. Can restored boundaries update position?

The new trial uses one previously trained square per seed, random starts,
aligned heading, no turns and relative position zero initially. Frames
0–2 give informative cues, 3–5 add translation noise (0.18 m SD per axis)
during blackout and 6–8 are stationary observations. Every condition
shares paths and noise. The ambiguous return uses a plausible independent
location. The unfamiliar return changes the mapping. Right-aligned causal
prefixes exclude all future inputs. Each time point recomputes the window.
No map, pose labels, wall coordinates or trial condition enter inference.

For aligned rays the difference between a current and initial view is
linear in relative translation. Fit the B encoder on visible training
rows and their permitted range targets, then project opposing range
changes through it to obtain a 2 by 4 Jacobian J. The reference fuses
the view difference and odometry by Gaussian precision weighting using
the task noise settings. The full-rank and improvement gate passed before
neural fitting on both panels. At the first return the pilot reference
error fell from 0.378 to 0.126 m and predicted variance trace from
0.199 to 0.018 m². Verification error fell from 0.384 to 0.125 m.

The acute coupling appends one position gradient step per executed
refinement when the current cue is visible. Each step multiplies observed
minus predicted sensory change by J transpose and scales by 0.35 divided
by the mean squared row norm of J. The original generator, readout,
budget and routing stay frozen. This tests a calibrated position update
after the existing loop. It does not train a recurrent map or feed
the corrected state back into the bearing, uncertainty or routing heads.
The uncertainty trace in the output describes the original head.

| First return, K ≤ 16 | Continued blackout m | Restored m | Gain m | MACs |
|---|---:|---:|---:|---:|
| Pilot A | 0.378 | 0.131 | 0.246 | 1,412 |
| Pilot B | 0.387 | 0.149 | 0.239 | 4,236 |
| Pilot C | 0.389 | 0.145 | 0.244 | 5,445 |
| Verification A | 0.384 | 0.131 | 0.253 | 1,412 |
| Verification B | 0.387 | 0.137 | 0.250 | 4,276 |
| Verification C | 0.388 | 0.181 | 0.207 | 9,582 |

Without coupling the absolute restoration contrast stayed below 0.003 m
in each panel mean. With coupling all full-cap runs halved pre-return
mean error in one view. The pilot proportional drops were 65%, 60% and
62% for A/B/C. Pilot B fell from 0.381 to 0.149, 0.145 and 0.144 m
at successive returns. First-return errors at caps 0, 2 and 16 were
0.426, 0.183 and 0.149 m. The corresponding verification values were
0.433, 0.184 and 0.137 m.

**The update can amplify misleading evidence.** At first return pilot B
had 0.149 m error with continuous cues, 0.940 m with independent decoys
and 0.581 m with unfamiliar encoding. Verification decoy error reached
1.066 m. The view-difference rule assumes aligned trajectories, a stable
encoding and valid cues. It needs a reliability test before broader use.
Continuous and restored views have identical endpoints and anchors.
They cannot distinguish a persistent filter from endpoint correction.

## C. Does specialist competence survive transfer?

The main estimator always sees B. Force the primary bank on native A,
on B transformed by the known orthogonal B-to-A mapping, then through
the learned translator. Test learned routing separately and acutely
remove the primary route or bypass both banks. Native and B replays
share feature-space noise draws. Rotating B rotates that noise too.

| Pilot stage | Spatial MAE m | Joint MAE m | Random MAE m | C output MAE m |
|---|---:|---:|---:|---:|
| Native | 0.301 | 0.314 | 1.444 | 0.523 |
| Ideal | 0.304 | 0.313 | 1.446 | 0.524 |
| Learned | 1.590 | 1.615 | 1.477 | 0.399 |
| Adaptive | unused | unused | 2.002 | 0.303 |

The first three columns score boundary outputs on selected rows only.
Adaptive random selection was 25.4% overall, so that cell is conditional.
B alone scored 0.293 m. C bypass scored 0.304 m. The primary route ran
on 0/256 ordinary pilot windows and 0/128 verification windows. Removal
left those outputs unchanged. The nuisance route instead ran on 99.2%
of ordinary verification windows at zero penalty, explaining much of
C's unstable runtime cost.

Spatial input RMS deviation from native was 0.039 ideal vs 0.483 learned
in the pilot. Fresh-seed module boundary error was 0.306 m native,
0.303 ideal and 1.625 learned. The motion-only branch remained at 0.208 m
pilot position error across forced interfaces because it masks cues.
The learned translator clearly loses boundary competence. The downstream
adapter nevertheless performs worse with ideal inputs than learned inputs.
The adapter was optimised jointly with the translator and router. A frozen
swap can therefore create a second distribution shift. Forced learned
execution did not beat bypass on average. This leaves a routing-only
explanation unsupported and the value of an intact end-to-end specialist
interface unresolved.

## Reproduction and cost convention

```bash
python run_mechanistic.py
```

The runner uses [the diagnostic configuration](../config/mechanistic.json)
and the existing representation settings. It checks source and data hashes
when the archived pilot exists. If absent it regenerates the required
draws and fits only the needed estimators. A fresh output directory is
required. The complete measured run is in `results/mechanistic_validation`.
On an Apple M1, one Torch CPU thread, it took 24.64 s including analysis,
405.2 MiB peak process RSS and 26 MiB disk. The full suite passed 98 tests.
A same-seed execution check reproduced the six evaluation and contrast
tables exactly. All 2,022 interface and correction rows were checked
against window errors and costs.

- `diagnostics.png`, `learning.csv`, `motion.csv`, `correction.csv` and
  `interface.csv` contain curves and measurements. `gain.csv` uses missing
  minus restored error. `removal.csv` uses removed minus intact error.
  `matches.csv` uses C minus comparator. Empty matches mean unavailable.
- Per-seed folders store replays, hashes, reference predictions, gate
  checks, fit metadata, weights or archived checkpoint references and
  window traces. Costs include the original dense ledger, 36 scalar
  rotation MACs per integrated window, 48 additional MACs for shared
  uncertainty, learned projections and 16 MACs per executed pose update.
  The analytical baseline reports motion work only. Calibration, scalar
  functions, matrix setup, memory traffic and backpropagation are outside
  inference counts. These are algorithmic counts, not metabolic measures.
- Rebuild derived summaries with
  `python diagnostic_report.py results/mechanistic_validation`.
  The original development run remains separate. No new experimental
  observations were collected from people.
