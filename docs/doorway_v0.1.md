# Doorway spatial updating v0.1

Local synthetic development only. See the
[engineering brief](CompNeuro_Doorway_Spatial_Updating_Engineering_Brief_v0.1.md)
and [frozen settings](../config/doorway_v01.json). Use the environment
in the root README with the model and test extras. Run from a Git checkout
with a fresh directory for each panel. Each command runs regression tests,
checks sensing before training and generates the reports and figures.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_doorway.py
python run_doorway.py --out results/dsu_dev
python run_doorway.py --panel verify --out results/dsu_verify
python analyse_doorway.py results/dsu_verify
python plot_doorway.py results/dsu_verify
```

## Prospective verification freeze · 27 December 2026

Pilot d156168 used two fits per architecture and pooled wall depth across
both scans for analytical controls. It failed gates 3 and 4. Retain it.
Before verification isolate each single scan including depth, compare
retention to propagation of exactly that scan, evaluate current-only
recovery with a new fit, and report cache interventions. No changes to
exposure, generator, nominal noise or gate margins. Use environment 1201
and five independent initialisations 2201–2205 to check gross instability
on CPU. These five fits share training data. No confirmatory power claim.
The pilot uses environment 1101 and seeds 2101–2102. No tuning or stopping
on evaluation. Use the original commit to reproduce historical pilot files.

- G0 requires complete regression, deterministic replay, independent
  angle-based ray and complex target checks, valid masks and paired inputs.
- G1 requires exact binary ambiguity at the endpoint, history accuracy
  >=80% (hence >=25 percentage points above chance) and maximum noiseless
  observer error below 10 micrometres on 01–06. This tolerance allows
  float32 rounding. Report tripled noise and width estimates separately.
- G2 requires held stationary upper bound below 0.15 m. For 03 and 04
  require lower bounds above 0.05 m for held deterioration and for the
  updater advantage minus its stationary advantage, pooled and by delay.
- G3 requires one learned sequence model clearing 0.05 m lower bounds
  against current, motion, mask, sensory, held, cache, and its own removed,
  swapped-motion and decoy inputs, both on pooled shifted 03–05 and
  separately on extrapolated 03 and 04. Shifted success within 0.15 m
  must be 15–85% (exclusive) to retain headroom. The tolerance approximates
  one central ray spacing. A third of that spacing is the minimum useful
  mean gain. These are engineering judgements, not perceptual thresholds.
- G4 requires >=75% recall per strategy (three times uniform chance),
  each lower bound above 50% and block permutation p<0.05 globally.
  Nominal 12 responses per parent, independent Gaussian response noise
  SD 0.16 m per axis (roughly one ray interval). Stress at four responses
  and/or 0.40 m. These plausible scales lack human calibration. Any
  unresolved class requires revision. No tuning based on verification.

Use 2,000 percentile bootstrap draws (95%), resampling entire independent
parents and training seeds as crossed axes after within-parent contrasts.
Recovery resamples parent blocks, conditional on fitted centroids. Report
individual seeds. Intervals are exploratory, unadjusted for multiplicity
and conditional on one environment per panel. A failed check blocks
interpretation. A completed negative comparison requires revision.

## Rationale and scope

SF-01–05, RM-02–03, CN-00–03/05–09, XP-01–02/06 and DL-10–11
(revision 1.1) govern interpretation. RS revision 1.3, RS-03a,
RS-04/04a/04b, RS-05 and RS-08 take precedence over older handoff
status. The latest base contains the correction source missing from the
earlier external audit. Historical reports in recovery, representation,
mechanistic_validation, correction_v0.1 and steering record weak policy
recovery (11/48, then 9/48), no consistent specialist advantage, failed
interface transfer, competitive endpoint correction and zero successful
required turns. These are prior reports, not new replications. No old
run, SP condition or final assessment is changed. The archived correction
brief concerns a different task. This investigation uses no steering.

## Task and observability

doorway_trials.py generates point trajectories in metres. In local axes
the start is (0,0), the wall x=D and the two jambs y=D tan(edge angle).
World translation and rotation vary together with start pose. The observer
knows the initial alignment. Positive y and yaw are left and anticlockwise.
Smooth interpolation uses linear lateral travel and yaw, plus a sinusoidal
forward excursion on the curved split. All points remain before the wall.
Each 0.2 s sample includes the preceding displacement in the previous body
frame and turn in radians. Sample zero has zero increments. The decision
sample has zero true motion with coupled noise. Target is the opening
midpoint minus position rotated by negative final yaw. No collision policy.

Each of 204 independent parents supplies 44 complete rows. Parent is the
first row index. The wall depth, origin, orientation, motion amplitudes
and innovations are drawn before variants. The same noise is reused within
parent, including across delays. No trial index, timing label, geometry,
padding or seed is fed to a model. Hidden states reset. Frozen tests use
20 parents per family. Fresh resamples training support. Opening changes
angular jamb pairs, translation and rotation separately extrapolate, the
combination reverses relative signs, and curve changes path shape for 05.
These are targeted shifts. Some unchanged conditions repeat, including 01
with two nominal delay labels. Never count these as independent tests.
The masks identify observation phase and can reveal type of trial.

| CN-DSU suffix | Information |
|---|---|
| 01 | Two final visible frames while still |
| 02 | Two views then still for 4 or 7 intervals |
| 03 | Same anchor then lateral translation |
| 04 | Same anchor then yaw |
| 05 | Half-amplitude shift and yaw, sometimes cancelling |
| 06 | Negative edge with +1 tick yaw, then positive edge at zero yaw |
| 07 | All evidence masked with matched stationary motion |

The original nine inputs use geometry.raycast angle order, observations.encode
and spatial_data motion scaling (8 m and pi). Noise SD is specified before
motion scaling and after orthogonal log mixing. No side wall exists. At
aligned views the lateral rays miss, the front ray strikes the intact wall
for either mirrored opening. During 06 it passes through both. The archived
legacy tensor therefore cannot resolve either edge. Its partial scans use
full legacy availability whenever a view exists, a generous upper control.

fan21-v1 changes angular samples only, applying identical mixing in triplets
from +10 to −10 ticks of 0.055 rad. Seven triplets, their 21 flags and
three increments give 45 inputs. This is the smallest symmetric odd
triplet grid spanning all 17 candidate interior bins and at least one
wall return on each side. It is not a global minimum for the restricted
training set. Group masks expose nine rays per partial view. No ground
truth depth or centre crosses the boundary. The known half-tick edge grid
is essential. Arbitrary continuous edges inside a bin remain unresolved.

Within each matched 02 pair, endpoint, motion and masks are identical.
One sign of each kind implies exactly one correct classification for any
deterministic endpoint rule, or 50% in expectation for randomised rules.
Removing the intervening scans gives the same bound. This says nothing
about continuous error. In 03–05 the same anchor precedes opposite motions.
Side remains balanced for each motion, but motion predicts an additive
component of displacement. Side alone cannot demonstrate updating.
In 06 two independently crossed edge choices per side give four different
midpoints at fixed depth. Each isolated view, even with endpoint and
movement, leaves two equiprobable midpoints. Both views separate all four.
This is evidence integration under a known scan schedule. An unordered
pair with side-specific masks may suffice. The temporal shuffle moves
sensory frames with masks but preserves motion and endpoints. It also
changes timing. Decoys exchange sides, motion swaps exchange directions,
and removal zeroes earlier sensory values and availability together.

## Estimation and reporting

doorway_reference.py uses inverse mixing and averages outer wall estimates.
The geometric rule takes extrema of through-rays and half-bin boundaries.
Single views use the prior mean for the unobserved side in 06. The first
scan is transformed by the known one-tick schedule. The held rule freezes
the last anchor. Propagation subtracts body displacement then rotates by
negative turn. The Bayesian approximation conditions on estimated depth,
a uniform contiguous gap prior (153 spans, four for partial masks) and
Gaussian encoded noise. It sums log likelihood ratios and propagates
the posterior mean with independent Gaussian increment errors under diffuse
motion priors. Missing scans yield the prior centre. This model ignores
the true trajectory prior. Top-span confidence and centre-ratio correctness
are diagnostic only. There is no calibrated posterior over final position.

doorway_baselines.py fits eight models with Adam and mean squared vector
norm, identical shuffled exposure, no pretraining, search, penalty or
adaptation. Train mean is added back. Fixed motion scaling multiplies
physical increments by 5, 5 and 15. ReLU windows flatten all frames,
the anchor variant clears earlier views and pre-anchor motion, GRU uses
24 hidden units. Current, mask, motion and sensory controls use restricted
inputs. Cache retrieves the nearest raw sequence in unweighted Euclidean
distance, so motion has low weight. Compare GRU with window by parameter
count and work_window by dense inference MACs. Others are unmatched.
Costs include observed fit times, forward MACs, setup and batch inference.
One matrix product accumulation counts once. Backpropagation, bias,
nonlinearities, memory traffic, cache search and analytic operations have
no MAC estimate. Validation, diagnostics and I/O enter total runtime.
Peak Linux RSS is for the driver, excluding the test subprocess. Blank
criterion exposure means never reached. Nonfinite predictions stop analysis.

analyse_doorway.py reports Euclidean metres, absolute wrapped bearing in
radians, radial error and balanced side accuracy. Exclude radius below
1e-9 m from bearing, target ties below that lateral magnitude from side,
and assign half credit to prediction ties. No row exclusions from primary
error. Read trials and predictions by identical row index. Metrics use
frozen held-out examples. Transfer loss subtracts fresh error. Learning
curves use validation only. Figures average families and seeds equally.
doorway_recovery.py uses per-condition and overall observable mean errors,
zero for empty cells, nearest centroids fitted to validation and fresh
parents and tested on 100 shifted parents with separate response draws.
Current MLP uses first and last fit respectively. Cache bank remains fixed.
Permutation shuffles labels within parent 999 times. These are four specific
strategies, not full mechanism or parameter recovery. Poor recovery may
implicate summary choice as well as task information.

## Development result · REVISE

| Gate | Fresh verification | Decision |
|---|---|---|
| 0 Engineering | 131 tests, deterministic replay, 204 parents, 8,976 rows | PASS |
| 1 Information | 240 held-out stationary pairs, 50% endpoint ceiling, 100% Bayesian side accuracy | PASS |
| 2 Updating | Translation gain 0.287 m [0.274, 0.300], rotation 0.325 [0.310, 0.340] | PASS |
| 3 Learned updating | Shifted GRU 0.166 m, cache 0.134 m, cache minus GRU −0.032 [−0.052, −0.013] | REVISE |
| 4 Recovery | Current 89%, held 47%, updater 47%, cache 50% | REVISE |

The verification source is af3f68a1885812e82b725a3c388f97ea691d3704.
Intervals are paired development intervals. Movement gains subtract
stationary advantage. The stationary held error was 0.059 m. Combining
both partial scans reduced error by 0.097 m versus first and 0.075 m
versus last alone. Tripling noise preserved perfect side accuracy while
mean observer error on 01–06 rose from 0.074 to 0.224 m. Saturated
side and lattice confidence cannot establish robust continuous precision.

On 2,400 shifted movement trials the GRU reached 64% within 0.15 m.
Removing history raised GRU error to 0.904 m and reversing motion to
0.691 m. The cache also deteriorated to 1.110 and 0.667 m. Dependence on
both streams is not diagnostic of geometric updating. The GRU beat
cache by 0.060 and 0.071 m on the isolated translation and rotation
extrapolations, but lower bounds of 0.036 and 0.043 missed the margin.
On 05 with opposite signs, retention (0.085 m) even beat GRU (0.094 m)
because the transformations largely cancelled. On 05 with new openings
GRU error was 0.407 m versus 0.222 m for cache.

Nominal recovery counts, rows generating and columns recovered.

| Strategy | Current | Held | Updater | Cache |
|---|---:|---:|---:|---:|
| Current | 89 | 11 | 0 | 0 |
| Held | 0 | 47 | 25 | 28 |
| Updater | 0 | 5 | 47 | 48 |
| Cache | 0 | 0 | 50 | 50 |

Global permutation p=0.001 does not rescue poor class recall. The
classifier discards direction and trial-level response structure.
The simplest next proposal is to freeze signed within-anchor response
changes under opposite movement and test recovery against the same cache
on new parents, separately stratifying cancellation. Do not scale.

### Proposed RS entry · 27 December 2026

VALIDATED for local synthetic execution only. Base 6af9bc2. First baseline
124 passed and one Git provenance error before a local snapshot HEAD
existed. Clean rerun 125 passed. Pilot d156168 (129 tests, 44.89 s,
568984 KiB peak driver RSS) and verification af3f68a (131 tests, 59.93 s,
578764 KiB) both returned REVISE. Full hashes, commands, layers, splits,
responses, costs and failures are in the accompanying audit archive.
NumPy checkpoint replay agreed within 7e-7 m for all seven GRU fits.
Same research workflow, no independent laboratory replication. The final
figure update expands the curved path limits and labels exposure ticks.
RS-08 remains in force.

### Proposed DL entry · 27 December 2026

For CN-02/03 and RM-02 use a separate local angular scan for the doorway
diagnostic because the original three beams collapse paired answers.
Keep the original tensor as a negative control. A continuously swept
sensor would change timing as well as evidence. Before any XP-06 upgrade
require recovery on a prospectively defined signed response measure.
No shared protocol change and no inference, recruitment or human claim.
