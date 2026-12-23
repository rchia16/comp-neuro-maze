# Representation-first development audit

**Decision — revise before replication.** The history manipulation worked.
Both specialist functions passed narrow standalone tests on encoding A.
On B, access to the specialised pair showed no consistent advantage over
matched generic transfer. Model C stopped selecting the pair on ordinary
validation windows. No five-seed expansion, final tests, grid analysis,
navigation, Git push or CETUS submission followed.

## Gate audit

| Gate | Observed status |
|---|---|
| Regression | 65 original tests passed before changes, 83 after. |
| Fixtures | Both stop paths, FLEX scoring and 352 exact replays passed. |
| Identifiability | 86.33% and 83.20% history accuracy vs 50% current. |
| Prior competence | Both seeds passed. Analytic references did better. |
| Novel learning | 44 fits completed. A missed the 0.6 m criterion. |
| Functional contribution | No consistent selective benefit. |
| Replication and validation | Deferred pending review. |
| Scientific review | Pending. Keep confirmation closed. |

The first 0.6 m crossing for B, C and the routed generalist occurred at
1,536 windows in every condition. Grid fixtures are deferred with Stage 4.
Two seeds and one family cannot validate recovery across independent
training seeds and geometry families.

The [upstream pins](../reproduction/README.md) remain unchanged. The
original Pybrid MNIST and Zhang Fig. 8 reproductions are **unmet**.
Neither upstream checkout, the required MNIST and Dryad inputs nor their
legacy environments was present here. No numerical reproduction was
attempted in this local run. The [primary sources](references.md) motivate
the comparison. The synthetic task does not replicate their experiments.

## Observations

Development seeds 401 and 402 each supply four validation parents and
128 new windows per ordinary condition. Each paired condition contains
128 pairs per seed. Values below average the two seeds and the two
penalties (0, 0.01) equally unless stated. Penalties are repeated conditions,
not independent replicates. All measurements use final frozen weights at
native cost unless indicated. Lower errors and Brier scores are better.

### History and competence

Paired reference Brier scores were 0.090 and 0.114. A complete blackout
limited even full-history classification to 50% with optimal Brier 0.25.
Every fitted model scored 50% there, with Brier 0.261–0.330. C scored
0.276. This is residual overconfidence. On informative pairs, displacement
sign was more recoverable than accurate landmark pointing. For C, 85.0%
correct sign coexisted with 1.33 rad mean absolute pointing error.

| A pretraining validation | Drift m | Heading rad | Missing m | Restored m |
|---|---:|---:|---:|---:|
| Spatial 401 | 0.223 | 0.054 | 0.624 | 0.333 |
| Spatial 402 | 0.213 | 0.049 | 0.612 | 0.293 |
| Joint 401 | 0.243 | 0.115 | 0.666 | 0.334 |
| Joint 402 | 0.230 | 0.086 | 0.646 | 0.315 |
| Random 401 | 0.920 | 0.297 | 1.526 | 1.526 |
| Random 402 | 0.963 | 0.287 | 1.530 | 1.479 |
| Odometry / known inverse 401 | 0.123 | 0.039 | 0.670 | 0.082 |
| Odometry / known inverse 402 | 0.127 | 0.038 | 0.628 | 0.079 |

Spatial drift was 0.130 and 0.129 m per metre travelled. Marginal 95%
coverage across its seven outputs ranged from 86.7% to 96.9%. The known
inverse uses the last available cue, including for missing boundaries.

### Learning and transfer

| Model | Pose m | Boundary m | Withheld m | Bearing rad | MACs | Paired sign |
|---|---:|---:|---:|---:|---:|---:|
| Current | 0.791 | 0.111 | 0.585 | 1.199 | 1,040 | 50.0% |
| Recurrent | 0.321 | 0.375 | 0.600 | 0.831 | 35,136 | 81.4% |
| A | 0.122 | 0.967 | 0.672 | 0.919 | 1,120 | 84.2% |
| B | 0.152 | 0.283 | 0.597 | 0.926 | 4,152 | 84.4% |
| C | 0.154 | 0.293 | 0.606 | 0.934 | 5,565 | 85.0% |
| C_general | 0.154 | 0.292 | 0.606 | 0.935 | 5,547 | 85.3% |
| C_fixed | 0.178 | 0.407 | 0.634 | 0.937 | 8,327 | 80.7% |
| C_random | 0.151 | 0.286 | 0.599 | 0.928 | 6,417 | 84.0% |
| C_removed | 0.152 | 0.286 | 0.600 | 0.926 | 5,352 | 84.4% |
| B_general | 0.176 | 0.381 | 0.636 | 0.945 | 8,328 | 83.8% |
| Recurrent_general | 0.294 | 0.360 | 0.614 | 0.909 | 39,488 | 74.2% |

Only the final column uses the paired task. Other columns use new sizes
and mapping B. The current MLP met the local boundary criterion first
(768 windows) and had the best withheld ray MAE. Local geometry remains
easy to decode without history. It failed on the paired task. The GRU
had the lowest ordinary pointing error. The comparison therefore depends
strongly on the spatial function being tested.

A's boundary MAE was still falling at the last checkpoint (1.074 to
0.967 m from 80% to 100%). B and C worsened slightly (0.274 to 0.283
and 0.287 to 0.293 m). Convergence is unresolved. C's seen vs unseen
size errors were 0.295 vs 0.293 m. On new sizes this rose to 1.364 m
for a channel swap, 2.040 m for A and 1.826 m for a fresh mixture.
The adapted copy improved the fresh mixture to 0.941 m but worsened B
to 0.980 m. The joint control reached 0.930 m on the fresh mixture.
C's linear 95% coverage dropped from 98.1% on B to 61.0% on the fresh
mixture. No reliable encoding invariance or retained flexibility emerged.

### Refinement and functional contribution

- **H2**. A improved from 1.387 to 0.967 m with 16 steps. B improved
  from 0.582 to 0.283 m with a mean of three steps. B still cost more
  than A. Its final mean budget was unchanged across all probes. With
  shifted walls B improved from 0.630 to 0.302 m. With sensory noise it
  improved from 0.641 to 0.390 m, but with missing cues it worsened
  from 0.549 to 0.565 m. There is useful refinement without convincing
  adaptive allocation or an accuracy-matched saving versus A.
- **H3**. C minus C_general boundary MAE was −0.00105 m at zero penalty
  and +0.00183 m at 0.01. The respective descriptive 95% bootstrap
  intervals were [−0.00714, 0.00360] and [0.00075, 0.00331] m. Both
  contrasts are small relative to the provisional 0.05 m margin. These
  intervals resample two seeds and their nested parents 1,000 times.
  They are unstable, unadjusted and unsuitable for equivalence testing.
- At final exposure the primary route executed on 0/512 ordinary new-size
  B windows and 1/1,024 informative paired windows across conditions.
  Neither primary removal nor a frozen swap changed ordinary predictions.
  Removing the nuisance route increased ordinary boundary MAE by 0.00072 m.
  Forced spatial routing increased it to 0.382 m. Retraining with the
  primary route unavailable achieved 0.286 m. On motion-only replay,
  selection occurred on 28/512 windows. Removing the pair improved mean
  drift from 0.150 to 0.145 m, compared with 0.152 m after nuisance
  removal. There was no consistent selective cost of losing the prior.
- An exploratory audit of earlier frozen checkpoints found primary routing
  fell from 88.7% at initialisation to 10.4% at 5% exposure and zero by
  60%. Removing the pair worsened boundary MAE by 0.023 m at 5%, improved
  it by 0.012 m at 10% and had no effect from 60%. This reversal limits
  any interpretation of early use. Rerouting can change active batch sizes.
  Inactive rows differed by at most 4.8e−7 in raw output on motion-only
  replay, consistent with floating-point roundoff.

### Resource costs

| Model | Parameters (trainable) | Prior M | B learning M | Adapt M |
|---|---:|---:|---:|---:|
| A | 635 (635) | 0 | 15.36 | 1.54 |
| B | 4,152 (4,152) | 0 | 28.60 | 2.86 |
| C | 13,524 (5,492) | 45.53 | 98.23 | 9.82 |
| C_general | 13,524 (5,492) | 45.55 | 98.24 | 9.82 |

M denotes millions of dense forward MACs per fit. Prior work is charged
as if acquired independently, even though files were reused. Spatial and
joint pretraining differed by 23,040 MACs (about 0.1%). C and B matched
within the boundary margin in all four comparisons. C used 1,190–2,011
more MACs per inference window and more training work. No positive
break-even exists against B here, even treating priors as sunk.

### What remains unresolved

The Stage 0 likelihood establishes history sensitivity only for the paired
sign task. Ordinary boundary MAE is dominated by current sensor inversion.
The analytic motion channel in A/B/C competes directly with learned path
integration. The translator and shared additive adapter can lose the
standalone competence advantage. A's static range prior cannot correct
pose with boundary evidence. Cue restoration measures one endpoint,
without a recovery time course. The joint control can exploit sensory
correlations missing in the motion branch. Neither the short square
trajectories nor the abstract channel swap model real auditory learning.

Before more runs, review whether the primary probes can distinguish
correction from current decoding and analytic odometry. Inspect the frozen
interface on A versus B and specify a positive control for useful transfer.
Keep bypass possible and preserve direct alternatives. Matched fine-tuning,
a full penalty sweep, locked margins, independent seed and family recovery
with shuffled controls, multiplicity correction and scientific review
remain outstanding. No recovery confusion matrix or replication claim is
justified by this one-family pilot. No grid, controller or server validation
was attempted.

For future human testing, identical final sounds after informative versus
uninformative histories predict better remembered pointing only if listeners
use history. Matched performance would challenge that account. Sensory
lookup predicts good immediate boundary judgements with poor transfer to a
new mapping. Preserved cross-mapping corrections would challenge lookup
alone. Neither faster decisions nor lower dual-task interference follows
from this pilot. EEG or BOLD similarity alone cannot distinguish recruitment.

## Reproduce and inspect

Run from the repository root. Use a fresh output directory for a new run.
The first command below creates a unique directory and prints its name.

```bash
python run_representation.py
```

For a named run, resume, re-aggregation and a separate checkpoint audit,
use the following commands with fresh paths for the two new outputs.

```bash
python run_representation.py --out results/representation_example
python run_representation.py --out results/representation_example --resume
python analyze_representation.py results/representation_example
python audit_transfer.py results/representation_example \
    --out results/representation_example_audit
```

The measured run used `results/representation_dev` and the subsequent
audit used `results/representation_audit`. The runner measured 51.86 s
and peak process RSS 434.4 MiB on Apple M1, one Torch CPU thread, Python
3.10.18 and Torch 2.5.1. The local run occupied about 136 MiB. Timing
includes model work, archives, analysis and first plot font caching after
manifest creation. Fontconfig warned of unwritable caches. The figure was
rendered and inspected. Resume verified the files and regenerated identical
hashes for all four CSVs. Base commit f59de506 plus the source hashes in
the manifest identify the working revision.

- `manifest.json` and `attempt_*.json` give configuration, code and runtime.
  Each seed stores its split hashes, replays, identifiability and competence
  scores, prior weights and costs. Read NPZ files with pickle disabled.
- Each family and penalty folder contains eight frozen checkpoints, adapted
  weights, training losses and counts in `complete.json`, and `windows.npz`.
  Join each row of `metrics.csv` via `file` and `key + "__" + field`. For
  example, `100_new_B_16_intact__output` contains nine predictions followed
  by nine uncertainty parameters. Route codes 0/1/2 mean bypass, primary
  and nuisance. Direct models without banks use 0. Load CSVs with
  `keep_default_na=False` in pandas to preserve the literal probe `null`.
- `front.csv`, `matches.csv`, `contrasts.csv` and `pilot.png` summarise
  learning, transfer, resource trade-offs and paired effects. The audit
  saves `acute.csv` and per-window ablations separately.
- Resume checks manifest identity and completed fit hashes. An interrupted
  fit restarts from its seed. Checkpoints are atomic inference snapshots,
  without optimiser state. Resume and analysis refresh derived summaries.
  Use only trusted local files. There is no scheduler entry point.

## Methods and limits

This is a separate supervised pilot under the
[representation-first specification](CompNeuro_Representation_First_Implementation.md).
The historical A/B/C models and FLEX scorers remain independent. The new
code reuses the body-motion integrator and dense work counters. The prior
models predicted three local ranges or navigation actions. Neither exposes
the joint spatial state or the supervised targets required here.

### Input and data contract

All inputs are computed from continuous square replays. Each seed has
independent parent sizes drawn uniformly over 5–7 m per split. Paths
include smooth arcs, variable speed and periodic returns. Positions are
clipped 0.3 m inside the walls, which can induce stationary samples. Initial
heading spans a full circle. Turns have SD 0.125 rad. This short replay
has no independent action or goal input. The start is the implicit landmark.
The only inference input is a 9 by 8 tensor per window.

- Four ranges along forward, left, back and right undergo centring
  (metres / 4 minus 0.75) and an independent orthogonal mixture for each
  mapping. All rays hit walls with no range cap. Visibility is all-or-none.
  Sensor noise has SD 0.025 per mixed channel. Absent cues are zero with
  a zero visibility flag. Rows 6–8 lose cues. During training 25% of
  windows also lose the final cue in expectation.
- The last three columns give forward and left motion in the previous
  body frame (m) and anticlockwise turn (rad), SD 0.035 m and 0.018 rad.
  Each model sees the same noisy increments. The current baseline sees
  only the last row. Agent state resets at each window.
- Labels are endpoint displacement in the initial body frame (m), heading
  change (rad), four centred ranges, withheld +45 degree ray and bearing
  to the start in the final body frame (rad). Exclude bearing within 5 cm
  of the landmark. Pose, arena size, labels, splits and scoring fields are
  never model inputs. The common loss uses squared linear errors, circular
  1 minus cosine errors and 0.02 times Gaussian or von Mises log loss.
  The logged second half of the output contains log variance parameters
  (negative log concentration for angles), clamped to [-7, 3] for scoring.
  Coverage is marginal 95% coverage averaged over linear targets.

Pretraining and competence use splits 1 and 2. Target learning uses 3.
The seen-size diagnostic uses fresh paths on 3, separately from validation
on new sizes (4). Mapping A is familiar only to pretrained components.
B is acquired during target training. Independent held-out mapping
parameters and a channel swap test remapping and superficial change.
All versions of each path use the same random draws. A separate model
copy gets eight updates on new paths with held-out mapping parameters,
then faces fresh paths on split 4. No final family or final seed is read.
This only tests interpolation among square sizes.

### Prerequisites

Stage 0 uses split 90. A pair starts 0.32 m on either side of the same
endpoint along its forward axis. With constant heading, 3–7 equal steps
and a stationary last frame, final sensory and motion samples match
exactly. Earlier cues are missing. Rows before movement are zero.
For equal alternatives and independent Gaussian forward noise (SD 0.13 m),
the log odds of positive displacement are twice the per-step signal times
summed noisy forward motion divided by noise variance. The reference reads
only the observations, including the count of nonzero increments. There
is no informative signal during a complete blackout. Exact grouping of
current rows bounds any deterministic current classifier. The gate requires
50% ceilings for current and blackout, blackout Brier 0.25 and informative
reference accuracy between 70% and 97%. This is a binary fixture with a
known likelihood. It supplies no general Bayesian solution to square replay.

Stage 1 fits one motion-only MLP and a separate boundary MLP. Both use
flattened windows. The former zeros sensory channels and the latter can use
all channels. Boundary correction means endpoint range improvement after
cue restoration. It does not establish map updating or pose relocalisation.
The joint MLP mixes both computations. Their hidden widths (24 + 26 vs 46)
give exactly 4,016 parameters each. Each fitted prior receives the same
5,760 windows and 120 updates. The nuisance target is a fixed random
sinusoidal projection of inputs, which can retain spatial information.
The untrained bank has zero training exposure. Priors are frozen in Stage 2.
The development gate requires mean motion-only drift, absolute heading
error and restored boundary MAE each at most 65% of both random and zero
baselines, and restored MAE at most 85% of missing-cue MAE. The zero range
baseline is 3 m after uncentring. Calibration and analytic comparisons
are reported separately. None of these thresholds is confirmatory.

### Inference, controls and execution

A starts at integrated noisy motion and the backprojection of the latest
earlier cue through the transpose of a learned linear sensor model. It
takes 16 gradient steps toward the final sensory observation and temporal
prior. The range prior assumes static boundaries across the gap. Pose
relaxes toward odometry and has no generative coupling to the boundaries.
A at K=0 is its uncorrected prior. B and C learn an initial seven-component
state and categorical budget from the state, residual and visibility.
They choose once per window from 0, 1, 2, 4, 8 and 16 steps. They have no
within-refinement stopping decision. Training marginalises routes and
budgets. Frozen inference uses the mode clipped to the cap. All three
learn the withheld range, bearing and uncertainty from the seven estimates.
Sensor generator parameters are trained through task error. There is no
privileged inverse or independently calibrated likelihood in A/B/C.

C can bypass, invoke the spatial pair or invoke a nuisance pair. A learned
linear translator and output adapter bridge the novel encoding and priors.
The relevant modules execute together. Submodule ablations zero selected
output fields before adaptation and still charge executed operations.
Individual route removal reselects among available routes. Perturbation
cyclically permutes the primary contribution at fixed norm. Frozen swaps
keep the learned interfaces. C_removed trains from scratch with the primary
route unavailable. C_fixed trains an always-on spatial route. C_general and
C_random replace the primary pair with joint and untrained alternatives.
B_general and recurrent_general use always-on joint transfer. The direct
baselines are a current MLP and a generic GRU. Architectures differ in
capacity and hand-coded odometry. A null acute effect under bypass says
little about whether a better interface could exploit the prior.

Use Adam at 0.008 for 80 batches of 48 B windows. The objective adds
lambda times expected inference MACs divided by 10,000, a provisional
order-of-magnitude scale. Training executes all candidate paths. Counts
include actual dense forwards, recurrent gate matrices and explicit
transpose products. Only selected rows execute at evaluation. Scalar
arithmetic, trigonometry, backpropagation, optimisers, and memory traffic
are excluded. A dense MAC count is neither physical nor biological energy.
The per-row lifetime column charges prior, learning and optional adaptation
plus one inference window. The sunk column removes prior cost. Swaps only
change inference and retain the original training bill. The 0.6 m criterion
and 0.05 m or 5% matching margins concern boundary MAE and forward MACs
only. First crossings use saved native checkpoints. Minimum feasible cost
uses the final cap panel. Break-even counts require a match and positive
inference savings. Empty cells indicate no comparison. Fixed models run
only at native cost. These diagnostics do not imply matched joint accuracy.
