# CN-DSU-R2 · Does the GRU respond like an updater or a cache?

## Prospective freeze · 27 December 2026

Parent a46c7c441b14a0adf558c19e2f07e95ed5a5eefd. Preserve
[R1](doorway_paired.md) and the [original gates](doorway_v0.1.md).
This bounded synthetic diagnostic addresses CN-09 and XP-06 v1.1 under
RM-03 and RS-08 v1.3. No SP change or confirmatory test. R1 separated
known strategies when required changes exceeded the training range.
Exploration with the old R1 pilot suggested large-movement GRU responses
resembled geometry, with poor recovery for smaller movements. The final
control additionally checks the 2D half-change norm. No fresh panel
opened before this freeze.

Use the README model and test environment in a clean Git checkout.
[Configuration](../config/doorway_gru.json) retains training, exposure,
scoring and margins. Pilot environment 1501 with fits 2501–2502.
Verification environment 1601 with fits 2601–2605. No adaptive tuning.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_doorway.py
python doorway_gru.py --panel pilot --out results/r2_pilot
python doorway_gru.py --panel verify --out results/r2_verify
```

## Matched movements

Reuse the 32 calibration and 100 test parents, both mirrored anchors,
delay, motion noise, endpoint, visible frames and 12-response design of
R1. The original full and half probes retain cancellation trials. The new
within-range panel compares lateral translation, rotation alone and
reinforcing combined movement. Each has both signs. Match signed lateral
half-change h exactly within parent. With wall depth D, translation t
and rotation a the combined value is t cos(a) + D sin(a). Use h for
translation alone and arcsin(h/D) for rotation alone.

Before seeing predictions, compute training minima and maxima by condition
03, 04 and 05 for absolute translation, absolute yaw, lateral half-change
and Euclidean half-change norm. Intersect feasible ranges on a 101 by 101
grid of h and combined yaw, draw one feasible grid index using environment
+ 7100, then use median feasible yaw index at that h. Abort on empty
support. No dropping parents or selecting by response. This matches
lateral change across movement types and enforces marginal training
ranges. It does not equate joint input densities, forward displacement,
or opening familiarity. Paired signs may cancel shared noise.

## Locked interpretation

Apply the same R1 four-class recovery gate separately on each panel
before interpreting the GRU. Use unchanged signed features, SD 0.16 m
per axis, recall >=75% in each class, each lower bound >50% and global
permutation p<0.05. Use the original analytical updater and fixed raw
nearest-neighbour bank, without fitting to GRU responses.

Reload each frozen GRU and replay its original first 512 rows as a check.
Compare native predictions on the probes without added response noise.
For each anchor take half the predicted vector for negative movement
minus half the vector for positive movement. Calculate Euclidean distance
in metres between GRU and each reference half-change. Average six pairs
per parent. Report cache distance minus geometric distance. Positive
favours geometry. This contrast cancels a constant localisation bias.
It does not measure absolute localisation or prove an internal algorithm.

Use paired crossed bootstrap over parents and fits (2,000 draws, 95%
percentile, environment + 8200). A label requires all of the following.

- Known strategies pass recovery for that panel.
- The entire interval favours the reference by more than 0.05 m, with
  the same direction for every fit.
- The reference distance upper bound is below 0.15 m and it is closer
  than unchanged retention on over half of parents for every fit.

These are the original practical margins applied symmetrically to
response changes. Otherwise report unresolved, including possible
mixtures and unmodelled direct mappings. Both full and matched panels
must be geometry-like and all five R1 gates must pass for progression.
Half amplitude is sensitivity only. Never substitute it or a favourable
subset. Separate the original Gate 3 accuracy comparison from similarity.

Read gru.json for R2, paired.json for R1 and gates.json for original
scoring. gru_FULL.npy (lowercase panel name) indexes fit, row, coordinate
aligned with the corresponding probe NPZ. gru_manifest.json hashes
artifacts and records total elapsed time. The inherited runner manifest
records upstream provenance and driver RSS before diagnostic replay.

## Results · REVISE · 27 December 2026

Frozen revision acbf1a2900b07a220c08165c55a734fd6a795bbf.
Pre-edit 134 tests passed, focused 12, then 137 on each panel.
Pilot and verification completed in 49.9 and 67.6 s. Upstream driver
peak RSS before paired replay was 578668 and 578788 KiB respectively.
The archive contains the checkpoints, manifests and independent replay.

Both runs passed gates 0, 1, 2 and the R1 full-scale recovery gate.
Gate 3 failed, as did the additional within-range requirement. On 2,400
shifted movement rows, mean absolute localisation error was 0.154 m
for GRU and 0.128 m for cache. Cache minus GRU was −0.026 m with
95% interval [−0.044, −0.008]. Cache had lower error in all five fits.

### Fresh verification

Positive differences below mean closer to geometric response changes.
Intervals resample 100 whole test parents and five training seeds.

| Probe | Updater recall | Cache recall | Difference in metres [95% interval] | Label |
|---|---:|---:|---:|---|
| Full | 96% | 85% | 0.141 [0.127, 0.154] | Geometry-like |
| Half combined amplitude | 60% | 43% | 0.068 [0.060, 0.075] | Unresolved |
| Within range | 55% | 48% | 0.021 [0.016, 0.025] | Unresolved |

The pilot also returned geometry-like, unresolved and unresolved.
Independent NumPy replay agreed within 7e-7 m for every GRU fit and
reproduced all six recovery matrices. Float64 retrieval changed the
matched verification difference from 0.0209 to 0.0204 m.

On full reinforcing movements, mean lateral half-change was 0.704 m
for the target, 0.704 m for geometry, 0.632 m for GRU and 0.316 m for
cache. Sensitivity to a novel combination is compatible with a direct
mapping that adds motion contributions. It does not establish an
explicit spatial state. Under matched movement, required lateral
half-change ranged from 0.259 to 0.371 m. The GRU was closer to the
updater in every fit but even the upper bound missed the 0.05 m
margin. Known updaters were called caches 45 times and caches were
called updaters 52 times. This does not justify assigning either
strategy to the GRU. The signed paired contrast and absolute error
answer different questions because constant anchor errors cancel.

Proposed RS-08 entry: local synthetic verification only. R2 distinguishes
responses at full scale but fails the matched criterion and learned
accuracy gate. No scaling. Proposed DL-10/11 entry: retain the explicit
unresolved outcome under CN-09 and XP-06. Before further model expansion,
consider testing alternative movement orders with matched magnitudes
only if known generators predict practically different endpoints.
