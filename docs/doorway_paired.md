# CN-DSU-R1 · paired response recovery

## Prospective freeze · 27 December 2026

Parent b72fc5b6073d63f51cf7902d55243305f8332089 remains available.
Keep the [v0.1 methods](doorway_v0.1.md), training, bank, exposure, masks,
noise, original conditions and Gates 0–3. This is a separate synthetic
development diagnostic for CN-09 and XP-06 (revision 1.1). No change to
SP, confirmation, resource interventions or CETUS (RM-03, RS-08).
The original primary recovery confused 48/100 updaters with caches.
Exploration on the archived pilot suggested paired recovery was feasible.
Freeze before opening the two new panels. No tuning between panels.

From a clean checkout with the README model and test extras, run

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_doorway.py
python doorway_paired.py --panel pilot --out results/r1_pilot
python doorway_paired.py --panel verify --out results/r1_verify
```

Use [settings](../config/doorway_paired.json) with environment 1301 and
fits 2301–2302 for development, 1401 and fits 2401–2405 for verification.
These are disjoint from v0.1. Each panel reruns the original experiment
using run_doorway.execute. The paired probe adds no training. The original
G4 remains a comparator in gates.json. Read paired.json for the R1 decision.

## Diagnostic

doorway_paired.py selects one delay per parent, alternating four and seven
frames. At each mirrored stationary anchor use both signs of translation
alone, translation with reinforcing yaw and translation with opposing yaw.
This gives 12 responses. Use the original isolated amplitudes from 03/04
jointly, since the original 05 halved each amplitude. Retain the half-dose
comparison. Opposing motion may cancel. Retain every case regardless of
net displacement. No curved path is added to these probes. The parent
split name describes its source, not the counterfactual path.

Use the same observed anchor, masks and paired innovations as 02.
Only occluded increments change. The stationary endpoint is identical.
Current MLP predictions therefore carry over exactly. Reapply the held
and analytical rules and query the same raw nearest-neighbour training
bank. The comparator is a specific fixed cache, not all retrieval rules.
A larger-than-trained joint displacement may expose failure to extrapolate.

Add independent isotropic Gaussian response noise SD 0.16 m per axis,
seed environment + 6000. For each probe take half the mean left-coordinate
difference between negative and positive movements across mirrored
anchors. Also take half the difference between positive and negative
anchors averaged over directions. Retain these six signed contrasts.
The scorer uses the experimental pairing, never true target magnitude,
strategy identity, internal state or cost as a feature. Centroid labels
are known only for calibration and evaluation. Compare nearest Euclidean
centroids from 32 validation/fresh parents on 100 shifted parents. Use
the first current fit for calibration and the last for assessment.

The sole primary G4 panel is full_all_signed_0.16. Keep >=75% recall
for each class, every 95% lower bound >50% and global within-parent
permutation p<0.05 (999 permutations, 2,000 parent bootstrap draws,
seed environment + 6001). A failure requires revision. Require all five
gates to pass. Report sensitivity at SD 0.40 m, four-response subsets,
half-dose combinations and three unsigned mean Euclidean errors on the
same trials. Reuse noise draws across comparisons. No fallback panel.
The signed and unsigned summaries differ in dimension and content.
Intervals condition on fitted centroids, cache and environment.
This measures recovery of known synthetic responses, not the GRU's
internal mechanism. Recovery cannot override failed learned transfer.

full.npz and half.npz save rows in parent, probe, anchor and direction
order. Predictions have axes row, strategy and coordinate. Innovations
use parent, strategy, probe, anchor, direction and coordinate. Strategy
order is current, held, geometry, cache. Paired manifest hashes outputs
and records total wall time. Original manifest records the reused runner
and its historical upstream base. R1 starts at the parent specified here.
