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

## Results · REVISE · 27 December 2026

Frozen source 5f4165003c97347386bc7b5a97fd7d465ec9d031. Baseline 131
tests, focused 9, both complete runs 134 passing tests. Development took
48.2 s and verification 63.2 s. Driver RSS before the added analysis was
579440 and 575888 KiB respectively. Both returned PASS, PASS, PASS,
REVISE, PASS. The historical experiment and its original gate report
remain available. No progression or change to shared methods.

| Verification panel | Current | Retention | Updating | Cache |
|---|---:|---:|---:|---:|
| Original method, same new environment | 89% | 41% | 35% | 49% |
| Same paired trials, unsigned | 100% | 99% | 98% | 71% |
| Primary paired signed | 100% | 100% | 97% | 92% |
| Half combined amplitudes, signed | 100% | 100% | 55% | 51% |
| Higher response noise, signed | 100% | 87% | 85% | 58% |

G4 passes for these four known generators. Primary 95% parent bootstrap
intervals were 100–100%, 100–100%, 93–100% and 86–97%. Perfect samples
give degenerate empirical intervals, not certainty. Global permutation
p=0.001. Three updaters were called caches and eight caches were called
updaters. Pilot recall was 100%, 100%, 99%, 93%. An independent NumPy
replay reproduced the verification confusion matrix. Double-precision
retrieval changed 32 of 1,584 full-panel cache responses and reduced
cache recall by one point. The primary decision was unchanged.

The full reinforcing probe alone recovered 98% of updaters and 91% of
caches. Opposing motion alone recovered 32% and 51%. A post hoc range
check found all 100 reinforcing target half-differences exceeded the
largest within-anchor training half-difference of 0.378 m. The mean
target, updater and cache changes were 0.705, 0.706 and 0.320 m. Thus
extrapolation could explain separation. Signed scoring alone did not
improve every class. No claim of general cache exclusion follows.

G3 remains unresolved. On the unchanged 2,400 shifted movement rows
the cache averaged 0.133 m versus GRU 0.195 m over five fits. Paired
cache minus GRU was −0.062 m [−0.089, −0.036]. All seeds favoured cache.
No learned candidate cleared all original comparisons. G4 concerns
known generators only. No GRU strategy label follows.

Proposed RS entry (RS-08, CN-09, XP-06): validated local synthetic
discrimination for the frozen full-scale panel, with failures at half
amplitude and greater noise. Keep the study at REVISE. Proposed DL
entry (DL-10/11): retain paired probes alongside the original sampling
because unsigned errors confounded retention and cache. A future
within-range test should match displacement distributions before
attributing separation to transformation rules. No scale-up.
