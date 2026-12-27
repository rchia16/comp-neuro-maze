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
