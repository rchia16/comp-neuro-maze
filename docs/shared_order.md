# CN-AM-ORDER-01 · synthetic identifiability pilot

## Freeze · 28 December 2026

This local diagnostic asks whether observable final doorway judgements
distinguish updating from simpler strategies (SF-01/05, CN-09, AM-04/07,
XP-01/06 and RM-02/03, revision 1.1). The earlier R2 result remains
unresolved in range. This is a new synthetic task and new GRU fits.
RS-06/08 revision 1.3 documents the limits of the previous mock.
No change to SP v2.0, FLEX IDs, R2, participants or progression authority.
Use SP-02/08/11/13/15/16 as references. See the pinned source hashes,
seeds, thresholds and geometry settings in [config](../config/shared_order.json).
AudioMaze main 8b28eb3b8e2bc045005813d43f3af8a66d152873 is read-only.
CompNeuro parent fb3cda48e2010ca020b3905d6bde8d28c4461b19.

## Reproduction

In the CompNeuro experimental branch root with Python 3.12, install the
README test/model dependencies plus SciPy. Use CPU, one thread.

```bash
git clone https://github.com/rchia16/auditory-maze.git ../audio
git -C ../audio checkout --detach 8b28eb3b8e2bc045005813d43f3af8a66d152873
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q
python export_order.py ../audio dev ../order_dev
python run_order.py ../order_dev dev ../result_dev
python export_order.py ../audio verify ../order_verify
python run_order.py ../order_verify verify ../result_verify
python audit_order.py ../order_verify ../result_verify
python plot_order.py ../result_verify
```

Use empty destinations. Only the offline exporter imports AudioMaze.
The fit, response simulation, scorer and audit run on exported files.
Keep the archives from each run, including failed cells. The export
manifest hashes each input. The run report records versions, losses,
fits, scores, confusion matrices, output hashes and time. Raw arrays
are grouped by panel, strategy, trial and coordinate. The rightmost
matrix column is unresolved. Statistics follow config order, then
motion-only and truth. Clock time includes training and both channels.
Cache storage, GRU MACs and parameter counts are descriptive only.

## Scope and observables

Join every committed v0.4.2 example observation to trajectory by attempt,
map, pose revision and coordinates. Do not use its choices or the seed-based
longitudinal mock answers as listener responses. Verify both native scoring
implementations on the shared arithmetic fixture. Render new doorway scans
with longitudinal.stimuli.Scanner, default engine gain, pan, boundary
mixer and PCM24 conversion. No knocks or per-trial normalisation. Keep the
first 24,480 stereo samples at 48 kHz, up to the second sweep's first
onset. Estimate normalised depth from the peak FFT bin of each 20 ms
tone using known onset and pitch law. This is an optimistic calibrated
observer. The paired capped rays are an engineering control. Neither
represents human sensory uncertainty. No ongoing cue during the move.

At a fixed start, vary opening depth, lateral centre and width. Each
independent fit uses 80 training layouts for each of two disjoint banks.
Depth 2.25–2.95 m in training, 2.06–2.18 and 2.97–3.09 m on test. Lateral
magnitude 0.18–0.92 m and width 0.76–1.14 m. Each test quartet contains
near/far × left/right. Randomly permute the four angle and length
combinations across the quartet. Reuse the same scan across six
counterfactuals per door, without feedback or carryover. Still and
straight are controls. Turn first or last through a 0.5 s arc in either
direction with a matched straight segment, at 1 m/s. Match distance,
duration, total yaw, scan and final heading within each order pair.
Train on 30/40/45 degrees and 0.7/1/1.3 m. Interpolate at 34/42 degrees
and 0.9/1.1 m. Include zero padding to 1.8 s. Commands are perfect
self-motion information, held for 100 ms, replayed at 100 and 50 Hz.
The still control is a stationary judgement. This prescribed trajectory
is separate from AudioMaze self-paced navigation. No motor or device
timing, load, closed-loop steering, learning curve or full SP parity
is claimed. The two candidate readouts are a proposed left/right sign
and a proposed egocentric forward/left estimate in metres. Neither is
a validated response interface in the existing longitudinal study.

## Competing generators

Train on the same factorial examples within each bank, with true
egocentric endpoint labels, including stationary judgements. One scan
and ordered commands are the only inference inputs. Each template bank
and responding bank has different layouts and GRU initialisation.
No true test pose or labels enter predictions. No fitted subject identity.

- Current predicts the training mean after all cues disappear.
- Hold keeps the ridge-decoded stationary anchor. Additive subtracts
  total forward distance and then rotates by total yaw, ignoring order.
- Nearest retrieves the closest raw scan and command sequence with
  CompNeuro's Euclidean cache. An additional lookup learns independent
  ridge regressions from scan to response per familiar command and
  interpolates across turn magnitude and length, keyed by sign and order.
  It can mimic transformations without integrating a path.
- Direct uses the existing GRU head, 32 hidden units, MSE, Adam 0.005,
  36 fixed epochs, batches of 256. No early stopping or selection.
- Update rotates the stationary estimate after subtracting displacement
  integrated along the ordered path. All ridge penalties are 0.1.
  Motion-only replaces the anchor by its training mean. Order effects
  alone can follow from motion alone, since the door cancels in a pair.

Architectures, access ablations, hard-coded priors, storage and arithmetic
are unequal by construction. This tests behavioural identifiability,
without ranking resource efficiency or inferring the GRU's internal state.

## Frozen decision rule after development, before independent verification

Development seed 32131 showed near-equivalence of lookup and update
(13/24 and 12/24 correct in paired PCM XY recovery). Retain both.
No threshold search. Verification seeds 63211, 74317 and 85421 each
give 24 disjoint quartets per class, 72 total conditional on three fits.
At each seed, add 3000 for assignment and response noise, 1000/1001
for GRU fits. Use first seed +4000 for permutation tests.

- Require pinned sources, complete exports, matched scorer values,
  deterministic PCM replay, separated layouts, collision-free paths,
  replay agreement within 1e-6 and decoded vs capped features within
  0.005 normalised units. Block on engineering failure.
- Add independent Gaussian error of 0.15 m per axis and replace 5%
  of responses in expectation by uniform draws in a ±2 m square.
  The binary observation is the noisy lateral sign. These assumptions
  lack human calibration. Use mean squared Euclidean discrepancy for
  XY and Bernoulli negative log likelihood with known noise for side.
  Score entire 24-trial panels. Ties within 1e-10 count as failures.
- For each readout, require seven-way recovery and separate update
  versus nearest and update versus interpolated lookup comparisons.
  Each class must reach 75% recall in **each** fit and pooled lower
  two-sided 95% Wilson bound above 50%. Require omnibus accuracy
  permutation p < 0.05 within each comparison, shuffling labels within
  each panel 999 times with plus-one correction. All tests must pass.
  Bounds are conditional on banks and do not estimate human uncertainty.
- Otherwise REVISE. Report other pairwise comparisons, a 12-trial
  subset, 0.30 m stress and capped rays as sensitivities only.
  No alternative rescues a failed primary. No trial exclusions, additional
  experiments, CETUS, or mechanism claims. A positive screen would
  still require parameter recovery and an independent human feasibility
  study under appropriate review.
