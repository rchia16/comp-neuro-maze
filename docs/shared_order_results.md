# Doorway order pilot · REVISE

28 December 2026 · CN-AM-ORDER-01 · local synthetic verification

[Methods and frozen criteria](shared_order.md) were published at
[ae1527c](https://github.com/rchia16/comp-neuro-maze/commit/ae1527cd0d0fdda63cdc03043e5e922b1fefaab3)
before generating the three verification exports. The
[AudioMaze source](https://github.com/rchia16/auditory-maze/tree/8b28eb3b8e2bc045005813d43f3af8a66d152873)
was read-only. Verification used the same sources and configuration as
development. Only reporting, plot spacing and a labelled post hoc
calculation were added after verification.

## What failed

A trained response table can give almost exactly the same judgements as
an explicit updater. On 1,728 held-out stimuli the two noiseless generators
agreed on the side of the doorway every time. Mean separation was 3.10 mm
overall and 4.65 mm on the 1,152 turns. Changing movement order shifted
the correct response by 0.651 m on average. The lookup produced 0.650 m
and the GRU 0.601 m. Even a motion-only control using a constant doorway
anchor reproduced the full 0.651 m shift. The initial doorway location
cancels when two responses with the same final heading are subtracted.

Each entry below is correct classifications out of 72 independent
stimulus panels conditional on three fitted bank pairs, 24 trials per
panel. In pairwise rows the comparator is first and the updater second.
The seven-way rows follow current, hold, additive, nearest, interpolated
lookup, GRU and update. No ties or discarded responses.

| Comparison | Left/right | XY position | Gate by readout |
|---|---|---|---|
| Seven-way | 71, 70, 59, 54, 8, 34, 29 | 72, 72, 69, 70, 41, 33, 23 | Fail, fail |
| Nearest vs update | 63, 45 | 72, 64 | Fail, pass |
| Lookup vs update | 30, 40 | 56, 25 | Fail, fail |
| GRU vs update, secondary | 52, 48 | 46, 60 | Fail, fail |
| Additive vs update, secondary | 64, 69 | 72, 69 | Pass, pass |

Seven-way accuracy was 325/504 for side and 380/504 for XY. Both omnibus
permutation tests gave p = 0.001. In the XY comparison with lookup only
9/24, 10/24 and 6/24 true updater panels were identified. Pooled updater
recall was 34.7% with a 95% Wilson lower bound of 24.8%. Lookup recall was
77.8%. The nominal permutation p = 0.049 for this pair cannot compensate
for a failed recall criterion. Side gave p = 0.724. Both 12-trial and
higher-noise comparisons also failed against lookup. Capped rays gave the
same pass/fail pattern as PCM. The full per-fit results, bounds and
permutation tests are in report.json. These tests use the same panels
and are not independent corroboration.

## Interpretation and limits

Mean noiseless position errors in metres were 0.250 for nearest, 0.257
for GRU, 0.340 for lookup and 0.340 for update. The updater carries its
initial 0.340 m anchor error through the rigid transformation. Its
geometric calculation was accurate given that estimate. Different
decoders and priors confound accuracy as an indicator of strategy. The
GRU was trained afresh and cannot establish the mechanism of the R2 fits.
Its pairwise XY screen passed in development and failed in verification.
No synthetic listener is a participant. Human noise, lapses, use of
motion cues, repeated-door familiarity and response feasibility remain
unknown. No parameter recovery, efficiency, recruitment or transfer
claim follows (CN-09, XP-01/06, AM-04/07, RM-03).

**Post hoc check.** Run `python order_separation.py ../result_verify`.
Under the stipulated independent 0.15 m Gaussian error, equal priors,
exact knowledge of both mean response vectors and zero lapses, the
optimal expected two-way accuracy is Φ(‖μ₁−μ₂‖ / (2σ)) per panel.
This follows by projecting onto the line between means. The mean is
52.97%, maximum 53.35%. Independent lapses and reducing the observation
to a sign can only discard information. This is an expectation under
the simulation, not a bound on a finite observed proportion or a human
effect estimate.

**Proposed RS-08 entry and DL-11 rationale.** Retain the failed synthetic
screen. Do not use these order effects alone to classify people or
advance to CETUS. Before another pilot, require prospectively separated
responses under a realistic noise range. A candidate is a held-out
composition of familiar turn segments with an unpredictable intermediate
query, tested against caches that can also store prefixes. Check the
predicted separation before implementing it. No protocol change made.

## Engineering verification

- 137 CompNeuro tests before, 143 after. AudioMaze reported 80 passes,
  four missing-dependency failures and one skip on the initial run.
  With OpenCV and edge-tts 7.4.2 installed, 84 passed and the optional
  real LSL test skipped because pylsl was absent. No hardware work.
- Used hash-checked GitHub source snapshots. All 203 AudioMaze Python
  and JSON files matched, along with the exporter assets and example
  TSVs. CompNeuro omitted only two Finder metadata files. The mock had
  120 pose rows and three matched 11-ray snapshots. Both scorers gave
  20, 15, 15, 5, −10 and 60 percentage points. Maximum normalised
  PCM-to-ray discrepancy was 0.00251 or less. No clipping, path or
  deterministic replay check failed. The first development audit indexed
  one assignment per quartet instead of four. Corrected before freeze
  and reran it on all development responses. The separate audit then
  reproduced 60/60 verification matrices and agreed with the update
  calculation to within 3.1 × 10⁻¹⁵ m. This is a second calculation
  by the same investigator, without independent human review.
- Python 3.12.16, PyTorch 2.6.0+cpu, NumPy 2.3.5, SciPy 1.17.0,
  AMD EPYC 9V74, single-thread CPU. Verification fitting and scoring
  took about 65 s across both channels. Each fitted GRU has 4,578
  parameters and an estimated 82,144 MACs per trial. Each nearest
  bank holds 4,320 labelled trials. No inference-cost comparison.
  The targeted engineering checks do not establish full SP-08 parity.
