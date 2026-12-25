# CompNeuro engineering brief v0.1 | Sensory correction

25 December 2026 · PROPOSED development pilot · subject to CompNeuro review

## Why this test

Does optional refinement reduce position error enough to justify its
cost when a recurrent learner receives the same sensory and motion
evidence? Can the learner limit the damage from unreliable returning cues?
This tests a specific distinction between direct learning and inference
(CN-01, CN-05–CN-09, XP-02). It cannot establish human perception.

At 77972e87c0a63249b90d676dd21dec5bbc0728e6, the repository reports
that shared odometry narrowed earlier differences. The diagnostic
applied a calibrated position update after the estimation loop. Its
benefit could come from that update alone. Misleading cues increased
error. The specialist translator also degraded standalone performance.
See docs/mechanistic_validation.md sections A–C. These are REPORTED TEST
observations. Recheck against the checkout and local evidence.

## Minimum change

1. Inspect run_mechanistic.py, diagnostic_correction.py, diagnostic_models.py,
   diagnostic_probes.py, diagnostic_report.py and config/mechanistic.json.
   Locate the existing representation runner and tests. Reuse the paired
   generator, causal prefixes, estimator interfaces, cost ledger and
   manifest. Add an opt-in versioned configuration and focused tests.
   Leave all prior commands and archived outputs reproducible.
2. Use paired histories with identical trajectory, motion noise and
   available observations across models. Maintain continuous, missing,
   valid restored, misleading and remapped conditions as separate cells.
   Keep the aligned square case as a controlled first test. Do not claim
   that it tests rotations or cross-family transfer.
3. Give all primary learners the same noisy motion, integrated estimate,
   uncertainty, available cues, masks and permissible training calibration.
   Document dimensions, hidden state, resets, trainable weights, losses
   and exposure. Keep condition labels, future cues, true pose, layout IDs
   and target geometry out of inference. Fit preprocessing and calibration
   only on training data. Split by parent and seed before fitting.
4. Compare a recurrent direct estimator, A and B with matched access to
   correction. Include the same fixed endpoint correction applied to the
   direct estimate and a no-correction control. Separate the effect of
   correction from the number of refinement steps. Log actual steps and
   stopping overhead. If K only scales a post-processing rule, label the
   result accordingly. Do not infer adaptive inference from that contrast.
   Use an explicit history-aware analytic reference and a simple cached
   mapping fitted to training examples. State reference assumptions.
5. Hold training pressure fixed for the primary diagnostic. Vary executed
   refinement at frozen evaluation independently of cue reliability,
   memory and exposure. Use paired runs and separate capacity-matched
   and compute-matched comparisons. Report unmatched cells. Count input
   preparation, routing, executed updates, failures and training costs
   separately, including any work that could not be measured.
6. Retain C as a diagnostic. Check standalone, translated and downstream
   competence before interpreting removal. If intact, compare relevant
   and unrelated removal on history-required versus current-sufficient
   trials, with matched generalist, random, fixed-routing and bypass
   controls (CN-03, CN-06). A disabled route that was never used cannot
   establish that specialisation is unnecessary. Defer C expansion.

## Primary readout and interpretation

At the first return, compare paired position error in metres under
restricted and available refinement. Compare this difference between
valid restored and continued missing cues. Show absolute errors for all
conditions, including misleading and remapped returns, and the direct
plus fixed-correction control at comparable cost. Report boundary error,
executed cost per window, matched-accuracy comparisons, uncertainty and
individual seed results. Windows within one seed are repeated measures.

- Direct sufficiency is challenged if matched direct and cache controls
  consistently lose to refinement on independent data at comparable cost.
- A direct learner with the same correction matching A/B weakens the need
  for iteration. No selective benefit or excessive overhead weakens the
  efficiency claim. Accuracy gains on valid cues can coexist with harms
  on misleading cues.
- No selective impairment or no matched specialist advantage weakens
  recruitment only if competence and actual use were established.
- An endpoint-only task cannot identify persistent updating. If needed,
  propose a separate matched-endpoint history probe before extending it.

## Acceptance and stop rules

Test deterministic replay, split isolation, unchanged historical defaults,
equal inputs, future-cue invariance, no hidden condition flags, actual
cap enforcement, missing and infeasible outcomes, cost sums and recovery
of known synthetic contrasts. Run python -m pytest -q. Add and run one
small development example with a fresh output path. Document its exact
command, configuration, manifest, per-seed results and missing evidence.

Before any scale-up, recover generating models and relevant parameters
under plausible noise on independent simulations. Report a confusion
matrix and parameter error or bias. Fix budgets, seed plan, meaningful
margins and recovery criteria before evaluation. These choices are open
(DL-10). Stop at development if key comparisons are unmatched, a cap
does nothing, information leaks, performance saturates, recovery fails
or the mechanisms remain indistinguishable (RM-02–RM-03, XP-06).

## Separate steering work

The reported steering smoke test failed all required final turns
(docs/steering.md, Local smoke audit). Audit executable turns, acquisition
and reward sparsity before interpreting transfer. Keep that work separate
from this diagnostic. Verify SP-01–SP-08 and SP-13–SP-16 with scripted
replays, matched causal audio and independent scoring before claiming
cross-platform parity. Preserve all historical runs. No CETUS submission.
