# Engineering pilot | 23 December 2026

## Decision

**Do not run confirmation.** All six policies complete the software pipeline.
The behavioural summary cannot yet identify the generating policy. None of
12 held-out seed/model cases had a uniquely correct nearest-centroid match.
Every run had at least one early or late primary success cell at zero or one.
Only two mirrored opportunities contributed to each cell. No mechanism
ranking, automaticity, preserved flexibility or human effect is established.

## Checks performed

- Before revision, the supplied v3 suite passed all 17 tests. An independent
  Experiment 1 direct-only smoke check yielded validation MAE of 0.263 and
  0.274 m for seeds 0 and 1. The original supervised scripts and configs
  have not been rewritten. Prior results are retained outside Git.
- Synthetic scores in tests/test_flex.py reproduced +20, +15, +15, +5,
  −10 and +60 pp for A, F, early I, late I, J and selective entry. Tests
  include infeasible cells, missing choices, contact debouncing, cardinal
  route feasibility, successful scripts, motion signs, dynamic clearance,
  frozen weights, actual linear operations and the four-step optional path.
- 12 jobs crossed six native policies with seeds 11 and 12. The pilot
  used lambda 0.01 and 40 training episodes, evaluated after 0, 16 and
  40 episodes. 12,480 records were written. Of these, 2,112 represented
  infeasible caps and 10,368 valid starts included 3,128 successes. This
  pooled count is a completeness check, not an experimental success rate.
- No recorded cap overrun. Peak executed dense MACs across the primary
  matched pair at all checkpoints are shown below. H allowed every model
  to act. A, B and C had less computation available. Fixed-cost policies
  have no primary restriction contrast. Their numerical differences are
  diagnostics only, even where displayed as zero in the figures.

| Policy | R peak | H peak |
|---|---:|---:|
| Reactive | 132 | 132 |
| Feedforward | 204 | 204 |
| Recurrent | 276 | 276 |
| A | 1,338 | 330 |
| B | 990 | 306 |
| C | 1,047 | 288 |

A restart from the 40% checkpoint of job 0 produced byte-identical
decompressed final trial records. The second run added head/encoder swaps
and randomised template order. The primary contrasts were unchanged.
The pilot was executed from uncommitted local source. Its recorded commit
is the local ignore-file base only. Use the source digest and study hash
in the pilot manifest to identify the actual code. The GitHub source
branch was checked at 91837947c09b14ee0aad12c56eff656497d6cde6.
The implementation baseline was the workspace comp-neuro-v3.zip archive.

## Timing

Four local CPU workers completed the release pilot including plotting in
43.6 seconds with about 149 CPU seconds total. Output occupied about 7.4 MB.
A prior run took 49.9 seconds. These are local measurements only.

The development plan has 80 jobs and confirmation has 800. As an order of
magnitude, scaling 149 CPU seconds by 800/12 and by 8/3 checkpoints × 4
variants gives about 29 CPU hours for similar decision workloads. Scaling
all work by the 50-fold episode ratio instead gives about 138 CPU hours.
These are planning scenarios, not bounds. Additional model widths,
stopping, control counts, filesystem overhead and report scaling can
change them substantially. At 20 concurrently running workers these
scenarios correspond to roughly 1.5–7 hours plus queues and reporting.
Benchmark each architecture on CETUS before setting walltimes or funding
a run. PBS execution and full-scale aggregation remain unverified.

## Development required

1. Increase independent layouts and training exposure. Verify that policies
   actually learn the familiar route before calling it familiar. Inspect
   branch reachability by the agents, behaviour under matched perturbations,
   gate collapse, common random number sensitivity and the forward bias.
2. Verify expert competence and compare matched exposure, width, pretraining
   costs and execution. Recheck challenge binding by architecture on data
   independent of confirmation. Validate smaller policies and augmented
   variants end to end. The engineering pilot exercised native models only.
3. Align movement, cue timing and goals with final AudioMaze settings.
   The current shared export uses surrogate discrete approaches and a
   timbre-invariant feature interface. Human manifest replay, continuous
   heading, perceptual salience matching and delayed retention have not
   been validated. Do not compare raw latencies across the systems.
4. Require out-of-sample recovery and parameter sensitivity before linking
   behaviour to a mechanism. Freeze meaningful performance and preservation
   margins, primary model comparisons, seed justification and a hierarchical
   binary analysis with layout and run effects. No inferential claim should
   be based on the present two-seed bootstrap.
5. Validate full-scale resource use, set site-appropriate PBS limits and
   archive a reviewed prediction set before seeing confirmatory human data.
   Upstream paper reproductions and open-arena analyses remain separate.
