# Research status · implementation, reported results and blockers

**RS · Revision 1.2 · 25 December 2026**  
**Decision — revise before scaling.** The revised navigation pilot still struggled to identify the generating models. The specialist rarely ran in the representation study. All six steering models failed every required final turn in the reported smoke test. CETUS confirmation remains **BLOCKED** (RM-02–RM-03).

## RS-01 — Source provenance and confidence

The 25 December review checked both GitHub main branches. These commits identify the source inspected. The exact source used for each historical run requires its own manifest.

| Source | Inspected revision | Evidence available |
|---|---|---|
| P6 · [CompNeuro](https://github.com/rchia16/comp-neuro-maze/commit/77972e87c0a63249b90d676dd21dec5bbc0728e6) | `77972e87c0a63249b90d676dd21dec5bbc0728e6` | Recovery, representation, mechanistic and steering code, configurations, tests and reports |
| P7 · [AudioMaze](https://github.com/rchia16/auditory-maze/commit/8b28eb3b8e2bc045005813d43f3af8a66d152873) | `8b28eb3b8e2bc045005813d43f3af8a66d152873` | Release and longitudinal software, validation reports, example manifest and synthetic fixture |

**Evidence limits (SF-05).** SNAPSHOT-IMPLEMENTED denotes source inspected at the stated revision. REPORTED TEST denotes an outcome documented by the repository. Original CompNeuro run manifests, checkpoints and trial tables were unavailable for independent verification. Git excludes the representation, mechanistic and steering result directories. AudioMaze includes synthetic examples. No experiments or test suites were rerun for this update. No result is CONFIRMED.

### Earlier sources retained from revision 1.1

- P1: inspected local `comp-neuro-maze.zip` dated 23 Dec 2026, ZIP comment/commit `6efce86ba4c67c58f3e738a9f680ef7d30be260d`. Relevant source files and docs inspected; no new tests run, no remote synchronisation. Source content establishes historical implementation only. Run results below are documented by the snapshot, not independently recomputed.
- P2: project chat CompNeuro 23–24 Dec reporting separate representation-first Stages 0–3; underlying code and run artefacts not inspected.
- P3: AudioMaze project release/progress chats (v0.3.1–v0.4.2); no AudioMaze repository snapshot or actual hardware logs inspected here.
- P4: two Library experiment briefs v3, 24 Dec 2026, now reorganised. These are requested specifications, not tests or implementation receipts.
- P5: Parent and project instruction/chats for EEG, fMRI and wearable plans; proposals only.

## RS-02 — Computational: Experiment 1

**SNAPSHOT-IMPLEMENTED (P1):** root scripts for direct/recurrent estimators; Model A/B/C; generator and specialist bank, controls, cost instrumentation, teacher replay generation, remapping, frozen spatial evaluations, map accumulation and preliminary grid navigation. File presence checked (model_direct.py, model_a.py, model_b.py, model_c.py, observations.py, train.py, compare_models.py, evaluate.py, resource_cost.py, sequential.py, navigation.py, docs/implementation.md). Nine abstract features, not audio (CN-02).

**REPORTED TESTS in snapshot docs/verification.md:**
- v0.2: 60 maze parents, 180 episodes, 11,082 observations. Known-map analytic inverse and capped-range sanity checks. v0.2.2: 240 variants, 720 teacher replays, 44,328 rows; paired width profiles, held-out parent and hash checks. Neither constitutes autonomous navigation or biological data.
- v0.3: 17 tests passed. Short supervised smoke, 13 completed runs at fe30ab4, one seed, two epochs; wider sweep interrupted. Illustrative direct error 0.263 m and 288 executed dense MACs/observation versus A 0.381 m/987 MACs, B 1.604 m/860 MACs, C specialised 1.462 m/2013 MACs, C random 1.456 m/2006 MACs. This is undertrained validation-only engineering data, not a fair confirmatory mechanism ranking.
- Two-seed penalty smoke: 8 B/C runs (0 and 0.02 penalties). Seed 0 small cost decrease; seed 1 selected checkpoints no change at this resolution. Penalty wired, not consistent learned efficiency. No external data download or upstream Pybrid/Zhang numerical reproduction established in snapshot.

**Pending:** independent replication, complete matched controls, adequate exposure, generalisation/parameter recovery, proper accounting of operations, access to external human task data and paper reproductions. Do not infer a specialist benefit or metabolic savings.

## RS-03 — Computational: legacy Experiment 2 FLEX engineering pilot (23 Dec; P1)

**SNAPSHOT-IMPLEMENTED** code includes experiment2.py, flex_policy.py, flex_world.py, flex_episode.py, flex_score.py, analyse_flex.py and tests/test_flex.py. REPORTED TEST in docs/pilot.md; actual code used in pilot was uncommitted local source, identified by study/source hash in its run manifest; 23 Dec snapshot not automatically exact executed source. Historical pilot preserves Experiment 1. Results:
- Original 17 tests passed before revision; independent direct-only Experiment 1 smoke had validation MAE 0.263, 0.274 m for two seeds.
- 12 jobs: six native policies × seeds 11 and 12; lambda 0.01, 40 training episodes, frozen assessment at 0, 16, 40 episodes. 12,480 records, 2,112 infeasible cap cells; 10,368 valid starts included 3,128 successes (completeness count, not a meaningful pooled performance rate).
- No reported cap overrun; A/B/C had reduced optional computation, fixed-cost policies lacked meaningful primary restriction contrast. Peak dense MAC R/H A 1338/330, B 990/306, C 1047/288, reactive 132/132, feedforward 204/204, recurrent 276/276. These values are legacy pilot-specific.
- Synthetic scorer matched +20, +15, +15, +5, −10, +60 pp for A, F, I(early), I(late), J, F_S respectively; synthetic fixtures, not empirical effects. Resume from 40% checkpoint reportedly byte-identical final decompressed trials.
- **Scientific gate failed:** 0/12 uniquely correct nearest-centroid held-out seed/model matches; at least one early/late primary cell zero or one in every run; two mirrored opportunities per cell.
- Local engineering runtime: 43.6 s across four CPU workers (~149 CPU seconds; ~7.4 MB output). Not CETUS timing.
**Decision:** do not run confirmation. No mechanism ranking, automaticity or preserved flexibility supported. Legacy discrete/surrogate approach and abstract/timbre-invariant observations; continuous motion, actual auditory cue parity and delayed retention unvalidated. More training, layout diversity and mechanism recovery before scaling.

### RS-03a — Revised local recovery study v0.4.1 (P6)

**SNAPSHOT-IMPLEMENTED.** [Recovery audit](https://github.com/rchia16/comp-neuro-maze/blob/77972e87c0a63249b90d676dd21dec5bbc0728e6/docs/recovery.md), `rerun_recovery.sh`, `recovery_pilot.py` and `analyse_recovery.py`. The revised study used six policies, 128 starts per cell and eight training seeds per panel (201–208, then 301–308). Starts are repeated measurements. Layouts and training also changed. Keep these results separate from the original 0/12.

**REPORTED TEST.** Both panels had 0/384 primary cells exactly at floor or ceiling. On revised layouts, the original behavioural score recovered **11/48** generating policies in the pilot and **9/48** in the repeat. Chance expectation without ties was 8/48. Seed-block permutation p values were 0.126 and 0.388. Additional behaviours yielded 15/48 and 10/48. In the repeat, C called the spatial module on about 47% of decisions. Removing it changed 0.68% of primary outcomes compared with 1.59% for the other module.

**Interpretation.** More precise measurement left weak discrimination for this classifier and these six policies. Routing frequency alone gives little evidence of causal use (CN-03, XP-02).

## RS-04 — Representation-first Stages 0–3 (P2, P6)

**SNAPSHOT-IMPLEMENTED.** The [development audit](https://github.com/rchia16/comp-neuro-maze/blob/77972e87c0a63249b90d676dd21dec5bbc0728e6/docs/representation.md), `run_representation.py` and `config/representation.json` now provide repository evidence beyond the earlier chat report. This supervised square-replay study is separate from both navigation pilots.

| Stage | REPORTED TEST |
|---|---|
| Regression | 65 tests before changes, 83 after. Both stop paths, FLEX scoring and 352 exact replays passed. |
| 0 · Identifiability | History reference 86.33% and 83.20% against a 50% current-observation ceiling on the paired probe. Full blackout reduced the history ceiling to 50%. |
| 1 · Specialist competence | Both seeds passed narrow standalone criteria on encoding A. Analytic references performed better. |
| 2 · Novel sensory learning | 44 fits. Model A missed the 0.6 m boundary criterion. B, C and the routed generalist first crossed it at 1,536 windows. |
| 3 · Functional contribution | No consistent specialist advantage. The primary route executed on 0/512 ordinary new-size windows and 1/1,024 informative paired windows. |

**Frozen evaluation on new square sizes.** Selected rows from the repository report, averaged over seeds 401 and 402 and penalties 0 and 0.01. The paired sign task is a separate probe. The penalties do not add independent seeds.

| Learner | Pose error (m) | Boundary MAE (m) | Dense MACs/window | Paired sign accuracy |
|---|---:|---:|---:|---:|
| Current MLP | 0.791 | 0.111 | 1,040 | 50.0% |
| Recurrent | 0.321 | 0.375 | 35,136 | 81.4% |
| A | 0.122 | 0.967 | 1,120 | 84.2% |
| B | 0.152 | 0.283 | 4,152 | 84.4% |
| C | 0.154 | 0.293 | 5,565 | 85.0% |
| C_general | 0.154 | 0.292 | 5,547 | 85.3% |
| C_random | 0.151 | 0.286 | 6,417 | 84.0% |

The current MLP achieved low local boundary error while guessing the displacement sign. B improved boundary MAE from 0.582 to 0.283 m with refinement, but its mean budget stayed constant across probes. The two seeds, single geometry family and unequal access to integrated motion limit interpretation. Independent replication, upstream numerical reproductions and final testing remain PENDING.

### RS-04a — Targeted mechanistic diagnostics (P6)

**SNAPSHOT-IMPLEMENTED.** [Targeted diagnostic report](https://github.com/rchia16/comp-neuro-maze/blob/77972e87c0a63249b90d676dd21dec5bbc0728e6/docs/mechanistic_validation.md), `run_mechanistic.py`, `diagnostic_correction.py`, `diagnostic_models.py`, `diagnostic_probes.py` and `config/mechanistic.json`. The pilot used seeds 401–402. Fresh seeds 501–502 repeated selected contrasts at zero penalty within the same square family. This narrows the source of the earlier differences. It does not replicate the full study.

**REPORTED TEST**

- **Motion.** Shared integrated odometry reduced recurrent drift from 0.367 to 0.125 m in the pilot and from 0.320 to 0.124 m on fresh seeds. Differences in capacity and how the estimates entered each model remained.
- **Sensory correction.** On fresh seeds at K ≤ 16, B's first-return position error was 0.387 m with continued blackout, 0.137 m with valid restored cues and 1.066 m with a decoy. The calibrated update followed the existing inference loop on aligned, straight paths. These trials cannot distinguish endpoint correction from persistent spatial updating.
- **Specialist interface.** On fresh seeds the module's boundary MAE was 0.306 m with native inputs, 0.303 m with the ideal transform and 1.625 m with the learned translator. The primary route ran on 0/256 ordinary pilot windows and 0/128 verification windows in this diagnostic. An ideal input swap alone did not improve the downstream estimator. The transfer interface and downstream use remain unresolved.
- **Engineering checks.** The report records 98 tests passed, an exact same-seed match for six tables and checks of 2,022 interface and correction rows. These checks apply to the diagnostic revision only.

## RS-05 — CompNeuro continuous steering v2 (P4, P6)

**SNAPSHOT-IMPLEMENTED · abstract development pilot.** [Steering report](https://github.com/rchia16/comp-neuro-maze/blob/77972e87c0a63249b90d676dd21dec5bbc0728e6/docs/steering.md), `run_steering.py`, `steering.py`, `steering_checks.py`, `steering_transfer.py`, `analyse_steering.py` and `tests/test_steering.py`. The runner supplies pooled range features, prior motion and contact at 50 Hz. It includes automatic forward motion, signed steering, a self-paced practice option, scripted route checks, resource limits and separate frozen-backbone response heads. The full auditory study in CN-04–CN-09 remains REQUESTED DESIGN.

**REPORTED TEST.** Six local CPU jobs used one seed (11), penalty 0.01, 12 training segments and assessments after 0, 8 and 12 segments. The final unrestricted panel contained one straight catch and five required turns (±45°, ±90°, +60°).

| Policy | Final unrestricted exits / 6 | Peak R / H dense MACs per decision |
|---|---:|---:|
| Reactive | 1 | 139 / 139 |
| Feedforward | 0 | 211 / 211 |
| Recurrent | 1 | 283 / 283 |
| A | 1 | 1,345 / 265 |
| B | 1 | 829 / 313 |
| C | 1 | 886 / 295 |

**No required turn succeeded in any job.** Only the straight catch produced successes. Neither direction of the final FLEX2 shift succeeded. The cap reduced peak work in A/B/C and left the direct policies unchanged. The report found no mismatch across 70,069 evaluation decisions and numerical agreement for 60 uniform polygons with an adjacent AudioMaze map file. The corresponding AudioMaze revision was unspecified.

**BLOCKED.** The turn floor prevents a useful mechanism comparison. Familiar-route memory, matched causal audio, timed replay across repositories, delayed retention and recovery remain unverified. Geometry agreement alone cannot establish shared sensory evidence. The PBS script is present and cluster execution remains unverified.

## RS-06 — AudioMaze supervised pilot and longitudinal software (P3, P7)

Historical release summaries from P3 are retained below.

| Release | Reported project changes |
|---|---|
| v0.3.1 | Approved with requested revisions: protocol descriptions, spatial/depth-ray demos, accessibility/familiarisation, path guidance, calibration, settings locks |
| v0.4.0 | Familiarisation revised, screening added, personal depth calibration removed, counts/durations/difficulty configurable |
| v0.4.1 | Distinct boundary-contact sound, configurable spatialised scanning; C1 default; comparison experiment removed, updated demos |
| v0.4.2 | Edge-TTS speech and global voice/rate, immutable speech banks, continuous trajectory and sensory observations, optional audio recordings, shared LSL markers and BIDS-inspired data organisation, QC/reconstruction tests |

**SNAPSHOT-IMPLEMENTED · supervised pilot.** The [v0.4.2 release record](https://github.com/rchia16/auditory-maze/blob/8b28eb3b8e2bc045005813d43f3af8a66d152873/docs/RELEASE_VALIDATION_v0.4.2.md) reports 65 tests passed. The later baseline reported 64 passed and one optional LSL skip. The environments differed. Earlier v0.1 reports of 13 offline checks remain historical. Real contact feedback, including the earlier double-knock concern, still requires device-level verification.

**SNAPSHOT-IMPLEMENTED · separate longitudinal engineering protocol v1.0.** The [operator guide](https://github.com/rchia16/auditory-maze/blob/8b28eb3b8e2bc045005813d43f3af8a66d152873/docs/LONGITUDINAL.md), `longitudinal/` code and [example manifest](https://github.com/rchia16/auditory-maze/blob/8b28eb3b8e2bc045005813d43f3af8a66d152873/examples/longitudinal/manifest.json) identify `AudioMaze-longitudinal-1.0`. Planning, discrete and smooth navigation, attempt journals, scoring, replay, QC and exports are present. This schema and its controls do not establish implementation of the SP v2.0 automatic-forward steering curriculum (SP-01–SP-08).

**REPORTED TEST.** The [23 December validation report](https://github.com/rchia16/auditory-maze/blob/8b28eb3b8e2bc045005813d43f3af8a66d152873/docs/LONGITUDINAL_VALIDATION.md) records 85 tests passed with optional LSL enabled. The original plan and 54 stimulus validation rows matched byte for byte. Two partial synthetic visits each delivered 53 attempts at 48 kHz with no native QC errors or warnings. The report records PCM replay for 48 navigation segments and a successful screening restart.

The separate [synthetic scorer fixture](https://github.com/rchia16/auditory-maze/blob/8b28eb3b8e2bc045005813d43f3af8a66d152873/examples/longitudinal/expected.json) specifies A = +20, F = +15, early I = +15, late I = +5, J = −10 and F_S = +60 percentage points. The report records the expected values. These are arithmetic checks. The forward-only driver and simulated participants supply no evidence about human discrimination or learning.

**PENDING.** Verify SP parity with fixed actions, matched evidence and independent exports (SP-08, SP-13–SP-16). Physical stereo, audibility, timing, BLV co-design, fatigue, recall, EEG synchronisation and participant outcomes remain unverified.

## RS-07 — Human and translational work (P4/P5/P7)

PROPOSED: longitudinal behavioural pilot, pre/post EEG and subsequent fMRI. Human study design, ethics approval, enrolment, sample size, training settings, device validation, scanner access and measured results not confirmed. EEG software features (LSL, timing/exports) are different from scientific data. Wearable smart-glasses/depth/SLAM investigation exploratory; VITURE + Muse concept pending device/SDK capability evidence. Open-space exploration and grid-like analysis deferred. No evidence that BLV population can already use new mapping efficiently or that trained brains recruit a specific area.

## RS-08 — Current decision and action

**CETUS confirmation remains BLOCKED.** Keep all pilot results and identifiers separate. The following work is pending under RM-02–RM-04 and XP-06.

1. Recover original manifests, effective configurations, source hashes and per-seed outputs. Link each report to the source actually executed. Record missing evidence explicitly.
2. Compare direct and iterative estimators with matched motion and sensory correction. Test misleading cues and a matched endpoint correction control. Retain C as a diagnostic until competence survives translation and selective downstream use can be tested (CN-03, CN-06, CN-09).
3. Resolve the steering floor on fresh development runs. Verify feasible turns, resource restrictions and recall before interpreting transfer. Check shared geometry, evidence timing, causal audio, identifiers and scoring independently in both repositories.
4. Require model and parameter recovery, independent validation, frozen predictions and measured cluster resource requirements before reconsidering scale. No campaign authorisation follows from this review.

### Reproduction record

Commands below are repository entry points for fresh local runs. They were not executed in this review. Exact original invocation, hardware or duration remains unknown wherever the cited report omits it.

| Study | Documented command or example | Reported environment and output |
|---|---|---|
| RS-03a | `bash rerun_recovery.sh results/local_recovery` | Five local CPU workers, about 34 and 33 s per panel excluding analysis and branch replay. Original checkpoint audit requires separate evidence. |
| RS-04 | `python run_representation.py` | Apple M1, Python 3.10.18, Torch 2.5.1, one thread, 51.86 s. Report cites base `f59de506` plus manifest source hashes and `results/representation_dev`. |
| RS-04a | `python run_mechanistic.py` | Apple M1, one Torch CPU thread, 24.64 s. Report cites `results/mechanistic_validation`. |
| RS-05 | `python run_steering.py --smoke --model B --out results/steering_b` | Example for B only. Python 3.12, Torch 2.6 CPU. Six jobs took 15.93–67.32 s each through the last checkpoint. Report cites `results/steering_checked`. |
| RS-06 | `python -m longitudinal validate` and `python -m longitudinal synthetic --stage early --data /private/tmp/aml-engine04/early --limit 53` | Python 3.11. See the validation report for the paired late visit, optional dependencies, QC, replay and export commands. |
