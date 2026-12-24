# CompNeuro · Continuous auditory steering and maze transfer

**Implementation brief v2.0** · Pair with `AudioMaze_Experiment_Instructions.md`.
Use section 8 as the shared specification. Leave Experiment 1 unchanged. Implement the new training and assessment pipeline in Experiment 2 alongside the legacy navigation pilot.

## 1. Scientific objective

Retain Experiment 1 and develop Experiment 2 to investigate the computational mechanisms underlying the transition from effortful interpretation towards automatic, efficient and flexible spatial behaviour.

**Central research question**

How does learning reduce dependence on computational resources while preserving the ability to respond to unexpected environmental changes?

**Central hypothesis**

Repeated experience enables increasingly efficient spatial processing, reducing the need for additional computation during familiar tasks while preserving the capacity to selectively recruit additional processing when environmental uncertainty increases.

The competing hypothesis is that resource optimisation encourages inexpensive associations that compromise flexibility. A second possibility is that a controller becomes proficient at steering yet transfers poorly to a new action space. Test both on original mazes and stationary spatial judgements.

Computational automaticity is operationally defined as reduced dependence on additional processing at maintained performance.

Do not equate computational automaticity with conscious experience, perceptual integration or biological metabolic efficiency.

## 2. Retain the competing models

Preserve the existing naming conventions and implementations.

| Model | Proposed mechanism |
|---|---|
| Direct feedforward | Direct sensory-to-spatial learning |
| Direct reactive | Direct sensory-to-action learning |
| Direct recurrent | History-dependent learning |
| Model A | Iterative predictive coding |
| Model B | Hybrid predictive coding with learned initialisation and adaptive refinement |
| Model C | Hybrid predictive coding with adaptive recruitment of pretrained spatial computations |

Retain capacity-matched, compute-matched, generalist, unrelated, random-module and fixed-routing controls.

Allow specialised computations to be bypassed. Establish whether their recruitment contributes causally to behaviour.

## 3. Experiment 1 — Efficient spatial inference

### Aim

Determine which computational mechanisms acquire accurate spatial estimates with the lowest computational expenditure.

### Objective function

Preserve the existing supervised spatial inference investigation.

$$
J_1 =
\mathbb{E}\left[
L_{\mathrm{spatial}}
+\beta L_{\mathrm{uncertainty}}
+\lambda C_{\mathrm{inference}}
\right]
$$

Retain the existing adaptation-cost checkpoint selection procedure.

Preserve the following components.

- Existing model implementations and configurations.
- Supervised spatial estimation.
- Resource-penalty sweeps.
- Specialist module controls.
- Accuracy–cost Pareto frontiers.
- Existing validation tests and results.

Document architecture-specific objectives separately.

Experiment 1 must remain independently executable. Do not introduce Experiment 2 dependencies into its execution requirements.

## 4. Experiment 2 — Continuous steering and transfer

### Training task

Train every eligible architecture on seeded, non-branching courses with forward motion and signed yaw-rate control. Implement the section 8 curriculum, paired self-paced comparator, same-device action limits and fixed clocks. Save legacy pilot configurations and results separately. Do not train the main steering policy on the original maze battery.

### Inputs and outputs

- Use the same causal stereo stream as AudioMaze or a common frozen causal feature extractor operating on that stream. Specify sample rate, channels, frame length, hop, lookback, feature delay and normalisation fitted on training data. Charge preprocessing to the budget. Verify stereo cues survive extraction. Never use future samples or the end of a scan before it is available.
- Preserve the synthetic distance-input and mixed-feature baselines as explicitly labelled `input_mode=abstract` engineering controls. Their performance cannot establish auditory learning. Keep them separate from `stereo` and `causal_features`. If matched rendering is unavailable, report the auditory comparison as pending.
- Match access to past commands, permitted movement feedback and contact information. Declare any self-motion channel separately. No true pose, goal coordinates, reference path, signed error, future geometry, hidden sound parameters or condition labels may enter the matched policy. A task instruction can specify the goal in the same terms available to people. Check that reward history cannot act as a navigation cue.
- At each control tick emit one bounded steering value or the matched three-level key command. The optional self-paced training comparator adds a forward enable bit. Evaluate both arms in automatic-forward tests. Cross-task transfer uses the original maze action set or a separate stationary choice. Log decisions before and after the adapter.

### Training objective

Minimise the expected cost per scheduled training segment.

$$
J_2 = \mathbb{E}[w_f F_{fail} + w_c C_{hit} + w_t T_{used}
+ w_u U + \lambda C_{inference} + \gamma C_{adaptation}]
$$

- `F_fail` is one for any unsuccessful segment, including timeout, wrong exit or collision. `C_hit` is one for a collision. Set its extra weight to zero unless a higher penalty for collision than timeout is justified in advance.
- `T_used` is elapsed time divided by the deadline on success and one on failure. Default its weight to zero for fixed-speed steering. Avoid redundant distance penalties. `U` is mean squared change in normalised steering over the scheduled ticks. Default its weight to zero and report smoothness separately.
- `C_inference` is the sum of executed operations divided by a fixed development reference for the full interval. Report actual work to termination separately for early stops. For training cost comparisons prevent cheap failure by charging unused ticks at a locked reference rate on failures. Keep imputed penalties distinct from actual work. `C_adaptation` is separately metered learning/update cost normalised to a fixed exposure block. Apply it once at block level. Set γ to zero in the primary sweep and during frozen evaluation.
- Choose weights using development only. Bound all costs and make failure dominate any saving in time, smoothness or compute. Test idling, deliberate collision, looping and always-straight policies. Compare success and cost separately at matched performance.
- Train the primary autonomous condition from task outcomes with the same learning framework and exposure allowance where feasible. No direct rewards for hidden geometry, centreline error, representation quality, specialist use, automaticity or held-out choices. If sparse rewards prevent acquisition, shorten the training segments or simplify initial geometry. Label any supervised shaping as a separate ablation.

### Transfer without training on the test

An agent emitting steering alone cannot directly produce a discrete maze choice. Before the main comparison, give each architecture an equivalent control interface using disjoint practice stimuli. Use a fixed adapter if actions are equivalent. Otherwise fit a small matched-capacity action head on the same limited interface practice for each frozen checkpoint, with independent data and no backbone updates. Lock the procedure before testing, including observations, labels, optimisation steps and exposure. Freeze the resulting head for assessment. Keep route pre-exposure in explicit context or episodic memory with a defined reset rule. Verify recall of the familiar parent. Never claim familiarity for a model lacking access to that history.

Report zero-shot transfer, transfer after interface practice and offline decoder accuracy separately. Include an untrained-backbone control given identical head practice. A fitted diagnostic decoder establishes information availability only. If a comparable action or judgement cannot be produced, mark the cell unavailable. Never let a planner access the true map to rescue a failed policy.

### Decision deadlines

Use a deterministic simulated clock independent of hardware runtime. At tick k, make only the observation available at that tick accessible. Select a valid command for [k, k+1) using the fixed per-decision cap. Apply the same tick boundaries to human input and model actions. Mandatory processing must fit before optional refinement. Never pause the world for extra iterations. In the primary cap comparison vary operations and hold update opportunities fixed. Any explicit operations-to-delay simulation is a separate sensitivity analysis. Declare its throughput, hold the previous command until a decision arrives and log missed deadlines. Never infer biological time from operations.

## 5. Distinguish resource optimisation from resource availability

Implement two independent resource manipulations.

### Manipulation A — Resource pressure during training

Vary the cost of performing computation through the objective function.

Use the proposed initial penalty sweep.

$$
\lambda \in \{0,\ 0.01,\ 0.1,\ 1.0\}
$$

Normalise computational expenditure against a fixed reference established during pilot validation.

Evaluate whether increasing resource pressure changes the strategies acquired during learning.

Include a zero-penalty condition to establish whether computational savings emerge without explicitly rewarding efficiency.

### Manipulation B — Resource availability during evaluation

At predefined training checkpoints, freeze model parameters and experimentally restrict the computational resources available to complete the task.

This manipulation determines whether dependence on processing changes throughout learning.

Training pressure and evaluation restrictions must remain independently configurable and fully crossed.

## 6. Implement resource restrictions across all models

Implement two complementary assessments.

### Assessment A — Common computational budget

Measure executed computational operations per decision. Include the following components.

- Sensory encoding.
- Feedforward computation.
- Recurrent updates.
- Prediction-error calculations.
- Iterative refinement.
- Specialist routing and execution.
- Spatial memory operations.
- Planning and action selection.

Evaluate agents under the following computational budgets.

| Condition | Available computation |
|---|---:|
| Unrestricted | Native execution |
| Moderate restriction | 75% |
| Substantial restriction | 50% |
| Severe restriction | 25% |

Establish a common absolute reference budget using development runs. Also report within-model restrictions relative to each architecture’s native expenditure.

Lock budgets before confirmatory evaluation.

Do not recalculate budgets at every checkpoint, as this could conceal learning-related efficiency changes.

Measure actual executed operations rather than nominal network size or wall-clock runtime.

Match the available sensory channels, movement opportunities, starting
conditions and noise schedule. Allow observations to follow each chosen path.

### Assessment B — Mechanism-specific interventions

Implement architecture-appropriate restrictions.

| Model | Intervention |
|---|---|
| Direct feedforward | Evaluate native fixed-cost execution and independently trained smaller-capacity controls |
| Direct reactive | Evaluate native policy and matched lower-cost policies |
| Direct recurrent | Restrict additional recurrent deliberation where implemented, and separately manipulate memory availability |
| Model A | Restrict iterative inference updates |
| Model B | Restrict refinement following learned initialisation |
| Model C | Restrict refinement and specialist recruitment independently |

For Models A, B and C, implement configurable maximum refinement steps, initially testing

$$
K\in\{0,1,2,4,8,16\}
$$

Only evaluate valid architectural states. For Model A, zero updates may represent an uncorrected prior and must be labelled accordingly.

For Model C, independently evaluate the following conditions.

- Unrestricted recruitment.
- Restricted specialist budget.
- Specialist bypass.
- Relevant module removal.
- Matched unrelated module removal.

### Critical fairness requirement

A fixed feedforward network cannot simply perform half of a forward pass and produce a valid answer.

Do not artificially disadvantage fixed-cost architectures through arbitrary activation removal, layer deletion or weight masking.

Report infeasible budgets explicitly.

For the common resource-dependence comparison, additionally implement a matched optional deliberation architecture across model families, where technically appropriate. Every agent must produce a valid initial decision and may perform additional computational updates before committing.

Evaluate these augmented variants separately from the original native architectures.

Distinguish computational restriction, memory restriction, architectural capacity and sensory information restriction throughout the analysis.

## 7. Manipulate resource availability throughout learning

Save model checkpoints at fixed exposure intervals. Initially use 0%, 5%, 10%, 20%, 40%, 60%, 80% and 100% of the planned training exposure.

At 0% and before route exposure, label evaluations as acquisition.
Do not treat unlearned routes as familiar. At each checkpoint, follow
this sequence.

1. Freeze all trainable parameters.
2. Restore identical evaluation environments and random seeds.
3. Evaluate unrestricted navigation.
4. Evaluate each resource-restriction condition.
5. Evaluate familiar and modified environments.
6. Record performance and internal computational activity.
7. Restore the training state and continue learning.

Allow internal state and spatial memory updates during evaluation while preventing gradient-based learning.

Use separate evaluation copies to prevent contamination of subsequent training.

Include denser early checkpoints if pilot results indicate rapid initial learning.

## 8. Environmental flexibility and automaticity

### Shared protocol v2.0

Implement this specification in both projects. Use the same versioned fixtures and scorer outputs. Each repository must run independently. Preserve v1 sessions, original maps, legacy pilots and previous results. A v2 analysis must never silently pool them with the new study.

#### What participants and agents do

| task | Controls and role | Where it is used |
|---|---|---|
| `continuous` | Automatic forward motion and a single signed steering input | Main training and timed assessment of turns |
| `maze` | Existing self-paced controls, including the original discrete interface | Transfer to another controller, full routes and the FLEX battery |
| `stationary` | Sound clips and a spatial judgement without navigation | Transfer to a different response and test of spatial information |

Use `training_arm=continuous` by default. Support a separate `self_paced` comparison with the same generated geometry, auditory mapping and feedback. For the cleanest pacing comparison let the steering controller advance at the same speed only while a forward key is held. With the key released, freeze pose and keep sound live. Log stops and listening time. No reverse or free spin in this comparator. This differs from the original maze controls, which both arms use at assessment.

For a causal training comparison randomise people and independently assign model training runs. Match the planned sequence of geometric elements, scheduled practice time and control familiarisation. Report realised exposure, active seconds, stopped seconds and elements encountered. Use identical tests in both arms. With one arm, estimate learning and transfer without attributing gains specifically to continuous practice. Analyse any legacy timbre control separately.

#### Motion and clocks

- Use metres, seconds and radians. In the shared frame +x is forward at heading zero, +y is left and positive yaw turns left. Convert native coordinates at the boundary. Model the body as a disc. Store its radius and the centre path of the disc.
- During scored continuous segments, forward speed `v > 0` is set by the experiment. Control `u` lies in [−1, 1]. A joystick controls yaw **rate**. A mouse adapter maps signed movement rate using a locked gain and saturation. A held key maps left to +1, right to −1, neither or both to 0. Pilot one primary device profile. Record raw and applied commands. Match action quantisation in the model. Analyse different devices separately.
- At each fixed control tick, sample available input and hold the command until the next tick. No strafing, manual acceleration, camera snaps, automatic centring, route guidance or waiting in continuous mode. Emergency stop and withdrawal always work. An interruption ends the attempt with its reason.
- Let `h` be the physics step, `w = u × yaw_max` and `q = heading + w × h`. For constant commands integrate the arc exactly. For zero yaw use the straight limit. Store wrapped heading in [−π, π) and unwrapped heading for turn scoring.

      dx = v × (sin(q) − sin(heading)) / w
      dy = v × (cos(heading) − cos(q)) / w
      straight: (dx,dy) = v × h × (cos(heading),sin(heading))

- Pilot 100 Hz physics, 50 Hz control, 1 m/s forward speed and π/2 rad/s maximum yaw. These are engineering starting values. Validate against actual audio refresh, device lag, steering and reachable clearance before locking. Use a common tick origin, sensory update order and observation delay. Do not conflate control rate with the rate of new spatial evidence.
- Sweep the disc along the arc, including between samples. On a scored continuous segment, first contact ends movement and counts as failure. A directed exit-gate crossing by the deadline with no prior contact succeeds. Resolve simultaneous contact as failure. Waiting for a fixed recall cue never extends the movement deadline. For long practice courses, score individual segments, log each restart and resume only at a defined safe start. Preserve native maze collision rules.
- Reject impossible templates before evaluation. Verify collision-free traversal with a bounded controller at every speed. Check minimum turn radius `v / yaw_max`, disc clearance, available preview and approach length. A sharp wall corner must allow a rounded trajectory. Verify that always steering straight fails on required turns and succeeds on suitable straight controls.

#### Curriculum, preview and held-out tests

Train on seeded, non-branching courses. Keep exposure blocks and progression rules identical across implementations. Advance by a locked exposure schedule. Record incomplete levels. Use a disjoint practice set for control familiarisation. Include both directions of 45° and 90° turns in the initial practice block before the early comparison.

| Level | Practise | Manipulation |
|---|---|---|
| 1 | Straight corridors | Starting offset and width |
| 2 | Gradual curves | Left and right, varying radius |
| 3 | Alternating bends | Turn spacing and prediction |
| 4 | Defined turns | Left and right 45° and 90° heading changes |
| 5 | Openings and obstacles | Offset doors, narrowing and static avoidance |
| 6 | New sequences | Combine trained elements without route repetition |

The early block can be a brief progression through levels 1–4. Reserve **30°, 60° and 120°** turns for geometric transfer, subject to feasibility. Define angles as signed changes in outgoing heading. A right turn of 90° is −π/2 rad. Keep combinations of trained angles separate from untrained angles. Balance left/right, widths, approach lengths, speed and scan phase. Use a straight continuation and a mirrored turn as controls against guessing from timing. Keep moving obstacles and mid-run changes in a later, separately labelled block.

Render body-relative geometry throughout motion. Include front, oblique and lateral preview. A pilot candidate samples **+90°, +60°, +30°, 0°, −30°, −60°, −90°** from left to right. Those samples feed the renderer. They are never seven privileged distances in the matched model condition. Keep angular sample order, scan cycle, range, timing, gain, noise, occlusion and device latency explicit. Use the same mapping in continuous, original maze and stationary tests. Verify at the fastest speed that an audible left/right distinction occurs early enough to turn. If it fails, revise preview or slow the task before the study. Do not add a turn instruction, goal arrow, action cue or look through walls.

Vary **speed**, **geometry** and **sensory reliability** independently. Start with stable reliability and a common feasible speed for the main comparison. Pilot slower and faster strata on paired routes. Keep steering limits explicit. Faster travel changes turning radius and evidence sampling too. Include a fixed-speed, varied-preview assessment if attributing effects to available evidence time. Run remapping in its own block after core tests.

#### Transfer and exposure controls

1. Generate splits before training. Store family, seed, mirror/rotation group, geometry fingerprint and use history. Exclude reserved layouts, homologous transforms and evaluation variants from training, pretraining, tuning and checkpoint selection. Use separate matched sets for each visit. Never let a participant or an evaluation history encounter an exact surprise twice as a first exposure.
2. Use **L, M, W, S and U** maps from the existing library as self-paced assessments. Reserve some parents for familiar FLEX tests with fixed, equal pre-exposure in both arms. Give only this required exposure and control practice outside testing. Keep different whole families unseen for transfer, counterbalancing family roles across lists. If the library is too small, allocate across lists or add independently generated families. Do not relabel a reskin of a familiar route as novel.
3. Compare the trained controller on unseen sequences with the original maze controls on separate matched layouts. Counterbalance controller order on distinct sets. Include stationary judgements of turn direction, angle, opening position and width with no steering. For model comparisons declare the controller adapter or readout and its training history. Report missing counterparts. No test-time fitting to the answers.
4. At each early and late assessment, test first encounters without coaching, before any refresher, feedback block or remapping. Use equal, scripted familiarisation with the test controls on unrelated stimuli. Log exposure from assessments separately. Keep baseline, day 1 post-practice, week 1, week 4 and delayed retention distinct. In models match by exposure and freeze weights for first encounters. Claim retention only with a specified no-practice procedure.
5. The original maze battery below retains all nine FLEX IDs. Only familiar-parent maze trials enter its primary contrasts. Use `probe_id=null` for ordinary steering, novel-family transfer and stationary trials. Use `subtype` for straight, curve, trained_angle, heldout_angle, novel_sequence or other declared variants. A change to a known turn on a familiar parent is FLEX5. A new course containing a 60° turn is a held-out angle test. Optional continuous FLEX variants are a separate stratum. Keep FLEX6–FLEX8 route choices in self-paced mazes.

#### Comparing visits

- Define exposure by prescribed practice blocks and report executed control ticks and seconds. Match the first post-practice comparison to completion of the initial turns block and the late comparison to the end of planned training. Preserve assigned stages even for incomplete practice. Use separate evaluation histories and report dose deviations.
- Apply `task=continuous` to generated courses in either training arm. Use `controller_id=auto_yaw` or `paced_yaw` during practice and `auto_yaw` for the common turn test. Use `maze_discrete` for the original-controller transfer test and `stationary_choice` for judgement trials. Retain other variants under separate controller IDs.
- Distinguish first exposure to an **angle** from first exposure to a **layout**. An angle tested at an earlier visit is no longer unseen. Counterbalance disjoint angle sets across lists for genuine first-angle comparisons, or label repeat angles as untrained in practice but previously tested. Include previous maze and stationary exposure when counting angles. Report these strata separately.
- Use one shared plan per list with the same trial IDs, splits, controller limits, event definitions and seed schedule. AudioMaze exports the renderer specification and deterministic reference clips or features for scripted paths. CompNeuro consumes the plan and reproduces the cues causally on the agent's own path. Scripted replay alone cannot validate closed-loop behaviour.
- Evaluate a common absolute resource cap per decision across architectures within a controller test. If controllers have different decision intervals, report the rates and lock caps separately by controller before testing. Never interpret raw differences between unequal caps as transfer. Compare behaviour in reference conditions first.

#### Timed turn assessment

Use one isolated turn per scored approach. Define oriented entry, geometric turn-start and exit gates, an outgoing tangent and a steering window on the reference path. Lock the same speed, turn mix, duration and gates for R and H. Use fresh, counterbalanced paired variants. Record commanded and actual motion, including failures.

- Compute `turn_evidence` by paired replay against a straight continuation from identical poses, with matched renderer state and noise. Use the first sustained discriminable difference on the presented audio clock. Pilot and lock the threshold, duration and direction-discrimination check. Store estimated cue availability separately from detection. Use the same rule for the agent's accessible observation. Keep this event separate from FLEX change evidence.
- Define `turn_onset` as the first sustained correct-sign yaw above a locked threshold in the approach window. Also log first steering of either sign, wrong-way starts and false turns on straight controls. Retain onsets before evidence as anticipations or guesses. Avoid defining onset by eventual success.
- Report onset minus evidence in seconds. Report remaining signed distance along the reference path at onset to the turn-start gate, positive upstream. For time lead use turn-start crossing minus onset when both occur. Onset after evidence and before the gate is anticipatory steering. Compare with straight catch trials and jitter approach length. Flag absent evidence, pre-evidence turns and non-crossings. Right-censor missing responses at last observation and report competing contacts.
- Report signed and absolute heading error relative to the exit tangent, angular overshoot beyond the target in the turn direction, corrective yaw reversals, minimum disc clearance and lateral RMS error along the designated segment. Define path projection by ordered segment to avoid jumping between nearby legs. Fix direction, thresholds and debounce rules before testing. Report exit metrics only for observed exits, with denominators and failures beside them.
- For isolated assessments, score first-pass collision-free exit by deadline over all valid starts. Timeouts, wrong exits and contacts fail. Analyse by stage, load, angle, side, speed and layout family. Use the model and human resource roles defined below. Keep fast guessing, premature turns, device lag and speed–accuracy trade-offs visible.

#### Outcomes across tasks

Preserve A and F below as the primary pair for maze transfer and flexibility. Predefine these additional outcomes as secondary for the pilot. Decide sample size, meaningful effects and multiplicity before confirmation.

| Outcome | Estimand |
|---|---|
| Continuous skill | Change in collision-free exit probability on new combinations of trained turns at the locked speed under R |
| Continuous resource dependence | For those same turns, early minus late difference in the R−H success gap. Show all four probabilities and apply the same performance safeguards as A |
| Geometric transfer | At each stage and load, report first-pass success separately on held-out versus trained angles with corresponding feasibility and difficulty controls |
| Cross-controller transfer | Late minus early probability of reaching the goal on fresh unseen self-paced maps under R, with a fixed route-specific deadline. Balance family difficulty across lists |
| Spatial transfer | Late minus early stationary accuracy on fresh, balanced spatial judgements. Report direction, angle, width and offset separately |

Estimate continuous and maze success separately using the trial-level approach below. For continuous trials replace the FLEX factor with the prespecified angle or sequence class. Use balanced template weights. Treat multiple turns in a course as clustered observations. Estimate an optional 80% success threshold only where tested conditions bracket it, with uncertainty. Keep stationary response-signal delays separate from motion deadlines.

Report absolute success and uncertainty. Test arm differences in changes if randomised. A trained-controller gain alone is compatible with motor learning. Transfer across controls and judgements strengthens an account based on reusable spatial information. Neither proves conscious perception. Analyse first exposure separately from recovery. No automaticity claim if the reference deteriorates or the secondary memory task is sacrificed.

#### Contract extension and acceptance tests

Extend the common manifest below with `protocol_version=2.0`, `training_arm`, `controller_id`, `device_profile`, `input_mode`, `course_seed`, `family_group`, `split_hash`, `prior_exposures`, `level`, `turn_id`, `turn_angle_rad`, `radius_m`, `width_m`, `speed_m_s`, `yaw_max_rad_s`, `physics_hz`, `control_hz`, `scan_period_s`, `preview_m`, `reliability_id`, `delay_s`, gate geometry, thresholds and scorer version. Store privileged fields in evaluator data only. Store relative timestamps, raw/applied steering, pose, yaw rate, cue indices, clearance and contact in replay traces. Add `turn_evidence`, `turn_onset`, `turn_start_crossing` and `exit_crossing` events. Use null plus reason for undefined outcomes.

Before adding training runs or collecting data, both repositories must pass the same checks.

- From (0,0,0), hold v=1 and u=+1 at yaw_max=π/2 for 1 s in open space. Expect (2/π, 2/π, π/2). Mirror u for (2/π, −2/π, −π/2). Zero input yields (1,0,0). Require ≤10⁻⁶ m/rad error in offline deterministic replay and one physics tick for gate times. Test with a held command across render frames and different display rates.
- In a synthetic scored turn, evidence at 0.40 s, onset at 0.65 s and gate at 1.10 s yield 0.25 s latency and 0.45 s lead. A missing onset stays missing. Contact before exit fails. A matched straight trial has no turn latency. Verify pre-evidence, mirrored, wrong-way, angle-wrap and timeout cases.
- For continuous early R/H success 0.80/0.50 and late 0.90/0.80, expect a 20 percentage point reduction in resource cost. Re-run the separate maze fixture below. Reject accidental pooling by task, family, arm or speed.
- Compare hashes, available cues, event sequences and scores using identical fixed actions and exported fixtures. Compare paths only under identical actions. Test that renderer noise, frame timing and evaluator metadata cannot reveal a held-out condition. Document any unresolved parity, device timing or accessibility checks.

#### Original maze battery

Use `probe_id` values FLEX0–FLEX8 in plans, logs, scoring and exports.
Reserve C0, C1 and C2 for AudioMaze scanner designs. Keep the sound
mapping fixed for the main geometry tests.

| Probe | Condition | First response to score |
|---|---|---|
| FLEX0 | Unchanged familiar layout | Continue, explore or switch spontaneously |
| FLEX1 | Symmetric narrowing or widening | Maintain safe passage or adjust when required |
| FLEX2 | Asymmetric displacement of one boundary | Correct lateral position towards a feasible path |
| FLEX3 | Door introduced, compressed, expanded or displaced | Align with the opening or choose a feasible alternative |
| FLEX4 | Local obstruction | Avoid the obstacle and continue along the route |
| FLEX5 | Unfamiliar turning angle | Adjust heading into the new corridor |
| FLEX6 | Familiar route closes | Take a valid detour |
| FLEX7 | Beneficial shortcut opens | Choose the shorter available route |
| FLEX8 | Non-beneficial opening appears | Retain the better route or reject the alternative |

Use the pre-exposed subset of the original L, M, W, S and U routes.
Add branches in versioned copies where needed. Keep originals intact.
Use static variants first. Keep dynamic events in a separate stratum.
Hold out the exact modifications. A familiar parent may be practised.
For unfamiliar transfer, hold out whole families including reflections
and rotations. Test sound remapping separately in a familiar/new layout
by original/changed mapping design, including a timbre-only control.

Match each changed trial to a FLEX0 template by parent, approach, body
clearance, target, controller, time limit and sensory settings. Record
a common anchor and score gates. Balance side, order and variant across
conditions. Use fresh equivalent variants for each first exposure.
Keep feedback, retries, repeated adaptation and first encounters apart.
For immediate transfer, allow ordinary sensory and contact information
but no corrective coaching. Preserve within-trial memory. Freeze model
weights. Start relearning from a separate checkpoint copy with updates
enabled and record cumulative adaptation exposure.

- On FLEX1 and equivalent cases, maintaining course can be correct.
  Classify correction as unnecessary instead of assigning zero latency.
- Select FLEX2 instances requiring a lateral correction without a detour.
  Test both shift directions. Exclude impossible or trivial designs
  during fixture construction, before observing test behaviour.
- On FLEX6–FLEX8 verify alternatives with an offline planner using actual
  movement constraints. Match FLEX7/FLEX8 local salience, approach and
  opportunity. Require inferable downstream utility and a predeclared
  path-cost margin. Reject ties. Score unknowable choices as exploration
  only. Disable route guidance and prevent goal or rendering leaks.
- For dynamic changes, lock trigger, swept clearance and clock rules.
  Never move a boundary through the participant or agent.

#### Comparable evaluation cells

For both the maze battery and the separate timed turn test, use
fixed-duration approach segments with a local goal beyond the
decision. Start from a standardised pose with matched approach history.
Pilot 12 seconds, then lock one duration and the same movement limits
for both projects. Score full maze runs separately. Full-route latency,
success and efficiency cannot replace the segment outcomes.

| Analysis role | AudioMaze | CompNeuro |
|---|---|---|
| Early | Day 1 immediately after initial practice | Prespecified early checkpoint after route exposure |
| Late | Week 4 before refresher | Final planned training checkpoint |
| Reference R | NAV | Unrestricted native execution |
| Challenge H | DUAL_HIGH | Prespecified feasible restrictive evaluation budget |
| Additional levels | DUAL_LOW, memory-only controls | Other budgets, refinement and specialist controls |

Use development runs to lock the early checkpoint and one common
absolute H budget per controller before testing. Record the fraction, actual
cap and units. Verify that H limits optional work and permits a valid
action. If no such cap exists for an architecture, report the contrast
as unavailable. Report fixed-cost models separately at native cost.
Do not substitute an ablated or smaller model. Do not choose a budget
per test result. Human load has no numerical conversion to compute.

Require FLEX0 and FLEX2 in both R and H at both visits/checkpoints,
with matched controls specifically reserved for FLEX2 in each cell.
Keep paired FLEX7/FLEX8 opportunities. For direct comparison, replay
the eligible human design cells in simulation in addition to the full
sweep. Compare equivalent opportunity distributions and report input,
history or movement mismatches. Never force identical trajectories
after different actions. A first human encounter only approximates a
frozen-weight evaluation.

#### Shared outcome definitions

For the maze battery only, let P(t,c,b) be the probability of reaching the local goal within the
locked interval at stage t, probe c and resource condition b. Use all
valid starts. Count timeout and behavioural noncompletion as failures.
Report technical failures, withdrawal, missing visits and retries
separately. Use matched FLEX0 controls for each contrast. Use the same
FLEX0 reference set in the primary contrasts and interaction below.

    D_R(t,c) = P(t,c,R) − P(t,c,H)
    D_F(t,b) = P(t,FLEX0,b) − P(t,FLEX2,b)
    A = D_R(early,FLEX0) − D_R(late,FLEX0)
    F = D_F(early,H) − D_F(late,H)
    I(t) = D_R(t,FLEX2) − D_R(t,FLEX0)
    J = I(late) − I(early)

- **Primary automaticity contrast A.** Positive means reduced dependence
  on the challenged resource. Require maintained or improved absolute
  performance under R and H. Check floor, ceiling and speed–accuracy
  trade-offs. In people also require preserved recall relative to the
  matched memory-only condition. In models confirm the cap was binding
  during development and report actual computation at each checkpoint.
- **Primary flexibility contrast F.** Positive means the FLEX2 penalty
  shrank under challenge. Require preserved FLEX2 success. A decline in
  FLEX0 alone cannot support improved flexibility. For a claim of
  preserved flexibility require a prespecified non-inferiority margin
  and adequate absolute performance. A null change is inconclusive.
- **Secondary interaction J.** Positive means the additional resource
  penalty on changed versus unchanged segments increased with practice.
  I(t) must also equal D_F(t,H) − D_F(t,R). This behavioural interaction
  alone cannot identify renewed computation.
- Repeat D_F and I separately for other probes with their own matched
  controls. Avoid averaging shortcuts, detours and local corrections.
  Report all component probabilities and differences in percentage points.

#### Planned shortcut contrast

    F_S = Pr(new branch given FLEX7) − Pr(new branch given FLEX8)

Score the first committed gate crossing among valid choices at each
stage and resource condition. Report both probabilities, subsequent
reversals and spontaneous switching on unchanged branching trials.
Report counts assigned, reached, committed and missed. Missing choices
are never correct rejections. Show bounds by assigning missing choices
to each extreme in opposite directions across FLEX7 and FLEX8.

#### Analysis and verification

Fit trial-level binary success models with stage, resource condition,
probe and their interactions. Estimate the contrasts above on the
probability scale with equal weights across matched templates. Account
for repeated observations within participant or independent training run
and for layout families. Include order and random slopes where estimable.
Use participant or run and layout uncertainty, never independent-trial
standard errors. Report 95% intervals, effect sizes and individual curves.
Analyse the two systems separately. Compare predicted directions and
patterns on held-out data without pooling people and random seeds.

For the maze battery, preregister A and F as the primary
pair. Use Holm correction at familywise 0.05 for the two improvement
tests per prespecified comparison. Predefine meaningful margins, minimum
success and preservation tests before confirmation. Account separately
for multiple model comparisons and other confirmatory outcome families.
Treat J and F_S as planned secondary analyses. Report uncertainty if
cells are sparse. Do not infer a mechanism from significance alone.

Use this synthetic scoring fixture in both repositories. Entries are
successes out of 100 valid starts per cell, unrelated to sample size.

| Stage | FLEX0 R | FLEX0 H | FLEX2 R | FLEX2 H |
|---|---:|---:|---:|---:|
| Early | 80 | 50 | 70 | 25 |
| Late | 90 | 80 | 85 | 70 |

Expected percentage points: A = +20, F = +15, I(early) = +15,
I(late) = +5 and J = −10. For 8/10 and 2/10 committed new-branch
choices on FLEX7 and FLEX8, expect F_S = +60 points. Always entering
or always avoiding gives zero. Test missing and infeasible cells too.

## 9. Model measures supporting the shared contrasts

Use section 8 for shared success outcomes. Evaluate continuous turns
and original maze transfer separately at each scheduled checkpoint.
Do not convert repeated frozen evaluation to training. Save each
evaluation state before and after familiar-parent context exposure.
Use separate copies per probe and budget. Any delayed-retention model
must specify an intervening state or forgetting process. An unchanged
checkpoint is a stability control only.

Use the shared definitions for scoring. Keep the training objective
separate. For each model, training penalty and checkpoint, repeat the
resource contrast across all feasible budgets. Preserve unavailable
cells and distinguish common-cap from within-model analyses.

### Computational re-engagement

    R_C(t,c) = C_modified(t,c) − C_matched_FLEX0(t)

Use unrestricted execution. C here means mean executed operations per
decision over matched post-anchor windows, separate from collision cost
in the training objective. Report pre-anchor baselines, decision counts,
planning and inference components, window coverage and subsequent
recovery. Test whether targeted restriction reduces appropriate
corrections. A fixed-cost agent can change behaviour without changing
its operation count. Keep R_C separate from behavioural I and J.

### Minimum computation required

    B*(t,c) = minimum feasible budget b with P(t,c,b) ≥ criterion

Lock the criterion on development data. Report actual executed costs,
tested caps and any failure to reach criterion. Do not interpolate
across infeasible budgets. Compare matched-accuracy frontiers.

## 10. Shared behavioural measures and trial manifest

| Measure | Scoring rule |
|---|---|
| Adaptation latency | First appropriate correction minus first informative observation |
| Decision latency | Route commitment minus first informative observation |
| Exploration | Count heading reversals, scans, pauses and backtracking separately before commitment |
| Collision rate | Contact onsets per metre with raw counts and distance. For first-contact termination also report risk per valid start |
| Completion time | Active time from start to goal, recording censoring and pauses |
| Maze path efficiency | Shortest feasible distance divided by actual distance on successful maze trials |
| Immediate transfer | First exposure to a fresh variant before coaching |
| Recovery | Change over repeated trials with matched feedback and exposure |
| Retention | First assessment after the no-practice interval before relearning |

Lock movement thresholds, minimum durations, gate locations and contact
debouncing in SI units. Count sustained contact once. Flag zero-distance
trials separately. For a dynamic layout, score the remaining path from
the change pose using the updated geometry or a time-aware reference.
Do not substitute straight-line distance or the pilot centreline ratio.
Report success alongside conditional efficiency. Flag impossible ratios.

Use trial-relative seconds in the comparison export. Preserve native
sample and simulation clocks. Record layout_change, probe_anchor,
first_informative_observation, first_exploration, first_correction,
route_commitment, contact_start, contact_end and termination reason.
For audio, map first_informative_audio to first_informative_observation.
For abstract input, compare observations at identical poses and noise
with and without the change using a locked observation criterion.
For the matched event window, anchor both variants to the same approach
landmark. Define first exploration by locked scan or reversal criteria,
correction by sustained valid movement and commitment by the first
directional branch-gate crossing. Do not score any route switch as a
correct response merely because the participant or model changed course.
Mark modality and avoid direct latency comparisons across unlike clocks
or cue definitions. Never use layout activation as sensory exposure.

FLEX0 uses the matched anchor for event windows and has no change
latency. Flag absent evidence, anticipation, contact-first responses
and non-required corrections separately. Right-censor absent required
responses at the last observed time. Report zero-distance collision
rates as undefined. Define switching as a departure from the practised
branch at a matched choice point with at least two feasible alternatives.
Score false shortcut rejection among committed FLEX8 choices only.

### Shared trial manifest

Exchange files through a documented schema. Include a small synthetic
fixture for every probe and a reference scorer. Neither repository
should require the other at runtime.

- Identity: schema version, study hash, seed, episode ID, parent ID,
  variant ID, family, split, pair ID, probe ID, subtype and exposure index.
- Geometry: units, axes, origin, heading sign, polygons before and after,
  body radius, start pose, goal, tolerance, trigger and choice gates.
- Dynamics: movement mode, velocities or step sizes, collision rules,
  timeout, event schedule and simulation clock.
- Sensory conditions: renderer version, protocol, spatialisation, range,
  scan timing, gain, contact feedback, guidance and goal-cue settings.
- Assessment: visit, training dose, task, load, response window and
  first exposure. Keep model budgets and human loads in separate fields.
- Scoring only: valid actions, branch utility, optimal path lengths,
  expected event location and scoring tolerances. Isolate these fields
  from agent observations and the participant-facing runtime.

Preserve AudioMaze's documented positive-left azimuth. Test sign and
unit conversions with asymmetric fixtures. Keep smooth and discrete
maze movement available alongside the new steering mode. Match dynamics for direct comparisons. Label grid
approximations or mismatched input features explicitly.

Use the same machine-readable keys in both exports. At minimum include
schema_version, study_hash, episode_id, attempt_id, parent_id, variant_id,
pair_id, probe_id, subtype, exposure_index, phase, stage, resource_role,
human_load, model_budget, task, duration_s, outcome and timing_quality.
Code stage as early or late and resource_role as R or H for the
primary comparison. Keep additional stages and budgets explicitly
labelled. Use null for inapplicable fields. Use phase to distinguish first exposure,
relearning, retention and transfer. Hash the manifest and scoring version.

## 11. Investigate the emergence of spatial representations

At each checkpoint, assess the following properties.

- Boundary distance.
- Corridor width.
- Egocentric lateral position.
- Heading.
- Spatial memory.
- Position decoding.
- Environmental geometry.
- Representation stability across modified environments.

Use frozen representations and independently validated decoders.

Include identical-observation probes in which different navigation histories require different actions.

Evaluate transfer to untrained spatial judgements and changed action mappings.

Conduct targeted interventions to establish whether spatial representations contribute causally to performance.

Assess whether improved behaviour can be explained by changes in decision processing alone using appropriate frozen-component controls.

Reserve grid-like representation analysis for the subsequent open-space investigation.

## 12. Hypothesis discrimination

| Hypothesis | Supporting evidence | Evidence against |
|---|---|---|
| Direct learning | Direct models reproduce learning, efficiency and flexibility | Persistent failures on held-out predictions explained by alternative models |
| Efficient inference | Dependence on refinement decreases with training and returns selectively during unexpected events | Refinement provides no selective advantage or dependency remains unchanged |
| Functional recruitment | Relevant pretrained modules improve efficiency and flexible transfer, with selective impairment following ablation | Equivalent performance from matched generalist or random controls |
| Rigid automaticity | Resource dependence decreases while flexibility deteriorates | Efficient performance generalises across unexpected modifications |
| Flexible automaticity | Resource dependence decreases while flexibility is preserved or improves | Familiar performance improves while adaptation remains impaired |

Do not assume the mechanisms are mutually exclusive.

## 13. Statistical analysis

Apply section 8 for the prespecified A and F contrasts at each locked
comparison. Use the wider factorial analysis below to investigate
mechanism differences. Keep altered architectures in separate strata.

The wider factorial investigation is

$$
\text{Model}
\times \text{Training exposure}
\times \text{Resource availability}
\times \text{Environmental condition}
$$

Include training resource penalty as an additional experimental factor.
Stratify by input mode, adapter type, controller, speed and transfer family.
Test the effect of assigned training arm separately. Use prospective
simulations and model recovery to check whether the predicted contrasts
can actually distinguish mechanisms before scaling.

Prioritise the following interactions.

- Training exposure × resource availability.
- Training exposure × environmental modification.
- Resource availability × environmental modification.
- Training exposure × resource availability × environmental modification.
- Differences in these interactions across model families.

Use independent training seeds as experimental replicates, with environments and trials treated as repeated or nested observations.

Report uncertainty, effect sizes, individual trajectories, accuracy–cost Pareto frontiers and sensitivity analyses.

Avoid pseudoreplication from treating individual simulated trials as independently trained agents.

## 14. Human behavioural predictions

Freeze prospective AudioMaze predictions before examining confirmatory human results.

| Computational intervention | Human experimental analogue |
|---|---|
| Continuous yaw under a motion deadline | Steering on matched turns at the same forward speed |
| Controller change with frozen weights | Original self-paced mazes after steering practice |
| Restricted deliberation | Separate stationary decision-time test |
| Restricted processing availability | Concurrent cognitive task |
| Unexpected environmental change | Modified familiar maze |
| Computational re-engagement | Increased behavioural interference and event-related neural responses |
| Representation transfer | Untrained spatial judgements |
| Spatial memory dependence | Identical-sound spatial probes |

Do not assume a direct numerical equivalence between computational operations and human cognitive resources.

Identify which behavioural patterns distinguish competing mechanisms through model recovery and prospective prediction.

Export matched predictions for straight catches, mirrored 45° and 90°
turns, a held-out 60° turn, a fresh original-controller maze and a
stationary judgement. Include success, latency, heading error and
clearance with denominators. Also cover familiar-parent FLEX0,
FLEX2, FLEX7 and FLEX8 at early and late stages under R and H.
For held-out human tests, freeze predictions, candidate comparisons and
scoring code before viewing confirmation data. Separate stationary
timing predictions from navigation predictions. Report missing model
counterparts explicitly.

## 15. Implementation and execution

Preserve repository conventions, root-level execution scripts, modularity, readability and AGENTS.md requirements.

Maintain independently executable Experiment 1 and Experiment 2 pipelines.

Before full execution, complete the following steps.

1. Inspect the existing implementation.
2. Document required changes and architectural limitations.
3. Preserve Experiment 1 regression tests.
4. Build the section 8 replay fixtures first. Then implement a complete steering, frozen transfer and resource-restriction pilot. Cover every model family or document unmet prerequisites.
5. Validate environmental modifications and reward functions.
6. Run a small end-to-end experiment.
7. Verify actual computational restrictions and expenditure.
8. Confirm that primary measurements behave correctly under known synthetic conditions.
9. Identify uninformative or infeasible comparisons.
10. Prepare unattended CETUS UTS execution, checkpointing, monitoring and automated analysis.

Do not launch the full campaign until the pilot establishes scientific and technical validity.

Provide measured runtime estimates, launch commands, expected outputs, configuration manifests and a documented interpretation of each outcome.

## Required figures for Experiment 2

| Figure | Scientific question |
|---|---|
| **Figure 1. Learning trajectories** | How does navigation performance improve with experience? |
| **Figure 2. Resource dependence** | Does equivalent performance become achievable with progressively less processing? |
| **Figure 3. Environmental flexibility** | Does reduced processing dependence preserve adaptation to unexpected changes? |
| **Figure 4. Computational re-engagement** | Does additional processing selectively return when environmental expectations are violated? |
| **Figure 5. Steering** | How do turn timing, exit success and clearance vary with speed and angle? |
| **Figure 6. Transfer** | Which gains survive a controller change or an independent judgement? |

Figures 2 and 3 together form the central investigation.

**Does learning allow a system to reduce computationally demanding processing during familiar behaviour while retaining the capacity to respond intelligently when the world changes?**

Investigate the corresponding human phenomenon through automaticity, environmental flexibility, perceptual integration and neural measurements.
