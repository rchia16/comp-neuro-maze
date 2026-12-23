# CompNeuro — Updated computational investigation

## 1. Scientific objective

Retain Experiment 1 and develop Experiment 2 to investigate the computational mechanisms underlying the transition from effortful interpretation towards automatic, efficient and flexible spatial behaviour.

**Central research question**

How does learning reduce dependence on computational resources while preserving the ability to respond to unexpected environmental changes?

**Central hypothesis**

Repeated experience enables increasingly efficient spatial processing, reducing the need for additional computation during familiar tasks while preserving the capacity to selectively recruit additional processing when environmental uncertainty increases.

The competing hypothesis is that resource optimisation encourages rigid, inexpensive stimulus–response associations that compromise environmental flexibility.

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

## 4. Experiment 2 — Emergence of automatic and flexible navigation

### Aim

Determine whether efficient spatial representations and flexible navigation emerge through repeated goal-directed experience under computational constraints.

### Inputs

Agents receive the following information.

- AudioMaze-compatible sensory observations.
- Available self-motion information.
- Previous actions and permitted internal memory.
- Experimentally defined goal information.

Initially implement abstract sensory observations and a shared auditory feature-extraction interface compatible with AudioMaze.

Exclude privileged environmental geometry, absolute position, map information, optimal actions and upcoming modifications.

### Outputs

Agents select movement actions from a common action space compatible with the behavioural experiment.

Movement produces new sensory observations, creating a closed sensorimotor loop.

### Training objective

$$
J_2 =
\mathbb{E}\left[
L_{\mathrm{navigation}}
+\lambda C_{\mathrm{inference}}
+\gamma C_{\mathrm{adaptation}}
\right]
$$

Define the navigation loss as

$$
L_{\mathrm{navigation}} =
w_f F+w_d D+w_t T+w_c C
$$

- $F$ represents task failure.
- $D$ represents normalised distance travelled.
- $T$ represents normalised simulated completion time.
- $C$ represents normalised collision expenditure.

Prioritise successful completion and prevent exploitation through inactivity or premature termination.

Avoid redundant distance and time penalties where movement speed is fixed.

Use a consistent reinforcement-learning framework where feasible. Account for adaptation expenditure through validated budget or checkpoint selection procedures.

The primary autonomous condition must exclude explicit spatial supervision. Treat pretrained spatial knowledge as a separate experimental manipulation.

Do not directly reward spatial representations, automaticity, shortcut selection or performance on held-out flexibility probes.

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

### Shared comparison protocol v1.0

Use this specification for the navigation comparison in both projects.
Keep the full computational sweep, stationary tests, training losses and
human experience measures as distinct analyses.

#### Conditions and trial families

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

Train on stable L, M, W, S and U routes. Add branches where needed.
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

Use fixed-duration approach segments with a local goal beyond the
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

Use development runs to select and lock the early checkpoint and one
common absolute H budget before testing. Record the fraction, actual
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

Let P(t,c,b) be the probability of reaching the local goal within the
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

For the shared navigation question, preregister A and F as the primary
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

Use section 8 for shared success outcomes. Keep the training objective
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
| Collision rate | Independent contact onsets per metre travelled, with raw counts and distance |
| Completion time | Active time from start to goal, recording censoring and pauses |
| Path efficiency | Shortest feasible distance divided by actual distance on successful trials |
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
movement available. Match dynamics for direct comparisons. Label grid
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
| Restricted deliberation | Reduced decision time |
| Restricted processing availability | Concurrent cognitive task |
| Unexpected environmental change | Modified familiar maze |
| Computational re-engagement | Increased behavioural interference and event-related neural responses |
| Representation transfer | Untrained spatial judgements |
| Spatial memory dependence | Identical-sound spatial probes |

Do not assume a direct numerical equivalence between computational operations and human cognitive resources.

Identify which behavioural patterns distinguish competing mechanisms through model recovery and prospective prediction.

Export segment predictions for the common first release covering FLEX0,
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
4. Implement Experiment 2 and the resource intervention framework.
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

Figures 2 and 3 together form the central investigation.

**Does learning allow a system to reduce computationally demanding processing during familiar behaviour while retaining the capacity to respond intelligently when the world changes?**

Investigate the corresponding human phenomenon through automaticity, environmental flexibility, perceptual integration and neural measurements.
