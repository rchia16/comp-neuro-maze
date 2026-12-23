# Experiment 2 | Working implementation and assumptions

## Question

Does experience reduce dependence on optional processing on a familiar route
while preserving the ability to adjust when one boundary moves? Rigid learning
may improve the familiar route but increase the penalty for an unexpected
shift. Direct learning, amortisation and reuse may all contribute. The paired
outcomes are A and F. See [the full protocol](protocol_v1.md) for hypotheses,
endpoint formulas, synthetic fixtures and falsifiers.

## Method

1. Retain the original supervised task in compare_models.py. Its calibrated
   generator uses spatial labels. Carrying that fitted generator into the
   autonomous task would leak supervised knowledge. Experiment 2 therefore
   uses separate policy adaptations, sharing the original GenerativeModel
   and explicit prediction-error update. Experiment 1 files, tests and
   defaults remain independent. The old navigation.py is a separate sandbox.
2. Generate traversable 0.5 m squares, x forward, y left. The body radius is
   0.15 m. A cardinal move between adjacent centres is collision free.
   One step takes 0.5 s. The five actions are forward, left, right, backward
   and pause with a fixed facing direction. A blocked action stays in place.
   Smooth mode samples five points along each legal step. This is interpolated
   motion on a grid, not AudioMaze continuous turning. The turn probe is a
   staircase surrogate. Goals are hidden absorbing cells. No planner feature,
   future modification, route hint or reward enters the observation.
3. Use capped left, forward and right ranges divided by 4 m with Gaussian
   noise SD 0.005, previous executed movement in cells and a contact bit.
   flex_world.rays accepts AudioMaze RayTrace records at +90, 0 and −90
   degrees. Positive is left. This input represents features, not waveforms.
   The remap reverses and squares channels. The timbre control is a feature
   identity control. No acoustic timbre is synthesised.
4. Alternate stable full routes with unchanged local templates. L, S and U
   train, while M and W stay together for transfer. The local segments are
   shared synthetic approaches, not cutouts of the letter mazes. Parents
   can recur. Confirmation offsets the endpoint and gate variants from
   development, but does not establish independence of all local cues.
5. Train by episodic REINFORCE with a moving baseline, Adam, gradient clipping
   at 5 and a shared +1.3 initial forward logit bias to encourage exploration.
   Discrete action, route and stopping draws use separate fixed random slots.
   Minimise 5 times failure plus distance/12 m, elapsed ticks/24, independent
   contact onsets/24 and lambda times episode dense MACs/(24 × reference).
   Time includes pauses and collisions. No voluntary termination is possible.
   The first two segment moves are scripted, including during training.
   Adaptation is limited to a fixed number of updates on a separate copy.
   No spatial, shortcut or automaticity rewards are given. Training duration
   is exposure in episodes, not an equal count of successful movements.
6. The reactive policy uses a tanh hidden layer. Feedforward adds a
   three-dimensional unsupervised bottleneck. Recurrent adds a recurrent
   hidden update. A starts from the previous belief or 0.5 on reset. A
   corrects encoded evidence via up to 16 explicit updates. At K=0 only the
   prior reaches its readout. The first update changes the hidden prediction
   before it can affect the upper state. B learns initialisation and a stop
   policy. B and C retain a direct residual path, so bypassing refinement can
   be a rational solution. C samples none, one or both frozen affine modules.
   One was pretrained on synthetic span, depth and offset, the other on a
   complemented permutation. This negative control also contains sensory
   information. Test the generalist, random, unrelated and fixed controls
   before attributing a difference to spatial specialisation. No specialised
   brain region is implied.
7. The + variants add the same optional recurrent computation after native
   processing. An initial action is available without it. Width controls are
   independently trained. B_capacity and B_compute are candidate widths,
   requiring empirical matching before interpretation. Prior knowledge,
   trainable parameter count and actual execution differ across families.
8. For each checkpoint, copy the agent, freeze parameters, reset state per
   trial and permit state updates within the trial. Repeat paired layouts
   with the same noise and sampling schedules regardless of cap. Distinct
   actions lead to distinct observations. The 0% stage is acquisition.
   The pilot uses 0/40/100% of 40 episodes. The development and candidate
   plans use all eight specified checkpoints. No test gradient reaches the
   next training stage. Evaluate static probes first. A separate FLEX2
   dynamic check at 1 s verifies clearance at the common pose. Relearning,
   component swaps and transfer are separate records.
9. Charge dense multiply-accumulates (MACs) for actual branches, including
   encoding, recurrent and optional updates, latent error and transpose
   products, routing, selected modules and the action head. Reserve the
   readout cost before optional work. Fixed policies below minimum cost are
   infeasible. No partial layers are used. Simulator raycasting, scalar
   nonlinearities, additions, sampling, memory traffic and logging are
   outside the MAC unit. This is not an instruction count, time or energy.
   A hook-based test independently checks linear calls plus transpose work.
10. The fixed pilot reference is the largest native peak in the preliminary
    screen (1,338 MACs). H is floor(25%) = 334. Other common caps are 669
    and 1,003. Within-model denominators are fixed initial screen peaks or
    proposed path estimates for unpiloted controls. Recalibrate all of them
    on development before confirmation. A fixed policy below H has no
    challenged counterpart. Ignore nonbinding contrasts for mechanism claims.

## What each output means

Each static comparison includes a dedicated unchanged parent. Use template 2
for both primary outcomes. The scripted 1 m approach reaches the anchor at
1 s. The first informative observation requires a >0.01 absolute feature
difference from the unchanged world at the same pose and noise. Windows
are [0,1), [1,3), [3,6) seconds. A gate crossing commits a branch. Missing
choices stay missing and shortcut bounds assign them in opposite directions.
The planner verifies a minimum two-step advantage and rejects ties. The
forward ray can reveal the dead end. Salience equality in audio is untested.

A local correction requires one 0.5 s forward step off-centre near the
blocked centreline. This is a pilot proxy. A sustained collision counts once.
Lateral actions proxy scans. Unnecessary correction and absent evidence have
null latency. Failed starts remain failures and successful efficiency uses
the shortest valid cardinal path. Dynamic efficiency excludes the approach.

A positive A requires maintained absolute success. Positive F requires
maintained changed-route success. J measures a change in differential
resource sensitivity. RC uses post-anchor MACs and is separate from J.
B_star is the smallest tested feasible numerical cap reaching 70% success
within a budget type. Null means none met that criterion. The frontier
uses observed cost and success within each run and probe.

The report estimates the saturated binary cell probabilities by balanced
trial means. It resamples seeds and paired templates jointly across cells
and supplies exploratory bootstrap intervals and two-test Holm adjustments.
These estimates are unsuitable for confirmation with two seeds. The report
does not fit a hierarchical random-slope model, establish noninferiority,
or correct across candidate model families. Model recovery uses nearest
mean observable success vectors from other seeds, reporting ties. Parameter
recovery and individual human prediction remain outstanding.

The frozen ridge diagnostic fits on two variants and tests on two others.
Its targets include local rays, span, offset, movement direction, position
and change status. Absolute heading is constant here. Distinct cue histories
end in identical observations. The cue-response convention is a diagnostic,
not a trained task. The early-head and early-representation swaps measure
sensitivity to parameter replacement and can disrupt coadaptation. Neither
decodability nor a swap deficit alone establishes representational reuse.
Grid analyses are deferred. No psychological or biological inference follows
from the engineering pilot.
