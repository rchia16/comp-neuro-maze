# Experiment 2 development protocol 2.0

The [brief](CompNeuro_Experiment_Instructions.md) adds timed steering,
independent transfer heads and fixed resource tests. Keep the supervised
experiment and legacy navigation results separate. The [previous recovery
audit](recovery.md) found weak discrimination. A successful software check
does not unlock confirmation.

## Constraints before implementation

The existing six-input policies have a five-logit grid head. Use a common
abstract front and pooled oblique/lateral preview, previous movement and
contact. Restrict the output vocabulary during steering. Fit separate
response heads on disjoint practice with frozen backbones. The grid pilot
has synthetic local FLEX segments and no verified long-term route memory.
Keep these diagnostics outside familiar-parent estimates until verified.
Paired AudioMaze v2 clips, device timing and human plans are pending.
The resource unit is executed dense MACs. Scalar work and simulation time
require separate accounting. No metabolic or perceptual claim follows.

## Reproduce the development check

Use the root README setup and Python 3.12 with config/tested-cpu.txt.
Run from the checkout root with one OpenMP and MKL thread. Each invocation
uses a fresh output directory. Use the same command with --resume after
interruption. The runner checks code and settings, loads completed model
and Adam states and archives an unfinished checkpoint before replaying it.

```bash
conda activate comp-neuro
python run_steering.py --smoke --model B --out results/steering_b
python run_steering.py --smoke --model B --arm self_paced \
    --out results/steering_b_paced
```

The smoke panel uses seed 11, penalty 0.01, 12 segments, stages 0/67/100
(0/8/12 segments), R/H, six steering tests and an M full route. Use
--seed, --model and --penalty for independent jobs. Omitting --smoke
selects the larger development panel in config/steering.json with 40
segments, eight checkpoints and all restrictions for one job. The lists
of models, seeds and penalties describe the intended grid. They do not
automatically start a campaign. Additional model names and reference
values come from config/campaign.json. The old split is never selected.

For a six-worker **smoke** array on CETUS with Conda on PATH, the
following commands submit and monitor the development check. The batch
script is untested on the cluster. Resubmitting to the same destination
resumes unfinished jobs. Check for one summary per worker.

```bash
qsub -J 0-5 -v DEST=results/steering_cluster steering.pbs
qstat -u "$USER"
find results/steering_cluster -name complete.json
find results/steering_cluster -name summary.json
```

## What is measured

* The controller receives left, forward and right features plus previous
  translation, turn and contact. Seven synchronous positive-left rays at
  30 degree intervals span +90 to -90 degrees and stop at 4 m. Normalize
  by 4 m and average the three rays on each side. No noise, delay, sound,
  reward history, ground truth or trainable sensory normalisation enters
  this abstract condition. The original mixed-feature baseline remains
  separate. Grid decoder diagnostics use the older three-ray proxy.
* Steering uses 50 Hz key decisions, two 10 ms exact arc integrations,
  a 0.15 m disc, 1 m/s and pi/2 rad/s maximum yaw. Each chord is inflated
  by a sagitta bound. Contact wins ties within the physics step. The
  scored gate is perpendicular to the final tangent. No pose changes
  while stopped. Steering and forward-enable use separate categorical
  draws. Both arms use automatic forward motion during assessment.
* The six-level schedule starts with eight fixed elements. Turns of 30,
  60 and 120 degrees are reserved. Key pulses approximate the reference
  arcs by rounding cumulative turn commands. The preflight rejects
  impossible crossings or required turns passed by going straight.
  Steering onset requires three ticks above 0.2 rad/s and dates from
  the first tick. Evidence dates from the third consecutive difference
  above 0.01 against a straight continuation. Directional asymmetry is
  a separate check. Negative latency flags anticipation.
* Each segment minimises five times failure plus lambda times normalised
  MACs clipped at four. Charge unused failure ticks at 1345 MACs. Log
  actual and imputed work separately. Time, smoothness, extra hit cost
  and adaptation weights are zero. REINFORCE uses a moving cost baseline
  and one clipped Adam update per segment. Parameter updates are counted,
  without an estimate of backward MACs.
* The pilot adds seven weighted preview terms to the legacy dense ledger.
  The development reference is 1345 and H is 336 MACs per decision.
  Within-model references are provisional. Some legacy reference peaks
  can be exceeded. Infeasible conditions retain a null outcome. Native
  fixed-cost networks with unused H headroom have no primary comparison.
  K0 for A is a prior. Other K limits, memory removal, specialist limits,
  ablations, smaller networks and optional deliberation remain separate.
* The original uniform library is regenerated with seed 20261215.
  Full-route trials start and end 0.35 m inside the route. The discrete
  adapter takes 0.25 m steps or turns 30 degrees every 0.5 s, rejects
  swept contacts and allows 180 s. Smooth mode approximates motion with
  a 0.3 m swept step. Only the discrete mode has branch validation.
  L/S local segments test both signs of a boundary shift against their
  own FLEX0. U-derived copies cover the other changes. Each has a 12 s
  deadline. FLEX7 and FLEX8 retain the same approach. The branch gate
  is x=1.4 m with a central band of +/-0.2 m.
* Each checkpoint fits independent ridge heads (0.01 regularisation,
  logit gain eight) from 40 synthetic range/action examples and 16
  views per binary judgement. The backbone stays frozen. The initial
  checkpoint is the untrained control. A steering head alone cannot
  supply an equivalent maze or judgement action. Zero-shot responses
  are unavailable. The heads use the model width, so small capacity
  controls change head size too. Stationary judgements are single views.
* One unchanged parent exposure supplies the hidden state for separate
  recall, control and changed attempts. Successful exposure and recall
  with a history-capable model are necessary for a familiar comparison.
  Passing a straight recall trial alone cannot establish memory use.
  Interpret these contrasts as diagnostics. All stages reset histories.

## Files and interpretation

manifest.json contains protocol, study and source hashes, arguments,
settings and environment. plan.json contains training and assessment
geometry. validation.json records executable key sequences and branch
route lengths. fixtures.json contains synthetic grid examples only.
config/replay_v2.json supplies the shared numerical acceptance cases.

Each cpNNN has state.pt, practice.pt, contexts.pt, grid_decoders.json,
history.json, trials.json, training.jsonl.gz, traces.jsonl.gz and a
completion marker. Evaluation trace lines pair an episode ID with the
ordered decision records. Times are trial-relative seconds. World poses
use metres, +x forward, +y left and positive-left radians. Scoring fields
in trials.json are evaluator-only. Null outcomes denote infeasible caps.
Null timing without a response is distinct from observed zero latency.

analysis/summary.json contains stratified predictions, counts, exploratory
choice bounds, minimum tested caps reaching 70% success and separate
contrasts. Run python analyse_steering.py on an unanalysed run directory
to rebuild the report. The six PNGs show success over exposure, success
versus work, matched shifts, post-anchor MAC differences, steering
clearance and transfer. Raw timing and heading data accompany the plots.
Positive A and F are only interpretable with maintained performance and
preserved changed-route success respectively. J is a behavioural
interaction. A change in executed work is a separate measurement.

## Local smoke audit

The six simultaneous or sequential CPU jobs under results/steering_checked
used the smoke settings above in comp-neuro (Python 3.12, Torch 2.6 CPU).
Times are cumulative through the last checkpoint, excluding interpreter
startup and plotting. Competition between local jobs affects elapsed time.
Each row is one training seed. Peak MACs refer to final steering only.

| Model | Seconds | Successful R exits / 6 | Peak R | Peak H |
| --- | ---: | ---: | ---: | ---: |
| Direct reactive | 15.93 | 1 | 139 | 139 |
| Direct feedforward | 17.16 | 0 | 211 | 211 |
| Direct recurrent | 17.06 | 1 | 283 | 283 |
| A | 67.32 | 1 | 1345 | 265 |
| B | 22.31 | 1 | 829 | 313 |
| C | 23.57 | 1 | 886 | 295 |

All five final unrestricted required turns failed in every job. Only the
straight catch produced successes. Neither sign of the final FLEX2 shift
succeeded. The shared cap restricted A/B/C but left all three direct
architectures unchanged. Checking 70,069 evaluation decisions against
component sums and caps found no mismatch. The 60 uniform polygons agreed
numerically with the adjacent AudioMaze maps/mazes.json using the original
seed. This checks geometry only. A separate self-paced reactive software
check preceded the expanded polygon battery.

These results reveal a floor. The brief allows shorter or simpler initial
segments for sparse-reward acquisition. Validate any revised curriculum
on fresh development runs before selecting an early stage or scaling up.

## Confirmation remains closed

No cross-project v2 plan or acoustic equivalence has been established.
The synthetic branch scripts verify feasibility of specified routes,
not global optimality or perceptual accessibility. Treat branch choices
as exploration. Native shortest-path efficiency, complete sensory and
remapping manipulations, delayed retention, adaptive recovery, prospective
model recovery, causal representation interventions and population-level
statistics remain open. The single-seed pilot gives descriptive cells
only. It cannot support confidence intervals, multiplicity-adjusted
improvement claims or human predictions. Replicated independent runs,
counterbalanced lists, locked performance margins and calibration of caps
and timing are prerequisites for interpretation.

## Archived turn audit

**RS entry, 25 December 2026 | VALIDATED local record counts only.**
The six `results/steering_checked/<model>/manifest.json` files identify
commit `451b1bd141969085d8074e24b75f6fff79458d39`, abstract seed 11.
All recorded source digests match the corresponding files at 77972e8
using the runner's JSON text hashing. No new training or transfer run.

Pair `plan.json` training episodes by index with `cp100/history.json`.
The six policies exited 14/72 episodes. Only 2/54 nonzero-angle attempts
succeeded, one each for feedforward and recurrent. The five-point failure
term thus changed little across turns. Training disables evidence timing,
so missing training timestamps cannot diagnose cue availability.
In `cp100/trials.json`, continuous R trials with nonzero angle yielded
0/30 exits. All 30 fingerprints have bounded key sequences in
`validation.json` from [course validation](../steering_checks.py).
This separates scripted feasibility from acquisition. The short schedule
does not isolate why the policies failed. Revise before interpreting
transfer.

SP revision 1.1, protocol v2.0, SHA-256
`02f3006edbb182f7b23153a8a02a56ab3b9c8809fa4eba5cf9cab7078cc2ea99`
supersedes the authority claim in the older brief §8. Local fixtures
include [replay cases](../config/replay_v2.json) and
[FLEX0–FLEX8](../flex_world.py). See the [manifest writer](../run_steering.py),
[scorer](../analyse_steering.py) and [tests](../tests/test_steering.py).
The abstract input, development scorer, synthetic segments and missing
audio and independent scoring checks leave SP-01–08 and SP-13–16 parity
unverified. No auditory comparison or change to shared identifiers.
