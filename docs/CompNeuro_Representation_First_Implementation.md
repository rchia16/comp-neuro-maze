# CompNeuro — Representation-first implementation specification

**Status:** Proposed development protocol; not a validated experiment.
**Baseline:** CompNeuro v0.4.1, subject to repository inspection.
**Scope:** Preserve Experiment 1; suspend the existing autonomous Experiment 2
campaign; implement a separately executable representation-first investigation.

## 1. Scientific rationale

The reported v0.4.1 pilot improved familiar navigation from 48.0% to 71.1%,
while modified-environment success improved from 16.9% to 24.4%. Independent
six-family model recovery was 9/48 (chance expectation 8/48); B versus C was
8/16. Specialist removal changed 0.68% of primary trial outcomes despite
frequent routing to the specialist. These are reported prior results, not
freshly reproduced here. They do not establish equivalence or prove that
recruitment is unnecessary. They show that the present task and measurements
have not demonstrated mechanistic discrimination or specialist utility.

Do not respond by increasing seeds, training duration or maze complexity alone.
First establish that the task requires information beyond the current sensory
observation and that candidate computations can improve its use.

### Aim

Determine when previously acquired spatial computations enable more accurate,
resource-efficient and flexible learning of a novel sensory encoding than
learning from scratch or generic transfer learning.

### Competing hypotheses

- H1 — Direct learning: feedforward or recurrent learning is sufficient at
  matched information, exposure and resource budgets.
- H2 — Efficient inference: amortised initialisation reduces refinement demand
  at matched accuracy; refinement becomes useful under uncertainty or change.
- H3 — Functional recruitment: access to relevant prior spatial computations
  improves learning, transfer or accuracy–cost trade-offs beyond matched
  generalist transfer; selective intervention demonstrates functional use.
- H4 — Rigid learning: familiar performance improves without preserved
  transfer or flexible correction.

These mechanisms can coexist. Do not require H3 to win. Computational automaticity
means reduced dependence on additional computation at maintained performance;
it is not consciousness, perceptual integration or metabolic efficiency.

## 2. Literature anchors and boundaries

- Tschantz et al. (2023), Hybrid predictive coding: Inferring, fast and slow.
  https://doi.org/10.1371/journal.pcbi.1011280 — amortised and iterative inference.
- Zhang et al. (2024), Inductive biases of neural network modularity in spatial
  navigation. https://doi.org/10.1126/sciadv.adk1256 — modular spatial computation.
- Banino et al. (2018), Vector-based navigation using grid-like representations
  in artificial agents. https://doi.org/10.1038/s41586-018-0102-6 — supervised
  path-integration pretraining followed by navigation; not evidence that
  reward-only navigation reliably generates grids.
- Schaeffer, Khona and Fiete (2022), No Free Lunch from Deep Learning in
  Neuroscience — grid emergence depends on training targets and inductive biases.
- Derdikman et al. (2009), Fragmentation of grid cell maps in a multicompartment
  environment. https://doi.org/10.1038/nn.2396 — geometry-dependent grid structure.
- Amedi et al. (2007), https://doi.org/10.1038/nn1912 — sensory substitution and
  task-selective occipital recruitment; not proof of computational savings.

These references motivate the design; they do not validate the proposed combined
mechanism. Before implementation claims, verify primary papers, pin upstream
commits and reproduce selected reference results or explicitly report failures.
No new literature verification was performed in preparing this specification.

## 3. Repository requirements

Inspect the actual checkout, AGENTS.md, configuration and prior evidence first.
Preserve Experiment 1, v0.4.1 pilot records, FLEX0–FLEX8 identifiers and tests.
Keep root-level entry points, modular readable Python and existing conventions.
Do not overwrite historical results. Record commit, config hash, data hashes,
seeds, environment, dependencies and hardware. Keep generated data/checkpoints
outside Git. Proposed new entry points (adapt names to existing conventions):

- `representation_data.py`: environments, trajectories and paired observations.
- `pretrain_spatial.py`: prior spatial learning and matched controls.
- `train_representation.py`: novel encoding acquisition.
- `evaluate_representation.py`: frozen probes, interventions and costs.
- `analyze_representation.py`: statistics, recovery and figures.
- `run_representation.py`: manifest-driven, resumable stage orchestration.

Maintain independent Experiment 1 execution. Reuse existing A/B/C components
where scientifically valid; document any changes to architecture or objectives.

## 4. Shared generative task

Use continuous 2D square arenas initially, then rectangles, obstacles and held-out
geometry families. Preserve letter mazes for downstream validation. Define true
state s=(x,y,heading,map), noisy body-relative motion u, and local observations
 o = h_m(ray_distances, visibility) + noise, where m identifies encoding.
The simulator alone knows ground truth. The agent receives observation history,
noisy motion, previous actions and a permitted goal cue only when relevant.
No absolute pose, map, optimal action, future event or scoring metadata in inputs.

Use two independently parameterised encodings of the same underlying rays:
A familiar mapping and B novel mapping. Begin with abstract features, not audio.
Use invertible transformations over the supported range, with matched channel
count and calibrated discriminability; test nonlinear remapping and noise later.
Log censoring and visibility. Include an unchanged encoding and superficial
feature-change control. Do not call abstract remapping biological cross-modal
transfer. Actual AudioMaze audio is a subsequent external validation adapter.

Generate common trajectories with broad position and heading coverage, revisits,
loops and varied speeds. Use fixed replay for the primary inference comparison.
Partition by parent geometry and trajectory before training; keep related variants
and paired encodings together. Hold out encoding parameters and geometry families.
Use independent development and final-test seeds. Never tune on final test.

## 5. Stage 0 — Establish task identifiability

Construct balanced pairs with identical current observations, but distinct
informative histories and different target locations or remembered goal bearings.
Match current heading, local rays, noise and goal cue. Randomise order, starting
pose and trajectory length so sequence shortcuts cannot solve the task.

Verify with synthetic fixtures that a current-observation-only classifier cannot
exceed the balanced ambiguity baseline on the paired target, while a history-aware
Bayesian reference with the same information can solve it above chance. Include
truly unidentifiable histories and score uncertainty rather than demand impossible
accuracy. Test observation equality numerically and ensure no metadata leakage.

Gate: stop if the information-matched reference cannot solve the intended task,
if the current-only model exploits leakage, or if the task has no usable range
between chance and ceiling. Repair fixtures on development data only.

## 6. Stage 1 — Acquire prior spatial computations

Train spatial modules using familiar encoding A and self-motion. Start with two
functions: path integration (relative pose and heading) and boundary-based belief
correction (update pose/boundary estimates when informative cues return). Add
coordinate transformations only after these pass. Use supervised spatial targets
in this explicitly labelled pretraining stage. Ground truth is a target, not input.
Use independent environments and trajectories from target training.

Pretrain a matched generalist network on the same spatial examples and targets,
with the same total parameter and update budgets; compare modular and monolithic
organisation. Include random-initialised and unrelated-task modules, fixed routing,
and always-on pretrained transfer. Match unrelated-task exposure and compute as
closely as feasible and disclose residual mismatches. Give direct and hybrid
models access to generic pretraining controls so C is not the only model with
prior information. Report both frozen and, later, matched fine-tuning variants.

Test each module on held-out tasks before integration: pose drift over motion-only
intervals, correction after cue restoration, heading error, uncertainty calibration,
and novel trajectories. Compare against analytic/Bayesian references and untrained
controls. Save weights, competence metrics and actual pretraining expenditure.

Gate: relevant modules must demonstrate their intended function on held-out
examples; otherwise a downstream null ablation is uninterpretable. Establish
numerical competence margins using development data before confirmation.

## 7. Stage 2 — Learn novel sensory encoding

Train all families on identical encoding-B replay windows, supervision, noise and
exposure. Use common output targets: local boundary distances, relative pose,
heading, remembered landmark bearing and withheld boundary predictions. Mask
unobservable targets or use calibrated probabilistic predictions. Use a common
spatial loss with normalised distance error, circular heading loss and proper
uncertainty scoring. Document architecture-specific training objectives.

### Model requirements

| Family | Required mechanism |
|---|---|
| Direct feedforward | Current observation to spatial estimates |
| Direct recurrent | Same history and motion as A/B/C, learned generic state |
| A | Explicit iterative inference over a temporal spatial belief |
| B | Learned initial belief plus adaptive iterative refinement |
| C | B plus learned optional routing to competent pretrained spatial modules |

A/B/C must share a compatible generative observation/transition model where
possible. A possible inference objective is observation prediction error plus
motion-prior error, each weighted by calibrated uncertainty. A iteratively updates
latent state; B predicts an initial state and learns whether to refine; C can
combine relevant module outputs, refine or bypass. Do not hard-code correct
routing, a declining iteration schedule or mandatory specialist use.

Use task loss + lambda * normalised inference cost. Initial development sweep:
lambda = 0, 0.01, 0.1, 1.0; calibrate the cost scale on development runs. Track
actual executed operations independently of differentiable training proxies.
Report cumulative pretraining, target learning, adaptation and inference costs;
report both full lifetime and sunk-prior comparisons. Do not label MACs as energy.

Save frozen checkpoints at 0, 5, 10, 20, 40, 60, 80 and 100% of exposure. Compare
learning curves, error at matched cost, cost at matched accuracy, calibration,
minimum feasible compute and break-even exposure. Fixed-cost models are evaluated
at native cost; infeasible caps are unavailable, not failures.

## 8. Stage 3 — Mechanism-specific probes

Cross familiar/novel geometry with familiar/novel encoding independently. Use
frozen weights for immediate transfer, separate copies for adaptation. Manipulate
motion noise, sensory noise, missing cues, ambiguous observations and unexpected
boundary displacement. Include unchanged paired controls.

| Probe | Primary outcome | Mechanistic test |
|---|---|---|
| Identical observation, different history | Pose/bearing error | History dependence |
| Motion-only interval | Drift per metre/time | Path integration |
| Cue restoration | Correction error and recovery | Belief updating |
| Novel encoding | Exposure to accuracy criterion | Prior reuse |
| Unexpected boundary shift | Error and executed refinement | Adaptive inference |
| Novel geometry | Held-out prediction error | Spatial generalisation |
| Changed action mapping (later) | Transfer without relearning representation | Representation versus policy |

For A/B/C evaluate feasible refinement caps K=0,1,2,4,8,16. Label A at zero as
uncorrected prior where applicable. For C compare intact, bypass, relevant removal,
unrelated removal, matched output perturbation and fixed routing. Separate acute
ablation from retrained removal; measure possible compensation. Compare frozen
component swaps with matched interfaces. Log actual routes, uncertainty, residuals,
module outputs, iterations and costs. Routing frequency alone is not evidence.

H2 requires reduced refinement dependence at maintained accuracy and a selective
benefit of refinement under uncertainty. H3 requires relevant prior advantage over
matched generalist transfer plus selective functional impairment on appropriate
probes. If neither occurs after validated competence and task sensitivity, report
negative evidence within the tested conditions; do not tune until C wins.

## 9. Stage 4 — Representational analysis

Export all eligible hidden units and latent states on fixed independent replay
trajectories at predefined checkpoints. Train decoders on separate data; evaluate
position, heading, boundaries, landmark bearing and withheld geometry on held-out
trajectories and encodings. Include untrained networks, input-only decoders and
history-matched controls. Use cross-encoding decoding and RDMs, controlling for
sensory similarity, heading, movement and temporal proximity. Decodability alone
is not causal evidence; relate it to the interventions in Stage 3.

Grid-like structure is exploratory, not a release gate. Use open arenas with
adequate occupancy and directional coverage. Compute occupancy-normalised spatial
maps, autocorrelation, sixfold versus fourfold periodicity, spacing and stability.
Use trajectory-preserving time shifts and appropriate nulls, all eligible units,
multiple-comparison control, synthetic grid and non-grid fixtures, and independent
validation trajectories. Report dependence on architecture, target coding and
hyperparameters. Do not select visually attractive units or force hexagonal targets.

## 10. Stage 5 — Downstream navigation (conditional)

Only proceed after representation and intervention gates pass. Use a common
controller for representation-based models, matched reward and environment
interaction budgets for learned policies, reactive/recurrent baselines and an
information-matched Bayesian reference. Keep oracle performance separate.

Test remembered silent landmarks, ambiguous junctions, novel goals and detours,
then FLEX0–FLEX8 with the existing shared protocol. Preserve exact probe IDs,
matched controls, frozen evaluation copies and first-encounter scoring. Retain
A/F primary behavioural contrasts and J/shortcut secondary analyses from the
existing protocol. Do not pool human and simulation data or convert dual-task
load numerically into MACs. Reward-only emergence is a separate exploratory
condition; supervised pretraining and auxiliary targets must be disclosed.

## 11. Statistical design and recovery

Use paired seeds and environments, independent training runs as replication
units, and clustered uncertainty across runs and parent layouts. Frames are not
independent replicates. Lock primary outcomes and meaningful accuracy/cost margins
on development data. Primary contrasts: A vs B refinement benefit; C vs matched
pretrained generalist transfer; relevant vs unrelated module removal. Correct
multiple confirmatory contrasts; report effect sizes and 95% intervals.

Generate synthetic known-mechanism positive controls and negative controls.
Evaluate recovery using held-out training seeds and held-out geometry families;
fit preprocessing and classifiers inside training folds. Compare shuffled labels,
chance, confusion matrices and uncertainty. Separate recovery using behavioural
observables from recovery using internal computational variables. Internal routing
labels cannot establish human identifiability. Evaluate B vs C separately. If
behavioural recovery remains near chance, do not claim behavioural identification;
report which targeted interventions or neural predictions might add information.

## 12. Pilot and release gates

Run sequentially, not as an indiscriminate factorial campaign.

1. Regression: all existing Experiment 1 tests and original pilot scorer pass.
2. Fixtures: ambiguity, leakage, motion/heading signs, geometry, cost accounting,
   uncertainty, grid positive/negative controls and checkpoint replay pass.
3. Competence: information-matched reference and pretrained specialists pass
   predefined development criteria on independent trajectories.
4. Small pilot: two seeds, one arena family, two encodings, direct recurrent/A/B/C
   and generalist control, zero and one nonzero penalty, frozen probes and ablations.
5. Development replication: initially five seeds; calibrate exposure, difficulty,
   resource caps and margins without final-test access. Check learning convergence
   and floor/ceiling using absolute errors and success where applicable.
6. Independent validation: repeat locked development configuration with fresh
   seeds and layouts. Verify that positive controls are detectable, negative
   controls are not spuriously distinguished, and outputs are reproducible.
7. Scientific review: distinguish engineering validity, mechanism sensitivity
   and empirical support. Negative findings are acceptable. Lock confirmation
   until review; do not automatically expand after a failed gate.

Seed counts and penalty values are provisional engineering defaults, not power
justifications. Determine confirmatory replication from development variance and
meaningful effect sizes. A failed specialist competence gate blocks interpretation;
a competent specialist with no advantage is a reportable negative result.

## 13. Required outputs and unattended execution

Each run must save configuration, data/split hashes, checkpoints, per-window
predictions, errors, uncertainty, execution counts, training exposure, routing,
intervention results, timing and failure status. Produce machine-readable tables
and figures for learning curves, accuracy–cost Pareto fronts, drift/correction,
transfer, ablations, recovery confusion matrices and representational diagnostics.
Export prospective human predictions with alternatives and falsification criteria.

Provide a single local pilot command and a manifest-driven CETUS submission
command only after implementing and testing them. Reuse existing PBS scripts
where compatible; verify scheduler requirements on CETUS. Measure runtime and
memory locally, benchmark a server job, then estimate total CPU/GPU hours and
storage. Support atomic checkpoints, resume, unique run IDs, failure logs and
aggregation without duplicate results. No unattended confirmation before review.

## 14. Human research bridge

Prioritise identical-sound spatial history probes, remembered landmark pointing,
novel geometry versus encoding changes, and unexpected boundary corrections.
Preserve AudioMaze FLEX tests and dual-task controls. Predict faster accurate
judgements, transfer and reduced interference only if the computational evidence
supports them. Candidate EEG measures include earlier spatial decoding and
cross-encoding representational similarity; candidate fMRI measures include
correspondence with independently localised spatial populations. Neither EEG nor
BOLD uniquely identifies recruitment, refinement or metabolic efficiency.
Account for blindness onset, residual vision, hearing and prior experience.

## 15. Instruction to the implementation agent

Implement Stages 0–3 first, with minimal necessary changes. Preserve the existing
repository and document deviations. Ask the researcher before changing the central
hypotheses, information available to agents, supervision regime or primary outcomes.
Run the small pilot locally and report actual results, not anticipated outcomes.
Return a gate-by-gate audit, raw evidence, tests, reproducible commands, measured
runtime, unresolved blockers and a recommendation to proceed, revise or stop.
Do not push to GitHub or submit CETUS jobs without explicit instruction. Do not
implement the full navigation campaign or grid analysis merely to compensate for
failed mechanism sensitivity. Stage 4 follows validated representation learning;
Stage 5 follows scientific review. The goal is discrimination, not confirmation.
