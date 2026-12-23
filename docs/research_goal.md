# Research design | mechanisms of efficient spatial representation

## Objective

Explain when learning makes spatial inference more computationally efficient, and determine whether an existing repertoire of specialized spatial computations is useful when acquiring a new spatial task. The hypothesis is about the mechanism of representation, not an exact simulation of a human sensory augmentation device or a demonstration that a particular sound design is optimal. The later auditory experiment can test model-derived behavioral and neural predictions without requiring a one-to-one implementation or an identity between model units and cortical areas.

## Three model families

- **A: standard hierarchical predictive coding.** Iteratively minimize a prediction-error objective to infer latent states from sensory observations. Compare both prior initialization and a temporal warm-start control; never handicap A by artificially resetting beliefs in a sequential task.
- **B: hybrid predictive coding.** Same generative/refinement architecture, with an amortized recognition network learning to initialize latent beliefs rapidly and iterative correction when necessary. Match training information and generative model to A. Compare the full cost of the feedforward path plus actual refinement. Calibrate stopping and uncertainty independently of true test labels. Direct inference refers to the learned inference operation, not a prescribed acoustic-to-distance mapping.
- **C: modular hybrid predictive coding.** Same mechanism as B, with access to pretrained modules and learned adaptive routing. Pretrain on independent tasks requiring reusable computations (e.g., egocentric spatial relations, boundary integration, coordinate transforms or belief updating), not on the target held-out layouts. Compare a frozen-module first implementation, then controlled plasticity if justified. Count all executed expert and router operations. Controls: equally pretrained generalists and wrong-task modules, random modules, routing ablations, matched task supervision, capacity and cost budgets. The model must be free to bypass specialists; do not encode their superiority into the routing targets.

Tschantz et al. (2023) establish a hybrid-inference mechanism in digit perception. Zhang et al. (2024) establish a modular belief/value/action architecture for spatial RL. Reproduce them independently and use their demonstrated mechanisms to motivate extensions; Zhang's published agent is not identical to Model C and neither paper requires auditory inputs. Exact upstream commits and run instructions are in `reproduction/`.

## Research sequence and experimental goals

| Stage | Task | Scientific purpose |
|---|---|---|
| 0: published models | Original Pybrid MNIST examples and paper-matched comparisons; original Zhang analysis with trained agents | Verify mechanisms and reproducibility before combining models. |
| 1: local spatial inference | Infer egocentric left/front/right capped range from abstract sensory features, using shared generative model and training information | Isolate iterative vs amortized inference, separate estimation accuracy from model fit and compare actual cost. |
| 2: spatial representation | Sequential inference from partial observations and noisy body-relative motion; predict unobserved boundaries, reconstruct geometry and estimate relative pose | Test coherent, reusable representation beyond independent local decoding. Evaluate uncertainty, viewpoint invariance and transfer. |
| 3: specialization | Add reusable pretrained spatial modules to B; transfer to novel layouts and observation rules | Test whether relevant specialization, rather than pretraining alone, changes the cost–accuracy frontier. |
| 4: navigation | Shared controller driven by each model's inferred state, with common goals/action set; closed-loop and held-out routes | Test whether the inferred representation is functionally useful. |
| 5: human bridge | Compare prospective behavioral learning, retention, load and representational predictions to human pilot/EEG/fMRI | Test convergent predictions; optional auditory adapter, not a prerequisite. |

Stages 1–4 progressively add complexity. A/B/C should not receive different tasks or target information in a comparison. A novel mapping is not necessarily harder in every modality; independently manipulate observation noise, viewpoint, geometry, motion drift and observation rule. For stage 2, plan sparse/ambiguous observations and revisits; the current idealized movement increments can reconstruct relative pose by integration, and nonbranching routes can be traversed by wall following. Neither is evidence of learning a map. Add ambiguous junctions/branches and route transfer only after the minimal benchmark works. Use probabilistic map and simple direct regression/recurrent-network/reactive baselines. Choose a common representation target and controller interface before training.

## Current benchmark (implemented in v2.2)

Generate the same controlled teacher replays through synthetic L/M/W/S/U corridors. These are proposed geometries, not digitized human AudioMaze layouts. Stage 1 estimates three capped body-relative ray ranges in metres (left, front, right); width and lateral offset only have their straight-corridor interpretation when the heading is aligned. The primary abstract observation is a normalized logarithmic range transform followed by a fixed orthonormal mixture, plus illustrative feature noise. It has a known inverse for checks. `mixed_linear` is an alternate synthetic observation rule for a separate transfer test. This small invertible task is intentionally a mechanism sanity check, not a complete navigation problem. Do not claim learning or a map from it alone.

Inputs and labels are separated: `observations.csv` carries three sensory features and idealized movement increments, `targets.csv` carries true pose/ranges and censoring, `mazes.json` carries true layout. Metadata keys are for joins/splits only. Train/validation/test splits are frozen by parent layout; M and W share a zigzag family and are held out together initially. Rotate held-out families in a later preregistered design and report per-family complexity (length, angles, turns) rather than treating letters as equivalent. All models receive identical replays, noise draws, exposure and permissible input features. Avoid leakage through true pose, maze IDs, shape, labels, episode index or teacher trajectory during actual closed-loop evaluation. A known-mapping inverse oracle is not a learned model and may not represent human performance. The old pulse-rate encoding is retained as an optional adapter and is not used for this benchmark.

### Width-profile extension

The four paired profiles add independent variation in local spatial extent
without requiring auditory-specific inference. Every L/M/W/S/U parent has
uniform, narrowing, widening and doorway conditions, matched in route,
baseline width, sample times, absolute lateral offsets and noise draws.
Baseline widths are 1.6 and 2.4 m; tapered changes are symmetric at
+/-0.4 m, with 0.8 and 1.2 m abrupt doorway alternatives. Tapers span
1.8 m, doorways 0.7 m. Features are placed on the first or last straight
segment, centered 2 m from the route endpoint. The original 12 parent
layouts per shape and their split memberships are retained; their widths
are now assigned two balanced levels instead of random continuous widths.

The eight training parents per training shape cross baseline width,
door aperture and feature end (2 x 2 x 2). Within each shape and split,
these factors are marginally balanced; the two-parent validation and
parent-test sets are not full factorial. M/W remain jointly held out.
There are 60 parents, 240 profiles and 720 replays. The default replay
offsets are 0 and +/-0.24 m across all parents, independent of aperture.
Observations retain the original three range-derived features and motion
columns; the feature label, aperture, nominal width and true map are
reserved for evaluation. All four profiles of a parent must stay together
in training, validation, testing and bootstrap resampling.

Use uniform profiles as controls for acquisition of local width and
cross-view boundary representations. Examine inference error, executed
cost, uncertainty and transfer at the modified cross-section, on
approach and outside it. Compare paired stations in the uniform controls
rather than only averaging over an entire route. Narrowing and widening
have matched absolute width changes; doorway aperture and longitudinal
length differ from the taper. An abruptness-only claim would require an
additional matched-aperture and matched-duration contrast. Feature
profiles are local, symmetric and nonbranching; multiple doorways,
asymmetric offsets, and independent geometry combinations remain future
extensions. The three rays do not necessarily observe a doorway ahead;
no claim of future-doorway inference, collision avoidance or navigation
performance is supported by these teacher replays. Add richer views,
uncertainty and a shared controller only when justified by the next stage.

For Stage 2, define a latent egocentric layout (e.g., a local occupancy grid or boundary segments) and allocentric belief over pose/layout relative to start; assess reconstruction on unobserved or occluded regions, boundary consistency across views, and recovery under drift or ambiguity. Provide uncertainty. An internal representation should be evaluated by its ability to predict withheld observations, localize/relocalize and transfer across trajectories. Use metrics such as boundary distance/occupancy error, pose error and cross-view geometry decoding, in addition to local range MAE. All of these map/pose measures are planned, not currently computed by the generator.

## Hypotheses and evaluation

H1: B reduces executed inference cost at matched held-out spatial accuracy relative to A after sufficient learning. If amortized initialization does not save enough refinement to offset overhead, or yields worse spatial estimates, the hypothesis is not supported under the cost model.

H2: C improves the cost–error frontier relative to B and matched pretraining controls specifically when previously learned computations are relevant. If equally pretrained unrelated/generalist modules perform similarly, or routing/pretraining overhead dominates, the specialization hypothesis is weakened. Demonstrate selective module contribution through ablation and transfer, not gate activation alone.

H3: Ambiguity or a changed observation rule can increase refinement or alter module use when the existing direct estimate is unreliable. An unfamiliar geometry need not automatically increase effort if its structure generalizes. Separate uncertainty, geometry novelty and mapping change. Compare calibrated uncertainty and physical error, not predictive free energy alone.

Primary comparison: inference cost at matched spatial representation quality (local error first, map/pose error later) and quality at matched budget. Track per-episode and cumulative executed operations, iteration counts, routing overhead, task adaptation and pretraining separately; compare Pareto fronts and break-even exposure. Use validation to set stopping criteria and equivalence margins, with held-out geometry and independent seeds. Report capped versus uncapped range estimates; repeated frames are clustered within episodes and parent geometry. Later navigation measures include success, collision rate, route efficiency and decision latency, with equal controller inputs/actions/termination. A common controller may need to be robust to different representation errors; controller tuning must not leak test data. See `energy.md`.

## Human bridge (not a constraint on core architecture)

AudioMaze is an external trajectory/EEG reference with a different sensory interface. Its public one-session demo is suitable for technical processing checks only. Use the original Shikauchi map-learning versus feedback-only comparison when appropriate data become available. Human auditory studies can motivate empirical tasks and validate general predictions about learning curves, transfer and uncertainty; heterogeneous aggregate data cannot establish the proposed causal mechanism. Later add an auditory encoder if needed, and export spatial representational dissimilarities, uncertainty and cost proxies for EEG/fMRI hypotheses. Do not identify module units with individual neural populations or equate EEG/BOLD changes to metabolic savings. A failure to reproduce the exact human sensory mapping is not a failure of the computational mechanism; a failure to predict preregistered cross-task effects is informative.


## v0.3 mechanistic investigation

The direct estimators/policies, A/B/C, resource penalty and specialist
controls now have original implementations. See `implementation.md` for
architecture, data and cost contracts and `mechanistic_hypotheses.md`
for supporting and falsifying outcomes. The implementation must not be
used to assume H1-H6 hold. Validation-only comparisons select matched
budgets; independent test parents and topology challenges remain for
frozen evaluation. The grid navigation sandbox and shared occupancy map
are preliminary extensions, not proof of a learned spatial mechanism.
