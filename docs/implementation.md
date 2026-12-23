# v0.3 | Mechanistic modelling framework

The primary comparison is between direct learning, adaptive inference and
adaptive use of prior computation. This is original code motivated by the
published mechanisms, not a numerical reproduction of either publication.
See `mechanistic_hypotheses.md` for prospective contrasts and falsifiers.

## Local inference (implemented)

All models receive nine numbers: three mixed range features, three
visibility flags and three noisy motion increments. Only training losses
and offline scoring receive the capped true ranges. No model input uses
parent identifiers, shape, absolute world pose, or true map. Local width
and lateral displacement are derived from left/right ray span/midpoint;
at corners these are not the nominal profile width or true offset. Global
heading cannot be inferred from the local observation alone. A shared
odometric state tracks heading relative to the first observation.

The common generative hierarchy uses a trainable 3 -> 12 -> 3 map with a
nonlinear hidden layer, calibrated from labelled training ranges and noisy
observations and frozen during target-task training. The hierarchical
inference energy includes upper and lower prediction errors and a weak
motion-conditioned temporal prior. Model A initializes from the previous
estimated state, then updates both latent layers with explicit error
gradients. Temporal reliability falls at large turns. No recognition net.
A/B/C share this calibrated generator; A varies its maximum updates.
This is supervised spatial adaptation of predictive coding, not a claim
that the biological brain has access to metric ground-truth labels.

Model B learns an initial range estimate and heteroscedastic uncertainty
score, with a finite learned stopping hazard conditioned on residual,
uncertainty, channel visibility and remaining iteration index. The
training loss integrates over possible stopping times, including immediate
stop. Expected path MACs are differentiable in the hazard probabilities.
Evaluation samples discrete stop decisions by seeded random generator;
deterministic mode is used for ablations. Active rows only are refined.
There is no training-epoch-dependent stopping schedule. The expected
spatial estimate is used as the next training prior (detached); actual
inference propagates its selected estimate. This relaxation is a modelling
assumption and possible train/test mismatch. The uncertainty score needs
calibration; its presence does not establish adaptive computation.

The direct spatial baseline is an MLP; a GRU provides a history baseline.
Both receive the same labelled calibration rows/epochs as the generator,
then the same target-task windows as B/C. GRU calibration starts from zero
state; target training propagates gradients within a contiguous window.
Predictive-coding local estimates are detached between frames. The A/B/C
generator is fitted with the same information but a different objective;
report total calibration/training work and supervision explicitly. A has
no additional learned recognition weights. A known analytic inverse is
an encoding-knowledge upper bound, not a learned policy or map oracle.

## Specialist bank and controls (implemented)

Five independent, frozen small networks learn mathematical primitives
from synthetic, non-maze data: boundary denoising, egocentric range
relationships, rotation, noisy belief update and path integration.
Inputs include noisy ranges, previous range/pose, movement and visibility.
Their tasks and labels are synthetic hypotheses about useful inductive
biases; verify each independent primitive's validation error. These are
not cortical populations, nor pretrained navigation checkpoint weights.

The router receives context, recognition estimate and its uncertainty,
not a correct route label. It chooses from nine routes: bypass, five
single slots, and three pairs. A learned adapter turns module output into
a correction to the range estimate. A pair averages the two corrections.
The finite route set is a simplifying constraint (not arbitrary module
composition). The training objective marginalises all routes and stopping
times. At inference only the chosen experts execute, plus router overhead.
Task codes identify each primitive, not which module should be selected.

| Control | Purpose |
| --- | --- |
| C_generalist | Same bank, each slot learns all five tasks; equal examples/updates/size. |
| C_random | Same frozen architecture, random weights, no pretraining cost. |
| C_unrelated | Same exposure and size, unrelated nonlinear nuisance targets. |
| C_fixed | Boundary+relationship pair always active; no adaptive routing. |
| B_capacity | Nonmodular hybrid with nearest total parameter count to C. |
| B_compute | Multiple recognition widths to span C's executed budgets. |
| B_pretrained | One always-on jointly pretrained wide generalist; matched primitive examples/updates, approximate total capacity. |

C_generalist and C_unrelated also test adaptive routing without the
specified task-relevant specialization. B_pretrained has a fixed boundary
task code and no routing; its larger network consumes more MACs during
pretraining, recorded separately. Capacity matching is approximate and
matches total parameters, not trainable ones. Compute matching is chosen
on validation, and unmatched comparisons remain unmatched. A full
orthogonal factorial of architecture, pretraining and routing is not yet
established (fixed routing is tested with the specialised bank).

Record route fractions by epoch, selected routes by observation and
frozen-bank validation errors. `evaluate.py --ablations` implements
route exclusion and zero-output intervention. Zeroing still charges the
executed module; earlier interventions can affect subsequent beliefs and
routing. A change in gates is not evidence of a useful computation.

## Training, resource cost and selection

See `energy.md` for conventions. B/C train with expected spatial squared
error plus lambda times expected MACs / 1000, and an uncertainty scoring
term. Lambda includes zero and multiple nonzero values. The training
algorithm evaluates all candidate paths, so training compute is not the
expected inference compute. The adaptation penalty gamma selects among
validation checkpoints using cumulative training work normalized by the
number of available training frames; it is a discrete optimisation over
training duration, not a differentiable energy model of synaptic change.
All epochs actually executed, including unsuccessful checkpoint search,
are logged separately. Generator and bank training are constant with
respect to checkpoint choice but included in total learning cost.

The comparison configuration includes five seeds, multiple penalties and
two adaptation penalties. It is intentionally more expensive than the
smoke configuration. Use `train.py` for one run, `compare_models.py` for
the factorial sweep. The runner uses the CPU and one PyTorch thread for
reproducible small experiments. Do not infer computational superiority
from the preliminary short runs. Matching and Pareto functions use
validation, not final test. Bootstrap function resamples seed and parent
levels; complete paired cells are required. Final confirmatory inference
and multiplicity correction require a frozen statistical plan.

## Generalisation and sequential representation

`evaluate.py` evaluates independent sensory noise, missing mixed channels,
movement noise and remapping at fixed geometry. `adapt_mapping.py` trains
on remapped training parents only, retaining frozen banks, with equal
budgets for warm-started versus reset recognition/routing weights. It
also recalibrates the observation generator with equal exposure. An
alternative initial generator-reset control is a possible extension.
`challenge.py` makes new width, new layout-seed or combined challenge
sets. Width-only retains original centerlines and absolute replay offsets.
The evaluation CLI requires an explicit challenge flag and reference hash,
and restricts scoring to held-out partitions. Joint novel width features
within a single original polygon (e.g. two independently placed doors)
remain an extension; the existing width-profile pairs are untouched.

`sequential.py` replays an existing polygon route and its reverse, with
new observations and noisy movement, to test map accumulation and
revisitation. The original benchmark is still preserved. `SpatialMap`
integrates egocentric inferred rays in a local allocentric occupancy grid.
Its optional shared-map particle filter is an approximate Bayesian
localiser (not full joint SLAM). The analytic-inverse particle baseline
knows the encoding but not the true pose/map. Before assimilating each
scan, predict ranges from the existing map. Score remembered-range error
and coverage, pose and heading errors relative to start, free/wall IoU and
map coverage offline. Keep map and prediction files. All learned local
models use a common map updater; their map/pose operations are not yet
learned or assigned to specialist modules. Occluded geometry follows
first-hit rays; missing mixed channels are a distinct observation loss.
Three rays and approximate motion may not resolve aliasing at revisits.

## Autonomous navigation (exploratory implementation)

`navigation.py` is a separate integer-grid environment with branching,
alternate paths, new detour families, collisions and two sequential goals.
No true map or pose enters the policy/agent interface. The goal is
explicitly provided as a coordinate in the starting frame; initial pose
is zero by convention. Local estimates feed a common occupancy-based A*
controller. A Bayesian baseline uses the known sensor inverse and a
particle map; a map-and-pose oracle is labelled separately. Reactive and
recurrent policies use exactly the same oracle-labelled training
trajectories and receive the same noisy observations, motion and goals at
evaluation. The recurrent policy trains with backpropagation through the
complete demonstration. No oracle actions are supplied during nonoracle
rollouts. Goal relocation preserves agent memory. Score success, failed
or unattempted second goals, collisions, path length, route efficiency,
latency, local MACs, map reads/writes and expanded planner nodes.

The grid environment is not yet a closed-loop version of all original
continuous L/M/W/S/U polygons. Learned local estimators were trained on
replay data; imitation policies use a different task supervision budget.
Therefore H6 cannot be inferred causally from these initial sandbox
comparisons. Match training exposure and policy/controller assumptions,
validate actual route transfer and add continuous geometry closed-loop
experiments before a scientific navigation comparison.

## Neural predictions

Export per-observation inferred ranges, uncertainty, prediction error,
route, iterative work, odometry and costs. `evaluate.py` exports matched
probe range-state RDMs (Euclidean distances) and ground-truth RDMs. They
are candidate regressors, not all-network activation RDMs or predictions
of a particular cortical location. Evaluate geometry RDM stability
across mapped observations and compare to acoustic/sensory RDMs later.
Human predictive-likelihood fitting and EEG/fMRI validation await usable
external trial-level data and a prospective analysis plan.
