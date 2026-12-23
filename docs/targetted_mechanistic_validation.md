# CompNeuro — Targeted mechanistic validation

## 1. Objective

Determine whether the failure to demonstrate an advantage from specialised spatial recruitment arises from:

- Redundancy with hand-coded odometry.
- Insufficient coupling between sensory observations and spatial belief correction.
- Loss of specialist competence through the learned sensory interface.
- Limited functional benefit of specialised computation under the tested conditions.

The objective is scientific diagnosis. Do not redesign the experiment to obtain favourable results for Model C.

## 2. Implementation constraints

Inspect the latest repository, `AGENTS.md`, `docs/representation.md` and existing representation-first results before implementation.

- Preserve Experiment 1 and the existing representation-first Stages 0–3.
- Reuse existing models, datasets, pretrained weights, evaluation functions and cost accounting wherever applicable.
- Implement the investigation as a separate diagnostic experiment with configurable interventions.
- Avoid duplicating model implementations or broadly refactoring the repository.
- Preserve existing results and regression tests.
- Document every scientific and architectural change.
- Do not implement additional navigation tasks, grid-cell analyses or CETUS campaigns.

## 3. Experiment A — Control for hand-coded odometry

Determine whether hand-coded odometry accounts for the advantage of Models A/B/C and makes learned spatial specialists redundant.

Implement two matched experimental conditions.

| Condition | Available information |
|---|---|
| Shared odometry | All models receive the same computed odometric estimate and its uncertainty. |
| Raw motion | All learned models receive noisy incremental motion only. |

In the raw-motion condition, retain analytical odometry as an independent baseline. Include its computational expenditure when used within a model.

Use identical training observations, motion noise, trajectories and supervision across comparable configurations.

Measure:

- Position and heading error.
- Accumulated drift during motion-only intervals.
- Computational expenditure.
- Benefit of relevant specialist removal.
- Performance relative to the analytical odometry baseline.

First determine whether the existing architecture has an unequal information or computational advantage. Do not remove temporal priors that are essential to predictive coding. Ensure that their construction is explicit and appropriately controlled.

## 4. Experiment B — Spatial belief correction

Extend the existing replay environment with one controlled sensory blackout and restoration task.

### Trial sequence

1. Begin from a known or equivalently uncertain initial spatial state.
2. Provide informative boundary observations and self-motion.
3. Temporarily remove boundary observations.
4. Introduce noisy self-motion and allow positional uncertainty to accumulate.
5. Restore informative boundary observations.
6. Measure subsequent spatial belief correction.

Use the same previously learned environment across the primary trials. Ensure that its geometry and the available observation history provide sufficient information for localisation.

Include the following conditions:

- Continuous boundary information.
- Boundary information temporarily unavailable.
- Boundary information restored.
- Uninformative or ambiguous boundary information restored.
- Restoration through an unfamiliar sensory encoding.

Before training neural models, verify that an information-matched Bayesian or analytical reference can use restored observations to reduce positional uncertainty. Do not provide the reference with privileged map information unless the same information is permitted for all models.

### Minimal architectural change

Where absent, introduce an explicit coupling between sensory prediction error and spatial belief updating in the existing predictive-coding models.

Use the existing generative model where possible. Verify numerically that the sensory prediction error can influence the estimated pose.

Do not provide ground-truth pose to the inference process.

### Measurements

- Pose error immediately before sensory restoration.
- Pose error at fixed intervals following restoration.
- Absolute and proportional error reduction.
- Time or number of observations required for recovery.
- Prediction error and uncertainty.
- Executed refinement steps and MACs.
- Accuracy under restricted refinement.

The critical contrast is whether boundary restoration produces greater correction than the matched motion-only condition.

## 5. Experiment C — Validate the specialist interface

Reuse the existing pretrained spatial specialists. Evaluate them sequentially through four conditions.

| Condition | Implementation |
|---|---|
| Native interface | Specialist receives its original pretraining inputs. |
| Ideal interface | Specialist receives correctly transformed permitted sensory inputs. |
| Learned interface | Specialist receives inputs from the learned transfer adapter. |
| Adaptive recruitment | Existing Model C learns when to access the specialist. |

The ideal interface may use the known encoding transformation or an independently calibrated decoder for diagnostic purposes. It must not use hidden position, map or target information.

Evaluate specialist input distributions, output errors and the downstream usefulness of those outputs.

Compare each condition against:

- Relevant pretrained specialist.
- Matched pretrained generalist.
- Randomly initialised module.
- Existing Model B without specialist access.

Where necessary, temporarily force specialist execution to test its potential contribution. Keep forced execution separate from the learned-routing condition.

Test acute specialist removal using identical evaluation trajectories and noise.

## 6. Mechanistic predictions

| Hypothesis | Supporting result |
|---|---|
| Odometry redundancy | Specialist utility increases when redundant analytical computation is removed. |
| Deficient belief correction | Boundary restoration improves pose estimation after introducing valid sensory-to-belief coupling. |
| Interface failure | Specialist succeeds with the ideal interface but loses utility through the learned adapter. |
| Routing failure | Specialist provides a benefit with the learned interface and forced execution, but adaptive recruitment fails to exploit it. |
| Limited specialisation advantage | Competent specialists provide no additional benefit over matched generalists even with validated interfaces. |

Treat all five outcomes as scientifically informative.

## 7. Minimal execution plan

Run the experiments sequentially.

**Phase 1 — Audit and analytical validation**

- Inspect existing information pathways and specialist interfaces.
- Verify numerical inference, boundary observability and pose correction.
- Reuse saved checkpoints where possible.
- Determine which comparisons can be completed without retraining.

**Phase 2 — Small matched pilot**

- Initially use two independent training seeds.
- Use one arena family and a small set of paired trajectories.
- Retain existing training budgets where appropriate.
- Test zero resource penalty and one existing nonzero penalty.
- Evaluate only the model comparisons necessary to isolate each suspected failure.

**Phase 3 — Independent verification**

Verify any identified mechanistic effect using fresh seeds and held-out trajectories. Do not interpret a two-seed absence of advantage as equivalence.

Avoid running the full factorial combination of every intervention unless a specific diagnostic contrast requires it.

## 8. Validation and reporting

Require regression tests for:

- Equivalent information availability.
- Odometry and motion-coordinate correctness.
- Absence of privileged information.
- Numerical pose-correction behaviour.
- Identical evaluation trajectories across interventions.
- Executed computational costs.
- Checkpoint reproducibility.

Produce a concise report containing:

1. What was changed and why.
2. Which existing code and checkpoints were reused.
3. Learning and spatial correction curves.
4. Specialist performance at each interface stage.
5. Matched accuracy–cost comparisons.
6. Specialist and refinement ablation results.
7. Runtime, memory requirements and actual test results.
8. Remaining architectural confounds.
9. A scientific recommendation to retain, revise or discontinue Model C.

Provide a single local execution command and preserve machine-readable results.

Do not launch a full simulation campaign. Do not increase experimental complexity to compensate for a negative result.

If the specialist is competent, the interface is validated, sensory information supports spatial belief correction, and specialised recruitment still provides no consistent additional benefit, report that outcome explicitly. Consider narrowing the subsequent investigation to direct learning versus resource-efficient inference.
