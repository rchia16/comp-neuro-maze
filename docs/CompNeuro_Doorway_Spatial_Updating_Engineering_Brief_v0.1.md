# CompNeuro engineering brief v0.1
## Minimal doorway spatial updating experiment

**Status** — Proposed development experiment. No results or confirmation implied.  
**Repository** — [rchia16/comp-neuro-maze](https://github.com/rchia16/comp-neuro-maze)  
**Branch** — `experiment/doorway-spatial-updating-v0.1`  
**Scope** — Local implementation, pilot, fresh-seed verification and scientific decision.

## 1. Scientific purpose

**How does the brain learn to use novel sensory information efficiently and flexibly to represent space?** (SF-01)

This stage asks a narrower question. **When must a learner maintain and update spatial information to locate a doorway, and can we distinguish that computation from simpler alternatives?**

Keep all three accounts viable (SF-02, CN-01).

- **H-DIRECT** allows learned sensory-to-spatial or sensory-to-action mappings, including recurrent and cached solutions.
- **H-INFERENCE** proposes that learned initialisation and selective iterative refinement can reduce the cost of accurate inference.
- **H-RECRUIT** proposes that existing specialised spatial computations can improve learning, cost or transfer and contribute causally.

The wider hypothesis is that resource pressure can encourage selective reuse. This stage establishes a task on which to test that hypothesis later. A direct learner can perform spatial updating. Success here cannot identify predictive coding, specialised recruitment, human perception or biological energy savings.

## 2. Starting point and authority

Read the repository AGENTS.md and README.md and inspect relevant code, configurations and reports before editing. Review `docs/recovery.md`, `docs/representation.md`, `docs/mechanistic_validation.md`, `docs/correction_v0.1.md` and `docs/steering.md`.

Consult the latest available project sources. Reference baseline dated 25 December 2026:

| Source | Sections |
|---|---|
| Scientific Framework v1.1 | SF-01–SF-05 |
| Research Roadmap v1.1 | RM-02–RM-03 |
| CompNeuro Research Design v1.1 | CN-00–CN-03, CN-05–CN-09 |
| Cross-Experiment Predictions v1.1 | XP-01–XP-02, XP-06 |
| Research Status v1.3 | RS-03a, RS-04, RS-04a, RS-04b, RS-05, RS-08 |

Check saved sources if a numbered document is missing. Record unavailable evidence and flag conflicts under SF-05. Preserve historical protocols, outputs and identifiers. The earlier pilots showed weak policy recovery, an endpoint correction competitive with iteration, unresolved specialist translation and use, and a steering floor. Avoid treating any as a confirmed mechanism ranking.

## 3. Branch workflow

Check the working tree, remotes and local and remote branches. Preserve unrelated changes. Fetch origin. If the branch exists, resume it safely, tracking its remote where appropriate. For a new branch use:

```bash
git fetch origin
git switch -c experiment/doorway-spatial-updating-v0.1 origin/main
git push -u origin experiment/doorway-spatial-updating-v0.1
```

Record the base SHA. Run the baseline regression suite before edits. Commit and push the completed work on this branch. Do not force-push, merge or modify main. If remote access fails, preserve local commits and report the exact blocker.

## 4. Task and geometry

Build deterministic continuous 2D teacher trajectories around a wall containing one doorway. Parameterise wall pose, opening centre and width, start pose, translation and rotation magnitudes and directions, curvature, observation duration, sampling, retention interval, masks and sensory and self-motion uncertainty. Validate physical feasibility and visibility independently. No steering policy is required.

At a fixed decision point estimate the doorway centre relative to the agent. Define the coordinate frame, signs, units, angle wrapping and observation/motion timing. For world doorway centre c, final agent position p and heading theta, use the independent scoring target

`d = R(-theta) (c - p)`.

Use Euclidean displacement error in metres as the primary metric. Specify the supervised vector loss. Derive distance and bearing from the prediction. Report wrapped absolute angular error, distance error, balanced left/right accuracy, width error where identifiable and uncertainty calibration where supported. Define exclusions for undefined bearing and ties before generating trials.

Keep ground truth, condition labels, geometry metadata and identifiers outside model inputs. Hold sampling opportunities, duration, uncertainty and target distributions comparable except for the intended manipulation.

| Proposed local ID | Condition | Diagnostic purpose |
|---|---|---|
| CN-DSU-01 | Doorway visible at decision | Current interpretation |
| CN-DSU-02 | Observe, occlude, remain still | Retention |
| CN-DSU-03 | Observe, occlude, translate without turning | Translational updating |
| CN-DSU-04 | Observe, occlude, rotate in place | Rotational updating |
| CN-DSU-05 | Translate and rotate during occlusion | Combined updating |
| CN-DSU-06 | Successive views expose complementary geometry | Evidence integration |
| CN-DSU-07 | Remove informative historical evidence | Negative information control |

Use these identifiers only for this investigation. Preserve SP and existing identifiers. Include matched zero-motion and varying-delay controls. Avoid confounding longer movements with longer retention.

## 5. Counterfactual pairs and shortcuts

Build and verify all three contrasts. Keep pairs intact during splitting, evaluation and resampling.

1. **History required.** Match start and end poses, complete self-motion inputs, initial observations, final observations and masks. Vary doorway location so that only intervening evidence distinguishes the answers. Balance opposite left/right labels within exact endpoint pairs. Couple nuisance noise where needed. Verify equality on the actual model inputs after preprocessing. Prove the 50% endpoint-only classification ceiling on this balanced subset. Do not extend that ceiling to continuous error or other subsets.
2. **Updating required.** Match the last visible egocentric doorway observation and retention interval. Vary subsequent translation or rotation so that the correct final egocentric answer changes. Match final sensory features and masks. Where the current input includes motion, use a common stationary final sample to avoid a last-step shortcut. Independently balance initial geometry and movement so motion alone cannot predict the answer. A remembered bearing without updating should fail on suitable movements.
3. **Sequential integration required.** Reveal complementary parts of the doorway across viewpoints. Demonstrate analytically or numerically that the sequence conveys more target information than the strongest single view plus endpoint and matched motion. Include a best-single-view comparator. A repeated reading of identical evidence cannot establish integration.

Remove informative history, shuffle temporal evidence, substitute distribution-matched motion histories and evaluate sensory-only, motion-only and mask-only controls. Establish which information each intervention retains. Check shortcuts through timing, ordering, trajectory templates, masks, random seeds, padding and metadata. Preserve impossible or ambiguous trials in the audit record. Never discard difficult cases after inspecting performance.

## 6. Observation feasibility before training

Start with the historical nine numerical inputs (CN-02): three mixed compressed left/front/right boundary ranges, three availability indicators and noisy forward, lateral and rotational motion. Reuse the repository's exact conventions and document deviations.

Determine whether the rays can resolve the opening and its edges along each trajectory. Verify by ray geometry and ambiguous counterexamples. If inadequate, preserve this reference and introduce the smallest separately versioned angular sampling change that restores the required information. Report both configurations and why each target is or is not identifiable. Never provide the true doorway centre to an evidence-matched observer.

Use identical available evidence for matched learners. Keep raw observations and explicitly derived features, such as integrated motion, in separate matched panels. Fit transforms and normalisation on training data only. This is an abstract sensory task.

## 7. Required controls

| Comparator | Test |
|---|---|
| Chance and training-set mean | Trivial classification and regression performance |
| Current-observation MLP | Endpoint interpretation |
| Last-visible estimate held unchanged | Retention without updating |
| Motion-only, sensory-only and mask-only predictors | Shortcuts and information dependence |
| Nearest-neighbour cache | Memorisation of familiar sequences |
| Fixed-window MLP with full trial history | Direct sequence mapping |
| Last informative view plus subsequent motion | Sufficiency of a single anchor and movement |
| Recurrent GRU | Strong learned history-aware baseline |
| Analytical geometric updater | Single estimate propagated using observed self-motion |
| History-aware Bayesian observer | Reference under explicit priors, observation likelihood and motion noise |
| Ground-truth oracle | Independent geometry and scoring verification only |

Distinguish the oracle from evidence-matched references. Document how an informative view is selected without privileged labels. Report any privileged comparator separately. The Bayesian reference is model-dependent unless optimality is established. Verify it on noiseless fixtures and small cases with known posteriors.

Match trainable models on evidence, supervision, exposure and optimisation opportunity. Report model state, trainable parameters, tuning procedure, capacity and executed work. Make capacity-matched and compute-matched comparisons separately where feasible. Report unmatched comparisons explicitly.

## 8. Development and evaluation

Split by parent geometry and trajectory family before generating variants. Keep all related variants and counterfactual pairs together. Test fresh trajectories, unseen door locations and widths, translation magnitudes, rotation angles, novel translation–rotation combinations and held-out path families. Keep encoding fixed. Freeze learner weights for evaluation.

Use separate environment and training seeds. Start with a small local pilot. Before fresh-seed verification, freeze the generator, noise levels, splits, seed counts and rationale, exposure checkpoints, practical margins, uncertainty method, recovery criteria and scoring version. Retain all revisions. Do not tune on verification outcomes or open confirmatory data.

Record learning curves, errors, uncertainty, failures, generalisation loss, exposure to a shared accuracy criterion and actual computational costs. Include preprocessing, training, any pretraining, inference, memory and failures. Document omitted costs and MAC conventions. Keep computational penalties off. Avoid counting early failure as an efficiency gain.

Report paired differences with uncertainty across independent training seeds and held-out parent geometries. Account for repeated trials and paired conditions. Report individual seeds when samples are too small for reliable interval estimates. Distinguish a precise null from inadequate precision.

## 9. Scientific gates

Produce both a readable decision table and a machine-readable gate report. For each gate record metric, subset, expected criterion, estimate, uncertainty, evidence path, decision and reason. Missing evidence cannot pass. The numerical criteria below are proposed development thresholds. Justify and freeze them before verification. Document any revision prospectively.

### Gate 0 — Engineering validity

Require deterministic replay, independently verified geometry and targets, correct rotation and wrapping, mask and motion timing, disjoint splits, matched-pair invariants, leakage checks and passing regressions. Record pre-existing failures separately. Block interpretation if validity remains unresolved.

### Gate 1 — Information identifiability

- Prove the 50% endpoint-only ceiling for balanced binary counterfactual pairs.
- Verify that removing distinguishing history eliminates the label information on that subset.
- Require the history-aware reference to reach at least 80% balanced accuracy at nominal noise and exceed the endpoint ceiling by at least 25 percentage points. The 80% criterion is stricter when the ceiling is 50%.
- Verify noiseless recovery wherever identifiable. Report sensitivity to noise and unresolved targets.

If the evidence cannot support the answer, revise sensing or trajectory design before training larger models.

### Gate 2 — Updating versus retention

Verify retention competence when stationary. Show that movement selectively worsens the unchanged remembered estimate and that the evidence-matched geometric updater reduces error on held-out movements. Compare the updater's advantage under motion with its advantage at zero motion, at matched delay. Report translation and rotation separately. Require the prespecified practical effect and adequate precision.

### Gate 3 — Learned updating

At least one learned history-aware model must outperform relevant restricted-information controls on held-out movements and geometries by the frozen margin. Removing informative evidence must impair performance. Exclude motion, masks and other shortcuts as sufficient explanations. Require at least one prespecified challenge level away from floor and ceiling. Report whether simpler learners match the reference. Direct success is valid evidence.

### Gate 4 — Diagnostic recovery

Generate independent synthetic behaviour from known current-only, retention-only, updating and caching strategies. Recover them from observable responses under realistic noise. Hold out seeds and layouts. Exclude model identifiers, internal state, gate traces and architecture-specific cost signatures. Report confusion matrices, per-strategy recall, uncertainty and permutation chance comparisons. Test sensitivity to sampling and noise. Predefine minimum useful recovery and an unresolved outcome. Revise if critical strategies remain confusable.

This tests task sensitivity. Full H-DIRECT, H-INFERENCE and H-RECRUIT model and parameter recovery remains a later requirement under CN-09 and XP-06.

### Decision

- **PASS** — All gates supported. Recommend a separate controlled adaptive inference investigation.
- **REVISE** — Valid evidence indicates inadequate discrimination, learning, precision or task calibration.
- **BLOCKED** — Implementation, information validity or essential evidence remains unresolved.

Do not begin the next stage automatically. Report negative results and the smallest justified revision. Never change the task to favour a preferred architecture.

## 10. Software and outputs

Keep entry points and shared Python modules at repository root. Reuse existing utilities. Suggested modules are `doorway_geometry.py`, `doorway_observations.py`, `doorway_trials.py`, `doorway_baselines.py`, `doorway_reference.py` and `doorway_metrics.py`. Provide `run_doorway.py`, `analyse_doorway.py`, `plot_doorway.py`, `config/doorway_v01.json`, focused tests under `tests/` and `docs/doorway_v0.1.md`. Link from the README.

Follow existing style, approximately 80-character lines and minimal dependencies. Provide one command for a complete pilot and separate validation, analysis and plotting commands. Use fresh output directories, deterministic fixtures and checkpoints or resume support where justified.

Generate figures showing representative trajectories and occlusion, counterfactual pairs, predicted versus true locations, condition errors, motion and delay effects, history removal, learning and transfer curves, cost versus accuracy and recovery confusion matrices.

Run the regression suite before and after changes, targeted tests, a local end-to-end pilot and fresh-seed verification when prerequisites and resources permit. Report exact commands, actual counts, untested features and blockers. Never fabricate missing results.

Package a compact independent audit archive containing the executed source revision and hashes, environment, effective configuration and hash, seed plan, split and dataset hashes, regeneration instructions, per-trial predictions and targets, costs, checkpoints, uncertainty estimates, gate report, logs, runtime and memory, figures and reproduction commands. Preserve failed runs. Keep large generated files outside Git.

## 11. Deliver and stop

Push the branch and return the branch URL, base and final SHAs, executed source provenance, methods, commands, tests, pilot and verification evidence, downloadable archive, gate decisions, contradictory results and smallest justified next experiment.

Keep the live implementation record in the repository and versioned artefacts. Flag consequential scientific decisions for the relevant numbered sources. No routine replacement of project files.

Defer new predictive coding mechanisms, adaptive stopping, routing, specialist banks, resource-penalty sweeps, reinforcement learning, autonomous navigation, AudioMaze or SP changes, EEG/fMRI, CETUS and confirmation. Preserve their existing implementations.

End the report by answering **does the experiment establish when spatial information must be maintained and updated, and can we reliably distinguish that computation from simpler alternatives?**
