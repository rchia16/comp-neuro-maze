# Scientific framework · efficient and flexible perceptual learning

**Source ID:** SF | **Reference revision:** 1.1 | **As of:** 25 December 2026 | **Status:** governing research framework; hypotheses, not findings.

## SF-01 — Question and ambition

**Working central question:** How does the brain learn to use novel sensory information efficiently and flexibly to represent space?

Use auditory spatial augmentation in blindness and low vision (BLV) as a tractable means to investigate a general principle of neuroscience. The ambition is mechanistic discovery at the standard of Nature Neuroscience, not simply an improved navigation aid or a guaranteed publication. The latest Parent discussion (24–25 Dec) deliberately avoids assuming that automaticity emerges: more proficient deliberate interpretation, learned stimulus–action associations and reusable perceptual computations remain alternatives. Treat the earlier wording "transition from cognition to perception" as the motivation, not an established binary transition or the prespecified result. An earlier formulation used automatic/efficient/flexible; this reference adopts the narrower working formulation following the latest discussion. Confirm final wording with the project owner before manuscript/preregistration.

Mechanistic question: when do learned direct mappings, adaptive inference and reuse of existing specialised computations support accuracy, efficiency and flexibility? Does prior spatial knowledge help learning and transfer, and under what conditions is it unnecessary or counterproductive?

## SF-02 — Mechanisms

| ID | Mechanism | Distinct testable claim |
|---|---|---|
| H-DIRECT | Direct sensory-to-spatial or sensory-to-action learning, including recurrent history and cached associations | Learning a mapping or policy is sufficient to explain improvements; a learned spatial representation is possible, not guaranteed |
| H-INFERENCE | Iterative inference and learned/amortised initialisation with optional refinement | Familiar inputs can require fewer corrections at matched accuracy; uncertainty/changes may selectively restore a benefit of refinement |
| H-RECRUIT | Adaptive reuse of relevant pretrained/specialised computations or inductive biases | Relevant reusable computations improve accuracy–cost or learning–transfer frontiers relative to controls and contribute causally; not simply more parameters or pretraining |

CN-01–CN-09 explain the model comparisons and controls. XP-02 sets out competing predictions. These mechanisms can coexist; no assumed ordering or winner. Include a history-aware Bayesian observer as an information/behaviour reference and a caching competitor to avoid attributing all efficiency to recruitment. These are proposed additions where not already implemented.

## SF-03 — Keep constructs separate

- **Spatial representation:** information about geometry/pose that is predictive across views and useful for unfamiliar actions or judgements, with evidence beyond local decoding or a route-following policy.
- **Accuracy:** spatial error or task success, with uncertainty and chance/ceiling controls.
- **Efficiency:** accuracy-equivalent inference/learning cost in models; response latency, attention demands or subjective effort in people. Distinguish these from each other and report failed attempts, training cost and trade-offs.
- **Flexibility:** first-encounter transfer and adaptive response to changed geometry or encoding; separate immediate transfer, relearning, recovery and retention. Preserve absolute performance, not just relative gaps.
- **Operational automaticity:** maintained performance despite a validated resource challenge and no sacrifice of the secondary task. It can result from a well-practised cognitive strategy. It is not identical to low latency, perception, lack of awareness or physiological energy.
- **Perceptual integration:** use of acquired information in spatial judgements and coordinated behaviour; convergent evidence from cross-action/cross-encoding generalisation, cue combination/conflict and experience. None alone proves an externalised percept.
- **Functional recruitment:** selective causal contribution of task-relevant computations. Gate use, decoding and activation alone do not establish necessity; computational modules are not anatomical populations.
- **Biological/metabolic efficiency:** requires an appropriate physiological measurement and inference. MACs, FLOPs, reaction times, EEG and BOLD are not directly metabolic expenditure.

## SF-04 — Research strategy

Start with identifiable mechanisms (Experiment 1; independent competence/representation-first controls). Then test goal-directed use of information and resource dependence with Experiment 2. Train continuously with turns rather than solely on a discrete maze interface, retain original mazes and stationary judgements for transfer. Assess environmental and encoding changes separately. Parallel behavioural software/pilot; longitudinal behavioural and EEG study; subsequent fMRI after prospective discriminating predictions and reliable behaviour. Translational smart-glasses mobility follows, not a prerequisite for mechanism experiments. Roadmap and gates: RM.

Use matched sensory access, exposure and capacity, known alternatives, causal interventions, parameter/model recovery, sensitivity analyses, matched accuracy–cost frontiers, independent held-out validation and no privileged geometry in policies. Separate information availability, compute, time pressure, memory and model capacity; avoid rewarding the desired representational outcome in a purportedly emergent test. Account for human variability in hearing, blindness onset, residual vision and prior sensory substitution/navigation aid experience. Co-design accessibility with BLV participants. Formal designs need ethical approval, feasibility, sample-size/seed justification and preregistration.

## SF-05 — Document authority and navigation

The following are the canonical reference responsibilities. Refer to stable section IDs, e.g. "CN-04" or "SP-11", rather than informal memory. All are Markdown files in the source set; the project instructions should name them exactly.

| File | ID | Sole responsibility |
|---|---|---|
| 00_Scientific_Framework.md | SF | Question, mechanisms and definitions |
| 01_Research_Roadmap.md | RM | Dependency order and decision gates |
| 02_CompNeuro_Research_Design.md | CN | Computational aims, learning objectives, mechanism comparisons and limits of inference |
| 03_AudioMaze_Research_Design.md | AM | Behavioural aims, task rationale, longitudinal approach and interpretation |
| 04_Neuroimaging_Experiment_Instructions.md | NI | EEG/fMRI hypotheses, tasks and proposed design |
| 05_Cross_Experiment_Predictions.md | XP | Mechanistic alternatives and prospective model–human–neural predictions |
| 06_Evidence_Ledger.md | EL | Literature and dataset/code provenance |
| 07_Research_Decision_Log.md | DL | Historical design choices, reasons and open decisions |
| 08_Research_Status.md | RS | What exists, test results, blockers and verification level |
| 09_Shared_Experimental_Protocol.md | SP | Single shared v2 task, geometry, contrasts, scoring, manifest and fixtures |

**Using 02 and 03.** CN and AM refer to the numbered research designs from revision 1.1 onwards. They explain why each comparison matters and what the results could establish. SP governs shared methods. Keep platform settings, coding tasks and acceptance tests in separately versioned engineering briefs. The earlier unnumbered briefs retain historical value only. Cite their filename and revision when discussing earlier work because some section numbers overlap. See DL-11.

**Authority by question:** specifications say what is intended; repository source/commit says what is implemented at that revision; run manifests/raw outputs/tests say what was executed; primary literature says what external evidence establishes; decision log says why the design changed. A later approved scientific revision supersedes prior design text only in its stated scope. Never promote old implementation to current or a proposal to a result. If code, design or evidence conflict, document both and ask for clarification where consequential.

**Status vocabulary:**
- REQUESTED DESIGN: user instructed design/development; not evidence of execution or final protocol.
- PROPOSED: candidate option, implementation/preregistration not established.
- SNAPSHOT-IMPLEMENTED: relevant source present in an inspected dated archive; no claim of current branch or run.
- REPORTED IMPLEMENTED / REPORTED TEST: prior project update or dated repository report, not re-run.
- VALIDATED: only for an identified test/artefact, scope and conditions; distinguish engineering, simulation, hardware and participant validation.
- PENDING / BLOCKED / SUPERSEDED: state exact unmet criterion or replacement. An unavailable source is not evidence of absence.
- CONFIRMED: reserved for independent, appropriately powered/frozen empirical evaluation; no project result currently qualifies in this consolidation.

## SF-06 — Provenance
User's governing project instructions; Parent question discussion 24–25 Dec 2026; CompNeuro and AudioMaze v2 briefs (24 Dec, Library v3 before consolidation); original research-goal and mechanistic-hypothesis documents in 23 Dec CompNeuro archive; project chat history. No new task hypotheses presented as validated findings.

