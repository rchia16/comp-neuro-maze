# Research decision log · chronological rationale

**Source ID:** DL | **Reference revision:** 1.1 | **As of:** 25 December 2026 | **Status:** retrospective record from available project chats, briefs and dated snapshot. Dates are approximate where chat excerpts are incomplete. "Requested" is not "implemented". Add new records rather than silently rewriting history.

## DL-01 — Original question and mechanisms (13–15 Dec 2026)
The project began from interest in novel sensory information becoming useful as spatial perception rather than requiring deliberate interpretation. Hybrid predictive coding/amortised inference and distal attribution were suggested as testable possibilities, not established mechanisms. User's research ambition emphasised efficient, flexible perception and reuse of existing spatial computations. Parallel computational and human auditory maze work was agreed. Direct learning, iterative PC, hybrid and adaptive specialist recruitment became competing models. Evidence source: early project chats (13–15 Dec), original repository research-goal docs. Status: scientific motivation; current question refined in DL-08.

## DL-02 — Mechanism-first abstract observations (mid Dec)
Controlled synthetic spatial features were chosen over raw audio to isolate inference and recruitment (rather than confounding model comparison with acoustics). Benchmark uses known range transform/mixture, channel masks and motion; original L/M/W/S/U teacher replays preserved with variable widths and doorway profiles. Matching exposure and information, inverse check, independent primitive tasks and capacity/generalist/unrelated/random controls were specified. Audio later makes a distinct human bridge. Consequence: abstract performance cannot demonstrate hearing spatial geometry. Source: snapshot docs/research_goal.md, verification.md, implementation.md; 15 Dec chat.

## DL-03 — Navigation prototype and research execution (19 Dec)
Computational modelling progressed to shared map and grid navigation prototype. Local tests and limited smoke comparisons were reported. User requested unattended CETUS pipeline to run while behaviour piloting proceeds. Decision: first establish small end-to-end feasibility, independent validation and scientific gates, then publish/submit to scheduler. Software pipeline success does not equal mechanism recovery. Sources: engineer and assistant chats, snapshot verification/pilot/runbook. Status: historical, full campaign remains gated (RS).

## DL-04 — Origin of Experiment 2 (by 23 Dec)
User challenged whether supervised efficient spatial inference is equivalent to learning automatic and flexible behaviour. Experiment 1 estimates spatial variables from labelled data and tests accuracy–cost trade-offs. Experiment 2 arose to test actual goal-directed actions learned through experience, resource dependence across training, and unexpected environmental changes. User instructed retaining Experiment 1 and implementing Experiment 2, aligning flexibility probes with AudioMaze. Earlier legacy Experiment 2 used abstract distance inputs/discrete action; do not conflate with later continuous v2 design. Sources: 23 Dec project chat concerning experiment origin and objectives; CompNeuro v2 brief; snapshot docs/pilot.md. Status: Experiment 1 retained, legacy engineering pilot reported; no confirmed automaticity or flexible recruitment.

## DL-05 — Failure of legacy mechanism recovery and controlled revision (23–24 Dec)
The legacy navigation pilot completed but could not identify its generating model (0/12 uniquely correct held-out cases; floor/ceiling cells, sparse opportunities). The representation-first Stages 0–3 pilot was added to establish history dependence, standalone specialist competence, novel sensory learning and selective functional contribution before large-scale navigation. Reported no consistent specialist advantage. Recommendation: revise before scaling; use tighter controlled validation and preserve existing results. See RS for provenance and numbers. Sources: snapshot pilot dated 23 Dec; CompNeuro project chat reporting later stages/gates; exact latest code not available here. Status: not confirmatory, CETUS locked.

## DL-06 — Continuous navigation and transfer (24 Dec)
User questioned adequacy of discrete up/down/left/right controls and whether straight corridor training would transfer to turns. Requested continuous training with turns, keeping the old mazes for transfer and flexibility. Common training: automatic forward motion + signed yaw rate, curved and defined turns, new sequences. Proposed pacing comparator with held-forward key; preserve original maze controls for assessment. Retain FLEX IDs for familiar-parent changes, novel-family transfer and stationary judgements separately. Purpose: distinguish steering-specific policy from reusable spatial information and examine time-sensitive resource/dual-task effects. Separate geometry manipulation from sound remapping. Source: Parent chat and aligned CompNeuro/AudioMaze Library v3 briefs dated 24 Dec. Status: requested v2 design, hardware/audio parity and implementation not established.

## DL-07 — Behavioural and neural trajectory (ongoing, Dec)
Pilot familiarisation/screening revised after feedback of excessive intensity. Remove personal depth calibration, keep configurable study settings, use fixed gain/immutable speech, preserve optional EEG/clock markers and continuous logs. Longitudinal behavioural validation with pre/post EEG, retention, new geometry and future fMRI remains proposed. Dose evolved from earlier 3-week proposal to four-week v2 training with week-4 late assessment, optional retention at week 5; the earlier AM brief held the provisional schedule at that time (see DL-11). Optional TMS investigation was discussed but not adopted (NI). Sources: AudioMaze chat/release reports, project instructions, 15 and 19 Dec chats, latest AM v2 brief. Status: legacy releases reported; participant and device validation separate.

## DL-08 — Refine central question (24–25 Dec)
User challenged including "automatic" in the central question because it presupposes the hypothesis rather than allowing more efficient cognitive processing. Latest Parent response proposed "How does the brain learn to use novel sensory information efficiently and flexibly to represent space?" Adopt as working question in SF, not as final approved manuscript wording. Operational automaticity remains an outcome A, not an assumption; perceptual integration and recruitment are independently testable. Prior wording remains in historical briefs. Consequence: no need to change the shared scoring estimands just to refine the scientific question. Source: Parent conversation on final sharp question, 24–25 Dec. Status: latest working framing, owner to confirm final wording.

## DL-09 — Source-set consolidation (25 Dec)
Requested to make ChatGPT instructions refer to current sources, avoid duplication and distinguish statuses. Existing Library CN and AM v3 documents share exact methods block, manifest and measures. Move these to SP without changing protocol semantics; maintain original file names/identities; model-only and human-only details remain in their respective specifications. Move mechanistic mapping to XP, statuses and historical numbers to RS. Reference sections use stable IDs. No code modifications, campaign launch or study enrolment implied. This is a governance/editorial change, not new scientific validation.

## DL-10 — Deferred or unresolved decisions
- Exact confirmatory task, identifiability/recovery threshold, architecture and specialist bank selection; no winner selected.
- Actual matched audio interface or causal feature extractor; exact scanner mapping, preview and training speed; pilot and lock.
- Optional randomised pacing arm, whether to enable a timbre-only or sound-exposure comparison, trial counts, sample/seed justification, dose, margins and feasible challenge.
- Neural primary endpoints, cohorts, opt-in EEG schedule, fMRI access/parameters and causal perturbation feasibility.
- Open-space/grid-like representation extension and eventual wearable spatial sensing are downstream, not v2 deliverables.
Record each resolution with date, owner, rationale, alternatives, affected source IDs, verification evidence and superseded requirement.


## DL-11 — Separate scientific designs from engineering briefs (25 Dec 2026)

The project owner requested stable accounts of the aims and approach while software and study settings evolve. This supersedes the document roles in DL-09. Keeping mutable coding instructions in the scientific sources risked treating provisional settings as settled design decisions.

SF-05 and the saved project instructions now assign CN and AM to the numbered 02 and 03 research designs, revision 1.1. Earlier unnumbered briefs retain their own revision-specific sections. AM-03 explains the longitudinal comparison. SP-04, SP-05 and SP-10 specify shared assessment stages. The earlier week 5 proposal remains provisional. Platform-specific coding tasks belong in separate engineering briefs.

This editorial decision affects RM-04, NI-02, XP-01, XP-04, RS-05, RS-06 and SP authority guidance. It leaves protocol v2.0, experiment identifiers, predictions and evidence status unchanged.
