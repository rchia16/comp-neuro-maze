# 02 · CompNeuro | What does a learner gain from prior spatial knowledge?

**CN · Research design · Revision 1.1 · 25 December 2026**  
**Status — REQUESTED DESIGN.** Candidate comparisons are PROPOSED. This revision changes the scope of the document only. Experiment identifiers and historical results are unchanged.

## CN-00 — Scientific aim

**When does reusing a spatial computation help a learner interpret a new sensory signal more accurately, at lower cost or in a new setting?**

Consider a learner that steers through a doorway. It might associate a sound with a turn, estimate the location of the opening from successive sounds, or use an existing ability to update boundary locations during movement. All three could produce the same trajectory. The scientific opportunity is to change what the learner must do with the information and intervene on the computation it can use.

CompNeuro asks which mechanisms suffice under controlled conditions. AudioMaze asks whether their distinguishing predictions hold in people. Several mechanisms may operate together (SF-01–SF-04, XP-01).

## CN-01 — Competing explanations

| Account | What the learner can do | Comparison that matters |
|---|---|---|
| Direct learning | Learn a spatial estimate or action from the current signal, a remembered sequence or a cached response. | Can a strong recurrent or cached learner match transfer and cost? Direct learning can generalise. |
| Adaptive inference | Iteratively correct an estimate (A), or learn a good starting estimate and refine it when useful (B). | Does restricting refinement selectively impair uncertain decisions after accounting for the cost of deciding when to stop? |
| Specialised recruitment | Draw on previously learned spatial computations when they are useful (C). | Does a relevant component confer an advantage over equally trained alternatives, and does removing it selectively impair the behaviour it should support? |

A proposed history-aware Bayesian observer estimates what the available evidence can support under stated assumptions. It helps distinguish insufficient information from poor learning. Its prior knowledge must be explicit (SF-02, XP-02).

## CN-02 — Experiment 1 | Can the signal support accurate spatial estimates?

The supervised experiment isolates interpretation from action selection. Learners receive sequences of mixed boundary signals, channel availability and noisy self-motion. The historical nine inputs are numerical features. They establish an abstract estimation problem and cannot establish auditory learning (DL-02, RS-02).

The target is the distance to surrounding boundaries. Spatial error, uncertainty and computational cost can therefore be evaluated separately. A learner may estimate distances well by inverting a local mapping. Stronger evidence for spatial updating comes from cases where the same current observation requires different answers after different movements.

## CN-03 — Why test a representation before testing navigation?

The legacy navigation pilot failed to recover the generating models. A later pilot reportedly found that history was informative and the specialists could perform their own tasks, yet found **no consistent specialist advantage** (RS-03–RS-04, DL-05). These are separate pilot reports. Neither establishes a mechanism ranking.

The next comparison asks whether a competent component contributes when its particular computation is useful. For example, compare approaches that require updating a boundary through rotation with matched approaches solvable from the final observation. Compare the effect of disabling the relevant component across both conditions and against disabling an unrelated component. A general deterioration could reflect lost capacity. A selective impairment would support functional use. A matched direct learner achieving the same results would still challenge the need for specialisation.

## CN-04 — Experiment 2 | What does a learner acquire from acting?

Continuous steering makes each decision change the next sound. Turns require the learner to update its relation to the boundaries as it moves. The proposed auditory comparison uses only stereo evidence available by decision time, or features derived causally from it, with matched movement feedback. The agent controls steering. True position and future geometry remain unavailable to the policy (SP-01–SP-04, RS-05).

The main learning objective rewards successful navigation and accounts for computation. It supplies no target map, preferred strategy or reward for using a specialist. This distinction from Experiment 1 makes it meaningful to ask whether spatial information learned for steering can support an unfamiliar action or a stationary judgement. Even successful transfer leaves open how that information is represented.

## CN-05 — What makes learning efficient?

Resource pressure during learning changes which strategy is worth acquiring. Restricting computation during assessment tests what the acquired strategy still needs. Crossing these manipulations separates their effects. Memory access, sensory reliability and decision time are separate influences (SF-03, XP-03).

## CN-06 — What makes the comparison fair?

Learners need comparable evidence, supervision, exposure and opportunities to learn. Capacity and execution cost warrant separate matched comparisons. Relevant pretraining is compared with generalist, unrelated and random components, fixed routing and bypass. Frozen components isolate prior knowledge from subsequent adaptation. A budget that prevents a model from making even one decision cannot diagnose reliance on optional computation.

## CN-07 — What transfers?

With learning frozen, fresh turns test generalisation within steering. Original mazes test a different controller. Stationary judgements remove steering altogether. Equivalent practice with unfamiliar controls on unrelated examples limits the contribution of interface learning. Changes to a remembered route test flexibility only when the original route was available and remembered. First responses, later adaptation and delayed retention answer different questions (SP-04–SP-05, SP-09).

## CN-08 — What would count as a saving?

Compare the work needed to reach a common performance criterion (B*) with the extra work actually used after a change relative to an unchanged route (R_C). Extra work is informative if restricting it impairs appropriate correction. A fixed-cost learner can also change its response. Include preprocessing, pretraining, adaptation, inference and failed attempts so that early failure cannot appear efficient. These costs describe computation, with no direct conversion to biological energy (SF-03, XP-04).

## CN-09 — When would a mechanism be identifiable?

A useful spatial estimate should predict judgements or actions across unfamiliar conditions. Decoding it from an internal state establishes availability. Selectively disrupting its use tests contribution. Before scaling, simulated observations must distinguish candidate mechanisms and recover relevant parameters under plausible noise on independent data. If several accounts remain indistinguishable, the result is unresolved (RM-02–RM-03).

## CN-10 — Relationship to the wider programme

The output for AudioMaze is a prospective prediction about **which changes should impair performance, when and under what constraints**. XP-02–XP-06 owns the predictions. SP owns shared tasks and scoring. RS owns evidence of execution. Architecture choices, numerical budgets and which auditory features preserve comparable evidence remain open (DL-10).

This overview succeeds the scientific narrative in CompNeuro_Experiment_Instructions.md revision 1.0. That brief preserves historical architecture and engineering detail. Sections cited from older work retain their original revision.
