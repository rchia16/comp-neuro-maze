# Cross-experiment predictions · mechanistic discrimination

**Source ID:** XP | **Reference revision:** 1.1 | **As of:** 25 December 2026 | **Status:** prospective hypotheses and proposed prediction framework; no mechanism confirmed. Retain prior negative pilots (RS). Specific numeric predictions are not yet frozen.

## XP-01 — Interpretational rule
The question is how novel sensory information can support efficient and flexible representation of space (SF), not whether the preferred mechanism wins. Evidence should identify a mechanism against realistic alternatives. A behaviour alone can be produced by multiple mechanisms; a neural correlate can be a consequence rather than a cause. Model recovery and independent validation precede human confirmation. Avoid treating automaticity as a premise. See SP for shared tasks and estimands, CN-01–CN-09 for computational comparisons, AM-01–AM-09 for behavioural rationale and NI-02–NI-05 for proposed neural measures.

## XP-02 — Competing predictions and falsification
| Mechanism or explanation | Model manifestation | Human behavioural / neural prediction (tentative) | Discriminating intervention & evidence against |
|---|---|---|---|
| Direct or cached learning (H-DIRECT) | Cheap learned mapping; familiar stimuli/action good; history-aware or invariant direct representation may generalise | Gains on trained turns may persist with lower interference; unfamiliar layouts/action mappings can dissociate cached from reusable mappings; neural changes could reflect acoustic or motor learning | Test fresh variants, cross-controller and stationary tests, history ambiguity, remapping. A strong matched direct model explaining held-out accuracy/cost/transfer weakens need for optional refinement or specialists. Do not presuppose direct learning is rigid. |
| Adaptive inference (H-INFERENCE) | B initialisation reduces costly refinement at matched error compared with iterative A; unfamiliar/uncertain inputs may benefit from optional refinement | Maintained spatial performance with reduced load cost on familiar tasks, selective cost or longer processing during changed cues; time-resolved spatial representations may emerge earlier in familiar inputs | Manipulate actual evidence reliability, geometry and compute independent of exposure; compare K restrictions, matched direct/recurrent, history-aware observer. No selective benefit of refinement or overhead outweighing benefit weakens claim. Human challenge and EEG only analogues, not iteration count. |
| Functional recruitment (H-RECRUIT) | Competent relevant pretrained modules selectively improve held-out error–cost and adaptation at matched exposure/accuracy; targeted removal impairs relevant behaviour, not merely routing | Spatial generalisation across geometry and encoding; independently localised spatial representation may become predictive of new cue judgements and transfer; no unique neural topology inferred | Relevant vs generalist, unrelated, random, matched capacity and compute, fixed routing and bypass; independent primitive competence, frozen component and relevant-vs-irrelevant ablations. No matched advantage or no selective causal impairment weakens recruitment, even if gates active. Prior Stage 3 reported no consistent advantage (RS-04). |
| Rigid strategy / motor proficiency | Cheap policy succeeds at familiar corridor, fails new geometry/control/judgement or dynamic change | Low dual-task cost but poor transfer; faster steering alone may be motor practice rather than spatial learning | Orthogonal held-out angles, original controller and geometry, independent stationarity and identical-final-audio history tasks; failure in calibrated hard tests supports this alternative, but task floors are inconclusive. |
| Flexible but effortful cognition | Maintains performance through costly inference, no reduction in resource dependence | Transfer and appropriate corrections under unrestricted load, persistent interference/effort; judgement remains accurate | Challenge strength, recall, equal accuracy and sensory evidence; demonstrate non-inferiority and preserved transfer separately, not assume automaticity. |
| Flexible and resource-efficient use | Reduced optional work at matched performance, successful novel control/judgement and preserved correction | Smaller interference with recall preserved, meaningful transfer/flexibility, potential cue combination and experience changes | Preserved absolute success; A/F and uncertainty in SP, matched controls and geometry × encoding; no claim based solely on faster movement or reported experience. |

Prediction of renewed computation is conditional, not inevitable: a genuinely generalised model may handle an unfamiliar geometry without extra work. Unexpected sound/geometry changes can alter attention, memory, motor correction or surprise independently of mechanism. Fixed-cost direct agents may change decisions without changing operation count.

## XP-03 — Cross-platform equivalence and limits

| CompNeuro | AudioMaze counterpart |
|---|---|
| Experiment 1, supervised spatial inference | Stationary auditory judgements of local geometry |
| Experiment 2, continuous control | Repeated steering practice on generated corridors and turns |
| Frozen transfer evaluation | Fresh steering sequences, original self-paced mazes and stationary tests |
| Matched maze variants | Familiar-parent FLEX0–FLEX8 assessment |
| Training cost penalty | Model-only manipulation |
| Restricted evaluation resources | Concurrent memory task during navigation |
| Restricted refinement time | Separate response-signal test on complete sound clips |
| Frozen-weight evaluation | First encounter before feedback or repeated practice |
| Adaptation with learning | Repeated encounters after standardised feedback |
| Computational re-engagement | Event-related changes in performance under load, exploration and optional EEG |

The correspondences are functional analogies. Never label people as
having 75%, 50% or 25% compute. Human learning continues during testing.
No human measure directly counts model iterations or specialist calls.

The shared resource roles R/H describe **functional** perturbations. Human memory load, response-signal delay and model operations are separate manipulations. Frozen model weights and first human encounter are not a literal equivalence; human learning continues. Actual model input modes must match presented acoustic information for auditory-specific comparisons. Abstract synthetic features are an engineering/mechanistic control only.

## XP-04 — Primary operational and secondary outcomes
SP-11 defines the planned primary maze contrast pair A (change in resource dependence) and F (change in flexibility penalty under challenge), and J secondary change-dependent resource interaction. SP-12 defines selective shortcut F_S. Their synthetic expected values are not measured. SP-07 specifies separate continuous skill/resource/angle, cross-controller and stationary outcomes. All absolute success/recall denominators and failures must remain visible. Do not treat A as consciousness, F as evidence of a spatial map, or J as confirmed computation. CN-08 explains computational re-engagement (R_C) and minimum budget (B*). AM-05, AM-07 and AM-08 explain human challenge, timing and recall.

## XP-05 — Testable bridge to neural and perceptual evidence
- History-dependent judgements with identical final observation: predicted belief depends on history rather than immediate cue alone. Match temporal/sequence cues and stimulus properties; demonstrate identifiability beyond guessing. Test held-out behaviour and time-resolved EEG/RSA, but separate representation from simple memory of preceding cue.
- Geometry vs mapping: test geometry adaptation with unchanged sound encoding, then familiar/unfamiliar layouts crossed with remapping and timbre control. Reusable spatial computation predicts geometry-related generalisation across nuisance acoustics if mapping learned; negative remapping transfer alone may reflect missing information. Compare acoustic, action and spatial representational models.
- Resource challenge × change: assess selective increase in optional operations on matched post-anchor windows, and whether targeted restrictions impair appropriate correction. Human increased interference and event-related activity may be consistent with re-engagement but not uniquely identify it. Compare matched novelty/motor correction, recall, evidence timing, sensory conditions and baseline.
- Cue combination and subjective experience: compare learned cue, localisable reference, combined and small conflicts, with matched salience/masking; assess precision and cue weighting relative to better single cue. Distal attribution or diminished reported deliberate translation can accompany learning, but self-report/cue interaction alone do not prove direct perception.
- fMRI: independent spatial localiser and cross-encoding/geometry RSA test prior spatial selectivity and post-learning content. Pre-register ROI/analysis, compare controls. BOLD/connectivity alone cannot establish necessity or metabolic savings (NI).

## XP-06 — Prediction export and preregistration gate

Identify which behavioural patterns distinguish competing mechanisms through model recovery and prospective prediction.

Export matched predictions for straight catches, mirrored 45° and 90°
turns, a held-out 60° turn, a fresh original-controller maze and a
stationary judgement. Include success, latency, heading error and
clearance with denominators. Also cover familiar-parent FLEX0,
FLEX2, FLEX7 and FLEX8 at early and late stages under R and H.
For held-out human tests, freeze predictions, candidate comparisons and
scoring code before viewing confirmation data. Separate stationary
timing predictions from navigation predictions. Report missing model
counterparts explicitly.

Plan prospective quantitative predictions per mechanism: model/config/source hash; input mode; task, held-out family/variant, exposure checkpoint, controller, budget/role; predicted success with denominators, uncertainty and spatial error/latency/clearance; predicted A/F/J/F_S where applicable; prediction direction/interval; underlying mechanism and falsifier; human load/measure and limitations; proposed neural predictor, nuisance controls, alternative explanation and held-out validation split. Document missing comparisons explicitly.
Before confirmation recover simulated generating models under planned sampling/noise (including parameter sensitivity); compare simple direct/cache/history-aware baselines; independently repeat. Set meaningful margins, sample-size rationale and multiplicity in the preregistration; freeze prediction and scoring version before confirmatory human data. Fit people and independent model seeds separately; if feasible fit individuals' learning curves then predict new stimuli/participants without leakage.

**Status:** no frozen quantitative model-to-human prediction set is available in the inspected materials. Historical sources include the CompNeuro implementation brief v3 §§12 and 14, the AudioMaze implementation brief v3 §3, Parent critical review 24 Dec; SF and NI. The original proposed mechanism table was expanded editorially into explicit alternative predictions; this is not evidence they have been tested.

