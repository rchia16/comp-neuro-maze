I think there is a genuinely interesting scientific question at the centre of what you're doing. However, I think **we have been approaching it from the wrong direction computationally.** I include myself in that criticism, given how we have developed the repository so far.

We have been asking whether a particular computational architecture provides an advantage during learning. Your underlying neuroscience question is considerably more interesting:

> **How does the brain transform information that initially requires deliberate cognitive interpretation into information that can be used rapidly, efficiently and seemingly automatically?**

And, specifically for your research:

> Does learning to navigate through an unfamiliar sensory representation involve the gradual recruitment of existing spatial computations, or the development of an entirely new computational solution?

There is a substantial literature that could inform this, including Claudia Clopath's work.

## 1. How have other computational neuroscientists approached this?

### Claudia Clopath — Identifying mechanisms of plasticity

Two papers are particularly instructive.

**[Clopath et al. (2014) — A cerebellar learning model of vestibulo-ocular reflex adaptation](https://pubmed.ncbi.nlm.nih.gov/24849355/)**

They investigated how different sites of synaptic plasticity contribute to motor adaptation.

A relatively simple computational model reproduced normal behavioural learning. However, it failed to explain the behaviour of genetically modified mice and associated electrophysiological observations. A more detailed model could account for those additional findings.

The methodological lesson is important for your project.

Two mechanisms might explain normal learning equally well. Their differences become apparent when the underlying system is perturbed.

**[Poort, Wilmes, Clopath et al. (2022) — Learning and attention increase visual response selectivity through distinct mechanisms](https://pubmed.ncbi.nlm.nih.gov/34906356/)**

This is particularly relevant to your thinking.

The researchers combined:

- Behavioural training in mice.
- Longitudinal neuronal imaging.
- Manipulation of attention.
- Computational circuit modelling.

Both attention and learning increased sensory selectivity. However, the computational modelling implicated different underlying mechanisms. Changes associated with attention were better explained by top-down inputs, whereas learning-related changes were better explained by reorganisation of local functional connectivity.

**This suggests a very interesting alternative hypothesis for your project.**

Perhaps sensory substitution initially requires substantial top-down cognitive involvement. Through practice, plasticity changes the underlying sensory and spatial representations, reducing their dependence on top-down assistance.

That is a different mechanism from dynamically routing information to pretrained modules.

---

### Murray and Escola (2020) — Transfer of computational responsibility

**[Remembrance of things practiced with fast and slow learning in cortical and subcortical pathways](https://www.nature.com/articles/s41467-020-19788-5)**

This is probably the computational paper I would recommend reading first for your particular question.

They developed a model involving cortical, thalamic and striatal learning mechanisms operating over different timescales.

The proposed mechanism involves:

- Rapid initial acquisition through cortical learning.
- Slower learning in subcortical pathways.
- Gradual transfer of behavioural control.
- Greater protection of extensively practised behaviours against subsequent interference.

The interesting aspect is that substantial internal learning can occur even when observable behavioural performance has already stabilised.

This is something our existing models have largely overlooked.

**A participant might become competent at navigating your maze long before the task becomes automatic.**

Those are potentially two separate learning processes.

---

### Haith and Krakauer (2018) — Caching intermediate computations

**[The multiple effects of practice: skill, habit and reduced cognitive load](https://pmc.ncbi.nlm.nih.gov/articles/PMC6443249/)**

This is perhaps the most important conceptual paper for your experimental design.

They distinguish several consequences of practice:

| Phenomenon | Observable change |
|---|---|
| Skill | Improved speed or accuracy |
| Automaticity in the sense of efficiency | Reduced cognitive demands |
| Habit | Reduced flexibility or persistence of familiar responses |

They propose that storing the results of intermediate computations could explain why these phenomena sometimes develop together and sometimes independently.

Consider your auditory navigation task.

A novice might effectively perform the following computations:

```text
Auditory signal
       ↓
Interpret signal characteristics
       ↓
Estimate distance from boundary
       ↓
Determine spatial position
       ↓
Decide where to move
       ↓
Execute movement
```

With practice, several different transformations could occur.

| What becomes learned | Expected consequence |
|---|---|
| Sound → distance | Faster sensory interpretation |
| Sound → spatial representation | Flexible navigation in unfamiliar environments |
| Sound → movement | Efficient but potentially inflexible responses |
| Familiar location → movement | Memorisation of a particular route |

All four could produce improved maze completion times.

They imply considerably different underlying learning mechanisms.

This distinction is central to your research.

---

### Hardwick et al. (2019) — Revealing hidden automatic responses

**[Time-dependent competition between goal-directed and habitual response preparation](https://pubmed.ncbi.nlm.nih.gov/31570762/)**

This is an excellent example of combining behavioural experimentation with computational modelling.

Participants learned stimulus-response associations. The researchers subsequently manipulated the time available to prepare a response.

They found evidence that familiar responses could be prepared automatically and then replaced by a goal-directed response when sufficient time was available.

Consequently, someone could possess a strong habitual response without ordinarily expressing it.

Their computational model explained the time-dependent competition between these processes.

This has profound implications for your maze experiment.

Suppose participants encounter an unexpected wall after learning a route. They might successfully avoid it because deliberate processing intervenes before they move.

If you only measure whether they successfully avoided the wall, you could completely miss the initial automatic response.

You might instead measure:

- Initial movement direction.
- Movement initiation latency.
- First corrective movement.
- Time to correction.
- Trajectory curvature.
- Performance under restricted preparation time.

The dynamics of the error could be more informative than eventual success.

---

### Tenison, Fincham and Anderson (2016) — Modelling changes in cognitive processing

**[Phases of learning: How skill acquisition impacts cognitive processing](https://pubmed.ncbi.nlm.nih.gov/27018936/)**

This study combined behavioural learning, fMRI, hidden semi-Markov modelling and an ACT-R cognitive model.

Participants repeatedly solved mathematical problems. The researchers identified changes in the underlying stages of processing as participants progressed from performing calculations to retrieving previously learned solutions.

An important finding was that apparently gradual improvements in performance could conceal discrete changes in the cognitive operations being performed.

This offers another possibility for your research.

Perhaps participants transition between qualitatively different strategies as they learn to navigate. Averaging completion times across trials could obscure those transitions.

## 2. There is already relevant work in sensory augmentation

Two papers deserve particular attention given your experimental motivation.

### [Shikauchi et al. — Bayesian models of human navigation behaviour in an augmented reality audiomaze](https://onlinelibrary.wiley.com/doi/10.1111/ejn.15061)

This is directly related to the AudioMaze research already referenced in your repository.

They compared three computational explanations of human navigation:

- Feedback-based navigation without map learning.
- Map learning restricted to the current trial.
- Map learning accumulated across trials.

They evaluated how accurately these models explained human step sizes and turning angles. Map-learning models improved step-size predictions, while the advantage for turning-angle predictions appeared on the third trial.

This is a useful precedent because the models were evaluated against **actual human behavioural measurements**.

Your research could extend that question from whether a spatial representation develops to how the computational demands of constructing and using it change with practice.

### [Witzel et al. — Can perception be extended to a “feel of north”? Tests of automaticity with the NaviEar](https://journals.sagepub.com/doi/10.1177/10597123221130235)

I strongly recommend this paper as well.

They investigated whether training with an auditory device conveying directional information produced automatic processing.

Participants improved with training. However, evidence for automaticity from interference, signal rotation and distortion-detection tests was weak and inconsistent.

This is an especially valuable negative finding for your project.

It demonstrates why improved proficiency with sensory augmentation cannot, by itself, establish perceptual integration or automaticity.

## 3. What I think we have been getting wrong

### We have been conflating three distinct scientific questions

| Question | What would constitute evidence? |
|---|---|
| Can an artificial system learn auditory navigation? | Successful learning and generalisation |
| Does an existing spatial computation facilitate learning? | Controlled transfer and causal intervention |
| Does human learning transition from controlled to automatic processing? | Changes in behavioural and neural dependence on cognitive control |

Our repository has made progress on the first two computational questions.

The third question is the one that appears to interest you most, and we have barely addressed it experimentally.

### We have assumed that automaticity means reduced computation

This is probably our biggest conceptual mistake.

A computation becoming automatic does not necessarily imply that the brain performs fewer operations.

It could involve:

- Reduced dependence on working memory.
- Reduced attentional requirements.
- Parallel processing.
- Faster retrieval of learned associations.
- Changes in synaptic connectivity.
- Redistribution of processing across neural systems.
- Reduced dependence on executive control.

A specialised neural population could even become **more active** while the task becomes less cognitively demanding.

Our computational cost measurements remain useful engineering measures. They cannot independently establish cognitive automaticity.

The broader literature also questions whether efficiency, speed, unconsciousness and involuntary processing should be treated as a single property. See [Moors and De Houwer (2006)](https://pubmed.ncbi.nlm.nih.gov/16536645/).

### We have treated Model C as though it were the biological hypothesis

Model C currently assumes that:

- Spatial specialists already exist.
- They remain frozen during learning.
- A learned interface translates novel information into their required inputs.
- A router determines whether to recruit them.
- Recruitment should provide some measurable computational advantage.

Those are five separate assumptions.

Failure of that architecture does not establish that biological recruitment is absent.

In fact, our recent finding that the learned interface increased specialist boundary error from approximately **0.30 m to 1.59 m** indicates that we have not yet established a competent end-to-end implementation of that hypothesis.

The biological process might involve substantial plasticity within the existing spatial populations themselves.

### We have been asking which model performs best

A computational neuroscience model can be scientifically valuable even when it performs considerably worse than an engineering alternative.

Suppose three models predict the following:

| Model | Navigation accuracy | Predicts human error patterns | Predicts human learning dynamics |
|---|---:|---|---|
| Direct neural network | 98% | Poorly | Poorly |
| Predictive coding | 91% | Moderately | Moderately |
| Plasticity-based model | 85% | Well | Well |

*Illustrative values only.*

If humans achieve approximately 85% accuracy and make the errors predicted by the third model, that model may offer the strongest neuroscientific explanation.

A model's explanatory value comes from its ability to account for observations that competing explanations cannot readily accommodate.

## 4. How I would reconceptualise your research

I would retain the original motivation but change the central research question to:

> **Through what learning mechanisms does a novel sensory encoding become capable of supporting spatial behaviour with progressively reduced dependence on cognitive control, while retaining flexibility in unfamiliar environments?**

I would then investigate four competing mechanisms.

| Hypothesis | Proposed mechanism | Distinguishing prediction |
|---|---|---|
| **H1 — Associative learning** | Familiar sensory inputs become associated with responses | Strong familiar performance, limited transfer |
| **H2 — Amortised inference** | Practice produces increasingly accurate initial spatial estimates | Rapid familiar inference, renewed refinement following unexpected changes |
| **H3 — Representational plasticity** | Existing spatial computations become progressively sensitive to the novel encoding | Transfer across unfamiliar geometries and different sensory encodings |
| **H4 — Transfer of control** | Learning gradually reduces reliance on an initially necessary cognitive process | Increasing resistance to cognitive interference despite continued learning |

These mechanisms could coexist.

The important change is that each hypothesis predicts a different **pattern of learning and perturbation responses**, beyond final performance.

## 5. What a Clopath-inspired model might look like

I would seriously consider a model with two learning mechanisms operating over different timescales.

```text
                  Novel sensory input
                          │
             ┌────────────┴────────────┐
             ▼                         ▼
    Controlled processing       Spatial processing
    ─────────────────────       ──────────────────
    Rapid learning              Slower plasticity
    Working memory              Existing computations
    Flexible interpretation     Learned sensory access
             │                         │
             └────────────┬────────────┘
                          ▼
                Spatial representation
                          │
                          ▼
                 Behavioural response
```

Initially, the controlled pathway could help establish the correct interpretation of the novel sensory signals.

Activity within that pathway could provide a teaching signal that modifies the connections to spatial representations.

As learning progresses, the spatial pathway could become increasingly capable of interpreting the sensory information independently.

Crucially, we would avoid prescribing when this transition must occur. It would have to emerge from the learning dynamics.

The central computational experiment would then involve perturbing each pathway at different points during acquisition.

| Intervention | Early training prediction | Late training prediction |
|---|---|---|
| Disrupt controlled processing | Large impairment | Reduced impairment |
| Disrupt learned spatial pathway | Smaller impairment | Greater impairment |
| Introduce unfamiliar geometry | Difficult | Preserved performance if representation generalises |
| Change sensory mapping | Requires deliberate interpretation | Temporary return of controlled processing |
| Restore original mapping | Limited benefit initially | Rapid recovery if prior learning is retained |

These are prospective predictions of the proposed mechanism. They should be compared against alternative models capable of producing the same baseline learning curve.

The most informative result would be a changing relationship between training and susceptibility to intervention.

## 6. How this connects to your human experiments

I think your behavioural experiment should become the foundation of the computational investigation.

There is already a strong precedent in [Poldrack et al. (2005), The neural correlates of motor skill automaticity](https://pubmed.ncbi.nlm.nih.gov/15930384/), which combined longitudinal training, single-task and dual-task conditions, and fMRI to investigate changes in processing demands.

For your research, I would separate five experimental measurements.

| Construct | Behavioural measurement |
|---|---|
| Proficiency | Completion time, distance, collisions |
| Cognitive dependence | Dual-task interference, including secondary-task performance |
| Spatial representation | Pointing to remembered positions, unseen boundary prediction |
| Flexibility | Novel geometry, detours, unexpected changes |
| Involuntary processing | Interference from misleading or task-irrelevant auditory spatial cues |

I am particularly interested in the last one.

Imagine that after substantial training, participants are instructed to ignore the auditory feedback. On some trials, the feedback provides deliberately misleading spatial information.

If participants systematically deviate in the direction predicted by that information, despite instructions to ignore it, that would provide evidence of involuntary influence.

It would still require controls for attention, response bias and strategic use, but it investigates a property of automaticity that completion times alone cannot address.

### An especially interesting potential dissociation

With practice, you might observe two apparently opposing effects:

- **Less interference from a secondary cognitive task on auditory navigation.**
- **More interference from irrelevant auditory spatial signals on another task.**

The first would support reduced cognitive dependence.

The second would support increasingly involuntary processing.

Observing both would be considerably more informative than simply observing faster navigation.

## 7. Where EEG and fMRI become useful

This is where your computational models could contribute substantially more explanatory evidence.

Each model could generate trial-specific predictions about:

- Spatial uncertainty.
- Sensory prediction error.
- Dependence on controlled processing.
- Spatial representation similarity.
- Expected correction following unexpected observations.
- Competition between familiar and newly required responses.

Those predictions could then be compared with behavioural and neural measurements collected during learning.

| Computational prediction | Potential experimental measurement |
|---|---|
| Earlier availability of spatial information | Time-resolved EEG decoding |
| Reduced dependence on executive processing | Training-dependent dual-task effects and task-related neural activity |
| Increasing modality-independent spatial representation | Cross-encoding EEG/fMRI decoding or representational similarity |
| Temporary return of controlled inference | Neural and behavioural responses to unexpected changes |
| Persistent automatic interpretation | Neural processing and behavioural interference from irrelevant learned cues |

These associations would need independent validation. Reduced frontal activity, for example, would have several plausible explanations.

The stronger approach would be to fit models to behavioural data and then test whether their internal variables predict **independent neural measurements that were not used to fit them**.

That is where computational modelling becomes particularly powerful.

## 8. What I would do next with the repository

I would pause further architectural optimisation for now.

The existing work is useful. It has already established several things that constrain the next scientific investigation:

- Spatial history can be experimentally isolated.
- Analytical odometry can conceal differences between learning mechanisms.
- Sensory evidence needs an effective connection to spatial belief updating.
- Pretrained competence can be destroyed by an unsuitable interface.
- Better task performance does not establish mechanistic identification.

I would next work through the following sequence.

1. **Define the behavioural phenomenon precisely.** Decide which properties of automaticity you intend to explain.
2. **Identify empirical learning signatures.** Use existing human data where available and specify the measurements required from future experiments.
3. **Develop minimal competing computational models.** Include retrieval, amortised inference, plasticity and transfer of control.
4. **Determine whether the proposed behavioural experiments distinguish them.** Perform model recovery before collecting expensive neural data.
5. **Fit the models to human learning trajectories.** Include individual differences and trial-level errors.
6. **Generate independent neural predictions.** Use EEG and fMRI to constrain competing explanations.

[Wilson and Collins (2019), Ten simple rules for the computational modeling of behavioral data](https://elifesciences.org/articles/49547), is an excellent methodological starting point for this approach.

---

## My overall assessment

I think you have been trying to establish a computational advantage for an architecture when your deeper interest is in understanding **a change in the organisation of information processing during learning**.

Those are different research objectives.

The most compelling contribution of your research might ultimately be demonstrating that a novel auditory representation becomes spatially useful through changes in where, when and how it is processed, and establishing which of those changes account for reduced cognitive dependence.

That would remain scientifically valuable even if the total computational cost stayed constant, even if Model C never outperformed Model B, and even if different individuals developed different solutions.

**The question I would prioritise now is what becomes unnecessary with practice, what becomes newly available, and what remains essential when the environment changes.**

That is a question computational neuroscience, behavioural experimentation and neuroimaging can genuinely help answer together.
