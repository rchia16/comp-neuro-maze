# Core evidence

- Tschantz A et al. (2023). Hybrid predictive coding: Inferring, fast and slow. PLOS Computational Biology. https://doi.org/10.1371/journal.pcbi.1011280 ; source https://github.com/alec-tschantz/pybrid . Adaptive iteration and amortized initialization; free-energy threshold is not metabolic energy.
- Zhang R, Pitkow X, Angelaki DE (2024). Inductive biases of neural network modularity in spatial navigation. Science Advances. https://doi.org/10.1126/sciadv.adk1256 ; data https://doi.org/10.5061/dryad.jdfn2z3j3 ; source https://github.com/ryzhang1/Inductive_bias . Belief/state, value, action modularization; no direct evidence for pretrained auditory module routing.
- Miyakoshi M et al. (2021). The AudioMaze: An EEG and motion capture study of human spatial navigation in sparse augmented reality. European Journal of Neuroscience. https://doi.org/10.1111/ejn.15131 ; demo https://eeglab.ucsd.edu/wiki/Audiomaze . Directional boundary feedback; 16 blindfolded participants; demo one participant/session.
- Shikauchi et al. (2020 online). Bayesian models of human navigation behaviour in an augmented reality audiomaze. European Journal of Neuroscience. https://doi.org/10.1111/ejn.15061 . Behavioral feedback/map model baseline.
- Massiceti D, Hicks SL, van Rheede JJ (2018). Stereosonic vision. PLOS ONE. https://doi.org/10.1371/journal.pone.0199389 . Compare echo and hum volume modulation; relevant to later auditory adapter only.
- Dodsworth C, Norman LJ, Thaler L (2020). Navigation and perception of spatial layout in virtual echo-acoustic space. Cognition. https://doi.org/10.1016/j.cognition.2020.104185 ; dataset https://doi.org/10.17632/j3t9t8dxpk.1 . Behavioral external validation.
- Martolini C et al. (2022). Effects of audio-motor training on spatial representations in long-term late blindness. Neuropsychologia. https://doi.org/10.1016/j.neuropsychologia.2022.108391 ; data https://doi.org/10.5281/zenodo.7199176 . Pre/post behavior and EEG-derived ERP measures.
- Maidenbaum S et al. (2015). Navigation using sensory substitution in real and virtual mazes. PLOS ONE. https://doi.org/10.1371/journal.pone.0126307 . Distance-based pulse encoding precedent, optional auditory bridge, not a requirement of the computational model.
- Norman LJ et al. (2021). Human click-based echolocation: Effects of blindness and age, and real-life implications in a 10-week training program. PLOS ONE. https://doi.org/10.1371/journal.pone.0252330 . Human learning/transfer benchmark.
- Collignon O et al. (2011). Functional specialization for auditory-spatial processing in the occipital cortex of congenitally blind humans. PNAS. https://doi.org/10.1073/pnas.1013928108 . Biological motivation for testing specialization, not direct architectural validation.
- Griffiths TL, Lieder F, Goodman ND (2015). Rational use of cognitive resources: Levels of analysis between the computational and the algorithmic. Topics in Cognitive Science. https://doi.org/10.1111/tops.12142 . Resource-rational framework, not physiological energy accounting.

This is a targeted starter bibliography; validate metadata against publisher records before publication. Proposed models and sound equations are hypotheses, not results of these papers.


## Original v0.3 design

The finite categorical expectation over routes and halting times,
resource penalty, specialist primitive tasks, synthetic supervision,
map integration and grid controller are original design choices. They
are not attributed as algorithms or experimental results of Tschantz
et al. or Zhang et al. The existing paper citations motivate the
comparisons; numerical reproduction remains a separate deliverable.

## Representation-first development

The [specification](CompNeuro_Representation_First_Implementation.md) is the
design source for this local synthetic pilot. See the Tschantz and Zhang
entries above and the pinned [upstream revisions](../reproduction/README.md).
Additional primary sources for the scope of later stages follow.

- Banino et al. (2018). Vector-based navigation using grid-like
  representations in artificial agents. https://doi.org/10.1038/s41586-018-0102-6
- Schaeffer, Khona and Fiete (2022). No Free Lunch from Deep Learning in
  Neuroscience. [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/66808849a9f5d8e2d00dbdc844de6333-Abstract-Conference.html)
- Derdikman et al. (2009). Fragmentation of grid cell maps in a
  multicompartment environment. https://doi.org/10.1038/nn.2396
- Amedi et al. (2007). Shape conveyed by visual-to-auditory sensory
  substitution activates the lateral occipital complex.
  https://doi.org/10.1038/nn1912

The orthogonal mappings, replay generator, supervised losses, absolute
margins and module interventions here are local design choices.
