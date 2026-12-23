# Dataset priorities and preprocessing

Reproduce existing mechanisms first, then use synthetic observations paired with ground-truth spatial states to isolate the effects of inference and modularity. Auditory and EEG data are later evidence, not necessary training inputs for Models A/B/C. No single dataset is required to match the proposed human experiment.

| Priority | Resource | Intended use | Limit |
|---|---|---|---|
| 1 | Pybrid original MNIST and code | Reproduce standard and hybrid inference, accuracy, iteration count and novelty effects | Not navigation; use original published task first |
| 1 | Zhang et al. Dryad and code | Reproduce modular belief/state, value and action architecture; checkpoints and learning curves | 5.25 GB; original RL task, not Model C |
| 1 | Generated synthetic spatial benchmark (v2) | Matched abstract observations and known geometry; isolate inference, then develop map and navigation tasks | Not measured human sensory or neural data; current version is replay only |
| 2 | AudioMaze demo / Shikauchi map models | Process trajectory/event data and benchmark map versus reactive learning when sufficient data available | One public participant/session, different feedback interface |
| 2 | Dodsworth et al. dataset | External spatial layout/navigation behavior checks | Summary workbook, not raw trajectories |
| 3 | Stereosonic vision | Later mapping-to-behavior comparison | Author-reported archive, schema/access pending |
| 3 | Martolini et al. | Later pre/post spatial behavior/EEG-derived measure bridge | ERP summary amplitudes, not raw EEG; small cohort |
| 3 | Norman et al. | Later human training/transfer constraints | Different training dose and mapping |
| 4 | HUTUBS | Optional auditory rendering | Not necessary for the computational mechanism |

The first two published baselines use their original data and environments (see `reproduction/README.md`), not the synthetic maze observations. Synthetic data can be extended with independent pretraining tasks and held-out geometry families for testing transferable computations. Avoid deriving apparent ground truth from noisy human performance, or using human EEG as a direct target for model units.

Exact landing URLs/DOIs and download methods: `config/sources.json`. Pybrid MNIST acquisition is documented separately in the reproduction guide. Code links/revisions: `reproduction/README.md`. `download_data.py` supports API-based retrieval for the two small later human records; the Mendeley public API schema and archive URLs must still be tested online. For manual records, download from the linked landing page into `data/raw/<id>/` with licenses and metadata. Large datasets are opt-in. No guessed file names or claim of full AudioMaze access. The preprocessor safely unpacks ZIP files (with `--extract-zip`) to a derived directory, exports workbook sheets with row/column structure intact (including header rows), preserves delimited files and metadata, and can index EEGLAB events with MNE; it does not guess participant IDs, conditions, maze types, EEG channel types or scientific variable definitions. It refuses unsafe archive paths and records checksums. Inspect output inventories before writing dataset-specific adapters. Full motion-correction code and raw event definitions need to be reviewed with the lab. Never blindly treat all channels as EEG.

## Target schema for adapted empirical datasets (after review)

- Raw source hash, dataset ID/version, person/visit/trial, parent maze/layout, feedback protocol and units.
- Pose, heading, timestamps, audio events (where supplied), actions, outcome, trial duration, collision markers; missing fields explicitly unavailable, never fabricated.
- For EEG preserve channel types, montage, coordinate frame, sampling rate and synchronized timestamps. Verify sample/seconds units and marker alignment before motion correction or ICA; retain raw originals. Pre/post and trial index must not be inferred from file order without a documented codebook.
- Fit independent datasets separately. Aggregate outcomes are used for posterior predictive checks, not pseudo-trial reconstruction. No subject leakage across splits. No downloading restricted assets into a public repository.
