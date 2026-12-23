# Reproduction before extension

Reproduce each published mechanism on its original dataset/task. Do not adapt either baseline to auditory spatial inference before reproduction.

## 1. Pybrid (A and B)

Upstream: https://github.com/alec-tschantz/pybrid at `e767129814afcef3499379b670eb0afd6f415717` (latest inspected revision, 2021-04-12). Paper https://doi.org/10.1371/journal.pcbi.1011280. Original scripts inspected at this commit: `scripts/predcoding.py`, `scripts/hybrid.py`. They use 2,000 MNIST training and 1,000 test examples, 20 train/100 test iterations maximum, and a 0.001 threshold. These are repository example settings, not necessarily the settings of every paper figure (e.g. paper Fig. 4 used a 0.005 threshold). Reproduce repository examples, then reconstruct exact figure settings from paper Methods before claiming numerical replication.

```bash
bash reproduction/fetch_upstream.sh pybrid
cd reproduction/upstream/pybrid
# Original requirements pin torch 1.8.0/torchvision 0.9.0 and older dependencies.
# Use a separate compatible Python 3.8 environment on a suitable host/container.
# Original requirements contain platform-specific packages; do not install blindly on Linux.
conda create -n blvmob-pybrid python=3.8
conda activate blvmob-pybrid
# Install compatible legacy PyTorch/torchvision CPU or CUDA builds from official archive.
python -m pip install numpy==1.20.1 matplotlib==3.3.4 Pillow==8.1.2 toml==0.10.2 requests==2.25.1
# Install torch==1.8.0 and torchvision==0.9.0 using the platform-appropriate official wheels.
python -m pip install -e . --no-deps
# Seed original dataset folder with torchvision (original MNIST wrapper expects files locally).
python -c 'from torchvision.datasets import MNIST; MNIST("data",train=True,download=True); MNIST("data",train=False,download=True)'
mkdir -p ../../../results/pybrid
python -m scripts.predcoding 2>&1 | tee ../../../results/pybrid/predcoding.log
python -m scripts.hybrid 2>&1 | tee ../../../results/pybrid/hybrid.log
```

Run from Bash with `set -o pipefail`, inspect errors and save `pip freeze`, platform, seeds, Git commit, command and logs. Native old binaries may be unavailable on newer ARM/CUDA machines; use a compatible x86 CPU environment or documented port; preserve original checkout. Compare original results and plot learning curves for classification accuracy, iterations at fixed threshold, accuracy with a fixed iteration budget and novelty-induced iteration change (split data experiment: `python -m scripts.split`, inspect settings first). Compare paper values with seed variance and record deviations. Do not silently tune until plots agree.

## 2. Zhang et al. (modularity precedent)

Upstream: https://github.com/ryzhang1/Inductive_bias at `7bf213ce0c2dc7b98e06cd78cb370fc7c226c971` (2024-07-22). Data https://doi.org/10.5061/dryad.jdfn2z3j3 (5.25 GB). Authors' README specifies Python 3.8.8 and PyTorch 1.10.0, tested on Windows/CUDA. Use separate environment. Review checkpoint deserialization risk; only load trusted publisher files, with isolation and no secrets. Obtain `data.zip` from Dryad and put into `data/raw/zhang/`; preserve original archive and record SHA256. Run `python preprocess_data.py --ids zhang --extract-zip` to inventory/extract (large disk space needed), then place/link its `data` folder inside upstream checkout. Authors expect `analysis`, `model`, and `data` at the checkout root. Do not commit these files to our Git repository.

```bash
bash reproduction/fetch_upstream.sh zhang
# In a separate conda environment, install the versions in the upstream README
# and Jupyter/nbconvert. Use supported CPU/CUDA versions for the machine.
cd reproduction/upstream/Inductive_bias/analysis
mkdir -p ../../../../results/zhang
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=3600 \
  --output-dir ../../../../results/zhang 'fig8_architecture.ipynb'
```

Start with the original architecture comparison notebook for Fig. 8. Inspect paths and device/checkpoint assumptions before executing; a notebook may need platform edits in a documented copy. Reproduce agent selection and learning/generalization contrasts rather than retraining all RL agents immediately. Next inspect `fig1&3_trained.ipynb` and `fig2_belief.ipynb` (latter can load author-saved results), then uncertainty/perturbation analyses. Re-run representative training only after reproducing analysis from stored checkpoints. The upstream README documents the exact notebook roles and original environment. Do not equate existing checkpoints with pretrained spatial populations in Model C: they may provide design guidance but are not target-compatible without analysis.

## Verification gates

| Gate | Output | Initial status |
|---|---|---|
| A/B acquisition | checkout SHA, environment, source dataset hash | SHA verified via GitHub, execution pending network |
| A/B example | logs, cost/accuracy curves, config | Pending |
| A/B figure | paper-matched settings, uncertainty and deviations | Pending |
| Zhang acquisition | checkout SHA, Dryad data checksum, inventory | SHA verified, dataset download pending |
| Zhang analysis | notebook output; original vs reproduced curves | Pending |
| Common synthetic benchmark | modality-neutral observations/targets + analytic inverse check | Implemented, see local verification |
| Spatial A/B/C (abstract observation benchmark) | matched controls, shared observations and cost traces | Original implementation; engineering tests passed |


## v0.3 status

Original numerical reproduction remains blocked. A new fetch attempt
for Pybrid failed with `Could not resolve host: github.com`. No source
archive or MNIST/Dryad files were obtained in this session. The new
original spatial implementations were verified independently with
synthetic tests, including a gradient check against autograd and executed
MAC checks. These do not reproduce original publication figures.
