# CompNeuro Maze

## Doorway spatial updating

[Shared AudioMaze synthetic pilot](docs/shared_order.md) found [unresolved strategy recovery](docs/shared_order_results.md) with matched movement order.

[GRU response comparison and matched controls](docs/doorway_gru.md) remain unresolved within range.

[Paired strategy recovery](docs/doorway_paired.md) passes Gate 4. Gate 3 still requires revision.


Run `python run_doorway.py --out results/dsu_dev` in the environment below.
See [methods and progression gates](docs/doorway_v0.1.md). Original result: REVISE.

## Sensory correction development pilot

Can repeated updates improve a spatial estimate beyond a single correction
of a recurrent learner's estimate? The
[v0.1 brief and methods](docs/correction_v0.1.md) cover paired abstract
square replays. The [pilot](docs/correction_v0.1.md#development-evidence)
found similar position errors at comparable cost and large errors on
misleading cues. Revise before scaling. No auditory or human result follows.

From the checkout root use the comp-neuro Conda environment
([tested packages](config/tested-cpu.txt)). For a fresh Python 3.10+
environment install `python -m pip install -e ".[test,model]"`.
Use a new output path each time.

```powershell
conda activate comp-neuro
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m pytest -q
python run_correction.py --out results/mechanistic_correction_v01
```

The [pilot settings](config/correction_v01.json) produce a manifest,
per-seed windows, weights, training costs and paired CSV reports under
the chosen directory. This is a development run. Confirmation remains blocked.

## Earlier work

- [Representation](docs/representation.md) and
  [targeted diagnostics](docs/mechanistic_validation.md)
- [Steering](docs/steering.md), [recovery](docs/recovery.md) and
  [legacy navigation](docs/pilot.md)
- [Experiment 1 and historical commands](docs/historical_readme.md)
  and [upstream reproduction](reproduction/README.md)

For shared v2 methods, SP revision 1.1 supersedes the direction to use §8
of the [older brief](docs/CompNeuro_Experiment_Instructions.md).
Follow [repository guidance](AGENTS.md) and preserve historical outputs.
