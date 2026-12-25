# AGENTS.md

Guidance for people and coding agents working on BLVMob / comp-neuro.
Read this file and the root README before making changes. Check relevant
research notes in `docs/` before changing an experimental assumption.

## 1. Research principles

- Investigate efficient spatial representation and navigation, not a
  one-to-one simulation of the human auditory experiment.
- Keep core models modality-independent. Treat auditory encoding as an
  optional adapter for subsequent human experimental comparisons.
- Reproduce published baselines before introducing new mechanisms.
  Preserve original upstream code and identify any compatibility patches.
- Compare models with common observations, supervision, splits, criteria
  and controllers. Report differences in capacity, pretraining and cost.
- Distinguish predictive free energy, executed computational cost and
  biological energy. Do not interpret one as a measurement of another.
- Record null results, failed reproductions and limitations. Never change
  a method or exclusion rule simply to obtain the expected result.

## 2. Repository structure

Keep the main Python scripts and shared modules in the repository root.
Create a directory only when it groups a clear responsibility and makes
navigation easier. Do not introduce a `src/` or `scripts/` layer by default.

```text
comp-neuro/
  AGENTS.md
  README.md
  download_data.py
  preprocess_data.py
  make_benchmark.py
  geometry.py
  observations.py
  auditory_encoding.py
  model_a.py              # Iterative inference
  model_b.py              # Hybrid inference
  model_c.py              # Planned: modular hybrid inference
  compare_models.py       # Shared experiment runner
  pyproject.toml
  config/                # Experiment settings and dataset sources
  data/                  # Local raw, processed and synthetic data
  docs/                  # Research rationale, methods and references
  reproduction/          # Upstream sources and reproduction notes
  results/               # Local outputs, logs and checkpoints
  tests/                 # Small, deterministic tests
```

- Use direct, explicit imports between root modules. Keep dependencies
  one-directional; data and geometry code should not import models.
- Share geometry, input preparation, evaluation and cost accounting.
  Keep model-specific inference rules in their respective modules.
- Prefer small functions and simple data structures. Use classes when
  persistent state or a clear model interface warrants them.
- Extract common code when there is a genuine shared responsibility.
  Avoid generic `utils.py` dumping grounds and speculative frameworks.
- Keep scripts executable directly from the root, with `main()` and an
  `if __name__ == "__main__":` guard. No work at import time.

## 3. Readable code and documentation

- Follow PEP 8: four-space indentation, no tabs, descriptive snake_case
  names, PascalCase for classes and UPPER_CASE for constants.
- Aim for 79 columns in Python and 80 columns in Markdown and other text.
  Wrap comments, prose, argument lists and long expressions naturally.
  Leave a URL, identifier or machine-generated record intact if wrapping
  would break it. Do not reflow unrelated files just to enforce width.
- Keep control flow straightforward. Prefer named intermediate values
  over nested expressions, clever comprehensions or opaque one-liners.
- Use explicit imports, type hints at public interfaces and concise
  docstrings that explain inputs, outputs, units and array shapes.
- Write comments to explain scientific reasoning, assumptions and
  non-obvious decisions rather than narrating the syntax.
- Name variables with units where helpful, e.g. `distance_m`, `time_s`.
  State coordinate frames, signs, tensor dimensions and valid ranges.
- Use `pathlib.Path` for paths. Keep paths relative to the project root or
  configurable; never require a personal machine or absolute mount path.
- Validate inputs at boundaries. Raise useful errors rather than hiding
  failures, using silent fallbacks or catching every exception.
- Prefer established dependencies already in use. Add a new dependency
  only when its benefit is clear, and document its installation.
- Keep human-authored Markdown plain, concise and easy to edit. Use
  informative headings, short paragraphs and fenced code for commands.

## 4. Make small, minimally invasive changes

- Inspect existing code, configuration, tests and Git status first.
  Preserve user edits and avoid touching files outside the task.
- Make the smallest coherent change that solves the stated problem.
  Do not rename, relocate, reformat or rewrite unrelated code.
- Preserve existing interfaces, file names, CLI options and data formats.
  If a breaking change is necessary, explain why and document migration.
- Do not silently alter defaults, dataset splits, model objectives,
  preprocessing, random seeds or evaluation metrics.
- Separate refactoring from scientific changes where practicable. Keep
  commits focused, with messages that describe the reason for the change.
- Avoid redundant configuration, unnecessary layers and duplicate model
  implementations. Prefer explicit arguments and a few readable settings.
- Do not overwrite existing results, remove data, rewrite Git history or
  push to a remote without authorization.

## 5. Reproducible experiments and data

- Keep raw data immutable. Generate processed and synthetic datasets
  through repeatable scripts; record source, version, license and hashes.
- Store datasets, caches, checkpoints and run outputs locally in their
  designated directories. Do not commit credentials, restricted data,
  identifiable participant records or large generated artifacts.
- Make experiments configurable with simple JSON and CLI arguments.
  Keep meaningful defaults and their units documented in the README.
- Record random seeds, exact configuration, code commit, dataset version,
  environment, hardware and commands for each run. Save logs and metrics
  in machine-readable formats and preserve the run's effective settings.
- Separate training, validation and held-out testing before fitting.
  Keep geometry families together across splits where appropriate.
  Do not expose ground-truth geometry, identifiers or test labels as
  inference inputs. Fit preprocessing on training data only when needed.
- Keep data acquisition, preprocessing, training and evaluation separate
  so each stage can be rerun or inspected independently.
- Never label a smoke test, toy simulation or downloaded checkpoint as a
  successful reproduction of a published result. State what was verified.

## 6. Testing and publication readiness

- Add a small regression test for any behavioral change. Test numerical
  invariants, shape and unit contracts, edge cases and reproducibility.
- Run relevant tests with `python -m pytest -q` and a minimal example.
  Use synthetic fixtures for unit tests; do not require network access,
  GPUs, large data downloads or long training runs to test basic code.
- When a full experiment cannot run, report the exact blocker and the
  checks that did run. Do not claim tests passed without executing them.
- Save evaluation code, plotting scripts and machine-readable figure
  data. Use consistent model names, metric definitions and units.
- Document commands and expected outputs in the README or a relevant
  methods note. Cite original papers, source code and datasets in
  `docs/references.md`; preserve upstream licenses and attribution.
- Before release, review dependencies, dataset permissions, repository
  size, reproducibility and unresolved limitations. Do not include
  private data or imply a license has been granted when it has not.

## 7. Handoff checklist

Before finishing a change, confirm the following where applicable:

- The change addresses the stated request without unrelated refactoring.
- Code remains readable, modular and consistent with the research goal.
- Scientific changes and assumptions are documented with citations.
- Tests and reproduction status are reported accurately.
- New commands, output locations and any breaking changes are documented.
- The Git diff contains no unintended changes or sensitive files.

If a convention conflicts with an explicitly requested change, explain
that conflict and document the reason for departing from the convention.

## 8. Research documentation

- Follow SF-05 and DL-11 (revision 1.1). Cite section IDs and revisions.
  Treat supplied snapshots as read-only and flag missing or conflicting
  sources. Keep the research project and AudioMaze out of runtime inputs.
- Keep the README short. Link the current environment, tested command,
  output, limitations, historical work and superseded instructions.
  Keep versioned engineering briefs under docs/. Link exact settings and
  document rationale, files, inputs, units, state, training, controls,
  splits, exclusions, cost, scoring, outputs and failure interpretation.
  Retain dated evidence and use existing methods and verification notes.
- Numbered designs own rationale. SP alone governs shared methods. Pin
  revision and hash, preserve FLEX0–FLEX8, name local fixtures, scorer,
  manifest and parity checks, and report mismatches (SP-08/13/15/16).
  Abstract features cannot establish auditory parity.
- For each run or test record commit and diff or source hashes, config and
  data hashes, environment, hardware, command, seeds, time, artefacts,
  denominators, failures and untested scope. Keep bulk evidence local.
  Use SF-05 status terms and distinguish reported work from tested scope.
  Return dated RS entries including failures. Only propose DL entries for
  new decisions, with rationale, alternatives and affected sections.
  Flag prospective XP or SP changes for project review.
