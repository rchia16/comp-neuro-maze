# Give this instruction to repository Codex

Read AGENTS.md, README and the supplied versioned CompNeuro brief.
Check Git status, branch and HEAD, relevant source, configs, tests,
research notes and available manifests before editing. Verify the source
revisions. Report conflicts affecting the work. Preserve user edits,
existing CLI defaults, root scripts, historical IDs, results and splits.
Implement only the outstanding scoped changes in the brief. If they
already exist, verify and document them. Never run a second copy of an
experiment merely to update the documentation.

## Persistent documentation instruction

Add a short research documentation section to the existing AGENTS.md if
equivalent guidance is absent. Keep the rest intact. Apply these rules to
this change and future experiment changes.

- Use SF-05 and DL-11 for authority. Cite the relevant section IDs and
  revisions. Use the supplied references as read-only snapshots. Flag
  missing or conflicting sources. Do not import the full research project
  into the repository. Do not add a runtime dependency on AudioMaze.
- Keep the README short. Link the current development entry point,
  environment, tested example, output location, limitations and historical
  studies. Flag older sources of instructions where they conflict.
- Keep the engineering brief in a versioned Markdown file under docs/.
  Use the existing methods and verification notes where possible. Explain
  what changed, why, which files implement it, inputs, outputs, units,
  state, objectives, controls, exclusions, splits, costs, metrics,
  reproducible commands and how to interpret failures. Link the config
  for exact defaults. Preserve previous reports as dated evidence.
- Keep the numbered designs focused on scientific rationale. Shared
  methods belong to SP alone. For shared work pin the protocol revision
  and hash, preserve FLEX0–FLEX8, and identify the local fixture, scorer,
  manifest and parity checks (SP-08, SP-13, SP-15, SP-16). Report any
  mismatches. Never claim auditory parity from abstract features.
- Keep large results, weights and raw logs outside Git. For each actual
  test or run record the source commit and dirty diff or source hash,
  config and data hashes, environment, hardware, commands, seeds, duration,
  artefact locations, denominators, failures and what remains untested.
  Separate earlier reports from new evidence using SF-05 status terms.
  A passing test suite establishes engineering behaviour within its scope.
- Return a dated entry ready to append to RS for each run or failure.
  Return a separate proposed DL entry only for a new design decision,
  with rationale, alternatives and affected sections. Flag prospective
  XP or SP changes for project review. Do not edit the supplied snapshots.

For a code change, run python -m pytest -q and the smallest relevant
local example in a fresh output directory. Verify documented paths,
commands, links and the final diff. For documentation-only work, check
links and commands against the checkout and state what was not executed.
Report changed files, exact checks, evidence, unresolved issues and a
go/revise/stop recommendation. No push, final evaluation or CETUS launch.
