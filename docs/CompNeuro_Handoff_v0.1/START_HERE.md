# CompNeuro handoff | 25 December 2026

1. Give CompNeuro the references and `01_CompNeuro_prompt.md`. The proposed
   engineering brief is a starting point for its review. If CompNeuro has
   repository write access it can implement the scoped work directly.
2. Give repository Codex the reviewed brief, the same references and
   `02_Codex_prompt.md`. If CompNeuro already implemented the work, use
   the documentation and verification instructions only. If Codex is
   implementing directly, give it the engineering brief as a proposed
   scope and ask it to verify the assumptions before coding.
3. Bring the dated evidence and any proposed decision back to the project
   for RS and DL. Keep one editable master of each numbered reference.

Extract the pack somewhere the agent can read. No need to commit the pack
or replace the repository's AGENTS.md. Check SHA256SUMS against the files
in this directory with `sha256sum -c SHA256SUMS` on Linux or
`shasum -a 256 -c SHA256SUMS` on macOS. The checksums cover the supplied
references only. Refresh them when the project issues a new revision.

## Which files matter

- 00, 01, 02 and 05 govern the question, gates, comparison and predictions.
- 08 is a dated starting point. Reconcile with the current checkout.
- 07 supplies decision history, especially DL-05, DL-08 and DL-11.
- 09 governs shared v2 navigation work. Consult it for shared methods.
  The representation pilot can proceed independently.
- Add 03 for behavioural interpretation, 04 for neural predictions and
  06 for literature or external reproduction work when required.

The project attachment labelled 09 contained general project instructions.
This pack includes the separately saved protocol with SP-01 through SP-16.
The numbered references are revision 1.1. The scientific protocol is v2.0.

## Evidence available when drafting

GitHub revision 77972e87c0a63249b90d676dd21dec5bbc0728e6 of
rchia16/comp-neuro-maze contains the diagnostic and steering runners.
See docs/representation.md, docs/mechanistic_validation.md and
docs/steering.md. Their reported outcomes go beyond RS-04 and RS-05.
The run directories are ignored by Git. The original run manifests were
unavailable for this handoff. No results were independently reproduced.
The older docs/CompNeuro_Experiment_Instructions.md, implementation brief
v2.0, directs readers to its section 8. SF-05 and DL-11 assign authority
for shared methods to SP. Retain the older file for historical context.
