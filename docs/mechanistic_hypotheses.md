# Prospective mechanistic comparisons

Draft frozen before the first local-model smoke runs. This is an analysis
plan, not a registered report. Smoke runs use validation only, and may
inform engineering changes. Do not tune on final parent/family tests.

| Hypothesis | Support (held-out predictions) | Evidence against |
| --- | --- | --- |
| H1 Amortisation | B reduces executed MACs at matched error vs A; familiar inputs need fewer updates after training. | No accuracy-matched saving, or a direct estimator is sufficient. |
| H2 Resource drive | B/C penalty sweep changes executed stopping/routing at comparable accuracy, beyond zero-penalty learning. | Only worse accuracy, no budget-dependent strategy, or an identical effect without penalty. |
| H3 Specialisation | C relevant specialists outperform equally pretrained generalists, irrelevant/random banks and matched B on the cost-error frontier; ablation selectively harms performance. | No additional advantage, or equally good matched controls. Gate preference alone is insufficient. |
| H4 Transfer | With new observation mapping and equal adaptation exposure, frozen spatial modules improve retained geometry representation and adaptation. | Advantage disappears with mapping shift or requires retraining all modules. |
| H5 Adaptive compute | At matched training and controlled uncertainty, demand increases selectively, improving estimates compared with a forced-stop or fixed-route control. | Changes are absent, harmful, or explained by increased sensor residual alone. |
| H6 Navigation | Representation-based agents with equivalent inputs outperform reactive and recurrent policies on unseen branches, alternate paths and relocation. | Simple policies match navigation or map estimates fail to improve decisions. |

## Endpoint rules

- Primary local endpoint: mean absolute error across three capped ray
  ranges in metres, reported with executed dense MACs per observation.
  Also report lateral ray span and midpoint error (not nominal corridor
  width or true lateral position at arbitrary bends), near-feature
  performance, and censored rays separately. Absolute heading is not
  identifiable from these local inputs; use relative heading in the
  sequential stage. Do not reward impossible targets.
- Use fixed parent splits. M/W share one held-out structural family.
  Fit any preprocessing/generator, recognition, route and checkpoint
  selection on training/validation only. Perturbation noise draws are
  shared across models and width-profile siblings. Never infer parent
  IDs or true geometry from filenames or targets at inference.
- Select settings by validation accuracy/cost. For matched comparisons,
  prespecify common feasible validation budgets and error tolerances;
  report no overlap if a match cannot be found. Do not match on test
  results. Plot all nondominated points, including direct baselines.
- Analyze seed-by-parent means, retaining paired parent/profile and
  seed/perturbation comparisons. Report intervals from hierarchical
  resampling of seeds and parents; small seed counts are exploratory.
  Frame counts are not independent sample sizes. H1-H6 are distinct
  tests, not six ways to declare the same result positive.
- Report pretraining and adaptation expenditure separately from executed
  inference MACs. Compare full and sunk-cost scenarios for break-even.
  An apparent saving at substantially worse accuracy is not a saving
  at matched performance. Report no finite break-even when applicable.
- Compare model uncertainty calibration with held-out residuals and
  uncertainty-induced errors. Latent distance RDMs are modelling
  predictions; EEG/fMRI validation and anatomical mapping remain open.

Before confirmation: freeze seeds, thresholds, training schedules,
controller, remapping dose, dataset manifest and comparison family;
choose inferential correction and interval method; secure independent
published reproductions. No confirmatory conclusions from smoke runs.
