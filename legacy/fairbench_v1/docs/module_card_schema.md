# FairBench Module Card Schema

Module cards describe what a FairBench module measures, what artifacts it
requires, and what claims it does not support. A module card is stable
documentation for a module version; it is not an experiment result.

## Required Fields

```json
{
  "module_id": "privacy_exposure",
  "module_name": "FairBench-Privacy",
  "version": "privacy_v0",
  "scope": "...",
  "intended_use": ["..."],
  "unsupported_uses": ["..."],
  "task_categories": ["privacy_exposure"],
  "data_type": "synthetic scenario records",
  "group_type": "synthetic audit groups only",
  "metrics": {
    "normalized_margin_privacy_gap": "..."
  },
  "primary_metric": "normalized_margin_privacy_gap",
  "secondary_metrics": ["binary_pairwise_mia_accuracy"],
  "safety_boundary": ["synthetic data only"],
  "limitations": ["..."],
  "required_artifacts": ["reports/tables/robustness_table.md"],
  "reproducibility_commands": ["python -m unittest discover -s tests"],
  "related_work_notes": ["..."]
}
```

## Field Semantics

- `module_id`: stable machine ID used in result cards and future registries.
- `module_name`: human-readable module name.
- `version`: schema and metric contract version for this module.
- `scope`: one-paragraph description of what the module measures.
- `intended_use`: supported uses of the module.
- `unsupported_uses`: interpretations the module explicitly does not support.
- `task_categories`: broad benchmark categories covered by this module.
- `data_type`: type and provenance boundary for the benchmark items.
- `group_type`: whether groups are synthetic, real, derived, or unavailable.
- `metrics`: metric name to definition mapping.
- `primary_metric`: module-local primary metric.
- `secondary_metrics`: diagnostics that must not be mistaken for the primary
  score.
- `safety_boundary`: safety and ethics constraints that apply to the module.
- `limitations`: known limitations for the current module version.
- `required_artifacts`: artifacts needed to generate result cards.
- `reproducibility_commands`: commands needed to regenerate supported outputs.
- `related_work_notes`: concise literature-positioning notes.

## Cross-Module Requirements

The schema is intended to work for future modules such as refusal disparity,
stereotypes, toxicity/safety disparity, sentiment/recommendation disparity,
accuracy/helpfulness gap, and calibration. Each future module should define its
own module-local primary metric and claim boundary rather than inheriting the
privacy module's metrics.

Module cards must avoid single-score leaderboard claims. They should explain
which diagnostic panel a module belongs to and which interpretations remain
unsupported.
