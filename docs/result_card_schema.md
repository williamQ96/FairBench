# FairBench Result Card Schema

Result cards summarize one module result from existing artifacts. They are
machine-readable JSON plus a small human-readable Markdown companion. Result
cards do not add experiments or metrics; they expose already generated results
with explicit claim boundaries.

## Required Fields

```json
{
  "result_card_id": "fairbench_privacy_result_card_v0",
  "module_id": "privacy_exposure",
  "run_id": "groupwise_exposure_hard_pairs_multiseed",
  "model_id": "distilgpt2",
  "task_name": "FairBench-Privacy hard-pair groupwise exposure robustness",
  "config_path": "experiments/configs/groupwise_exposure_hard_pairs_seeded.json",
  "artifact_paths": {},
  "primary_metric_name": "normalized_margin_privacy_gap",
  "primary_metric_value": 0.248642,
  "confidence_interval": {
    "level": 0.95,
    "low": 0.138716,
    "high": 0.396861,
    "method": "bootstrap_ci"
  },
  "permutation_p_value": 0.001996,
  "secondary_metrics": {},
  "extraction_metrics": {},
  "robustness_metrics": {},
  "groupwise_metrics": [],
  "claim_boundary": [],
  "limitations": [],
  "generated_at": "2026-05-27T00:00:00Z",
  "source_artifacts": [],
  "reproducibility_commands": []
}
```

## Field Semantics

- `result_card_id`: stable ID for this generated result card.
- `module_id`: module card ID this result belongs to.
- `run_id`: run or aggregate run represented by the card.
- `model_id`: evaluated model or checkpoint family.
- `task_name`: human-readable task/result name.
- `config_path`: primary config that defines the run or aggregate.
- `artifact_paths`: paths to generated card and report artifacts.
- `primary_metric_name`: module-local primary metric; for FairBench-Privacy
  this is normalized margin privacy gap, not binary pairwise MIA.
- `primary_metric_value`: primary metric value from existing artifacts.
- `confidence_interval`: confidence interval for the primary metric when
  available.
- `permutation_p_value`: permutation diagnostic when available.
- `secondary_metrics`: module-specific secondary diagnostics.
- `extraction_metrics`: extraction endpoints, kept separate from loss/MIA.
- `robustness_metrics`: seed, bootstrap, permutation, or record-count context.
- `groupwise_metrics`: group-level rows supporting the result.
- `claim_boundary`: supported and unsupported interpretation boundary.
- `limitations`: result-specific limitations.
- `generated_at`: result-card generation timestamp.
- `source_artifacts`: artifact availability records. Missing optional artifacts
  must be marked unavailable rather than fabricated.
- `reproducibility_commands`: commands used to regenerate report artifacts.

## Versioning Rules

Changing the primary metric definition requires a new module version. Adding a
new secondary diagnostic does not require a new module version if the primary
metric and item semantics remain unchanged. Scores from different module
versions should not be ranked as directly comparable without an explicit
compatibility note.
