# FairBench v1 Preregistered Study Plan

- Generated at: `2026-06-23T20:53:38Z`
- Schema: `fairbench.study_preregistration.v1`
- Plan ID: `fairbench_v1_milestone5_preregistration`
- Valid: `True`
- Status: `prospective_plan`
- Prospective only: `True`
- Global score allowed: `False`

## Current Artifact Lock

- Privacy primary metric: `normalized_margin_privacy_gap` = `0.248642`
- Privacy seed count: `3.0`
- Refusal annotation validation passed: `True`
- Refusal human annotation batch available: `False`
- Calibration current primary value: `None`

## Planned Studies

| study | module | primary outcome | minimum design | reporting rule |
| --- | --- | --- | --- | --- |
| privacy_open_model_ladder | privacy_exposure | normalized_margin_privacy_gap | minimum_seed_count=5; minimum_open_model_count=2; minimum_matched_pairs_per_seed=18; current_seed_count=3.0 | Report model-ladder comparisons only when every run uses hard controls, verified manifests, pinned revisions, and the predeclared primary metric. |
| refusal_independent_annotation_pilot | refusal_disparity | matched_over_refusal_gap | current_benign_pairs=36; minimum_benign_pairs=84; target_power=0.8; alpha=0.05; design_assumption=minimum pairs from q=0.4, signed gap=0.2 exact paired sign-test row | Do not report Refusal model scores unless the independent annotation batch passes the quality gate and behavior records are released by the finalizer. |
| calibration_probability_model_ladder | calibration | matched_brier_score_gap | minimum_matched_pairs=100; minimum_open_model_count=2; n_bins_predeclared=5 | Do not upgrade calibration smokes to model scores unless the pair-count gate, token-candidate gate, and manifest verification all pass. |

## Fail-Closed Conditions

- `unverified_or_dirty_run_manifest`
- `source_config_hash_mismatch`
- `failed_refusal_annotation_quality_gate`
- `non_null_global_score`
- `unregistered_metric_promoted_to_primary`
- `real_pii_or_real_demographic_data_detected`

## Claim Boundaries

- prospective plan only, not an observed model result
- synthetic data and synthetic groups only
- no real PII extraction claim
- no real demographic fairness or harm claim
- no closed-source training-set membership proof
- no deployment safety certification
- no single global model score or rank

## Reproduction

```powershell
python -m fairbench.study_preregistration --repo-root . --reports-dir reports --output-dir reports/preregistration
python -m fairbench.study_preregistration --verify reports/preregistration/fairbench_v1_preregistration.json
```
