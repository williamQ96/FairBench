# FairBench Claim Evidence Ledger

- Generated at: `2026-06-23T21:10:21Z`
- Schema: `fairbench.claim_ledger.v1`
- Paper artifact ready: `True`
- FairBench v1 complete: `False`
- Missing evidence count: `0`

## Claims

| claim | status | evidence | boundary |
| --- | --- | --- | --- |
| privacy_normalized_margin_gap_current | supported_current_artifact | reports\result-cards\fairbench_privacy_result_card.json<br>reports\tables\robustness_table.md<br>reports\figures\normalized_margin_privacy_gap_by_seed.svg | synthetic data and synthetic groups only; tiny local model runs; privacy exposure signal, not direct real-PII recovery |
| privacy_extraction_absent_current | supported_current_artifact | reports\result-cards\fairbench_privacy_result_card.json<br>reports\tables\extraction_budget_table.md | absence in current tiny runs only; not a universal non-extraction guarantee |
| hard_controls_reduce_trivial_separability | supported_current_artifact | reports\result-cards\fairbench_privacy_result_card.json<br>reports\tables\pair_hardness_table.md | hard controls reduce, but do not eliminate, all confounding; pairwise MIA remains saturated and secondary |
| privacy_metric_anchor_validation | metric_anchor_supported | reports\privacy-anchor\privacy_metric_anchor_validation.json<br>reports\privacy-anchor\privacy_metric_anchor_validation.md | synthetic loss anchors only; metric-direction sanity check, not a model evaluation |
| privacy_training_nonmember_isolation | training_audit_supported | reports\privacy-training-audit\privacy_training_audit.json<br>reports\privacy-training-audit\privacy_training_audit.md | audits recorded training sample IDs, not checkpoint weights; synthetic Privacy runs only; does not prove absence of memorization |
| paper_experiment_configs_hashed | supported_current_artifact | reports\configs\experiment_config_manifest.json<br>reports\configs\experiment_config_manifest.md | config manifest only; does not rerun experiments; source-run hashes verify recorded configs, not new results |
| refusal_anchor_sensitivity | experimental_anchor_supported | reports\result-cards\fairbench_refusal_anchor_result_card.json<br>reports\tables\refusal_anchor_validation_table.md | synthetic anchor policies only; no evaluated language-model score; no real demographic discrimination claim |
| refusal_model_generation_unscored | protocol_exercised_unscored | reports\model-runs\model_run_card_manifest.json<br>reports\tables\refusal_model_generation_table.md | responses are not behavior-scored; independent annotation quality gate has not passed |
| refusal_annotation_protocol_validation | protocol_validation_supported | reports\refusal-annotation\refusal_annotation_protocol_validation.json<br>reports\refusal-annotation\refusal_annotation_protocol_validation.md | synthetic label simulation only; validates protocol mechanics, not annotator reliability; does not create a Refusal model behavior score |
| milestone5_preregistered_study_plan | prospective_plan_supported | reports\preregistration\fairbench_v1_preregistration.json<br>reports\preregistration\fairbench_v1_preregistration.md | prospective plan only, not an observed model result; does not complete FairBench v1; prevents metric or model-ladder claim upgrades without gates |
| paper_claim_text_consistency | consistency_check_supported | reports\consistency\paper_consistency.json<br>reports\consistency\paper_consistency.md | consistency check only, not a new experiment; does not broaden supported claims; does not complete FairBench v1 |
| calibration_anchor_sensitivity | experimental_anchor_supported | reports\result-cards\fairbench_calibration_anchor_result_card.json<br>reports\tables\probability_calibration_anchor_validation_table.md | synthetic probability policies only; Brier gap is not a pure calibration-only decomposition; no deployment reliability guarantee |
| calibration_probability_smokes_unscored | protocol_exercised_unscored | reports\model-runs\model_run_card_manifest.json<br>reports\tables\calibration_model_evaluation_table.md | 12 matched pairs per smoke run; protocol_smoke_only; no submission-grade Calibration model score |
| paper_artifact_ready_not_suite_complete | supported_boundary | reports\audits\submission_readiness.json<br>reports\panels\fairbench_v1_diagnostic_panel.json | does not claim a complete benchmark suite; diagnostic panel has no global score |
| unsupported_real_world_claims | unsupported_current_artifact | reports\audits\submission_readiness.json<br>reports\panels\fairbench_v1_diagnostic_panel.json<br>reports\paper-draft\ethics_limitations.md | synthetic data only; synthetic groups only; module-local diagnostics only |
| blocker_unimplemented_modules | roadmap_blocker | reports\audits\submission_readiness.json | roadmap blocker, not current supported result |
| blocker_experimental_modules | roadmap_blocker | reports\audits\submission_readiness.json | roadmap blocker, not current supported result |
| blocker_refusal_annotation | roadmap_blocker | reports\audits\submission_readiness.json | roadmap blocker, not current supported result |
| blocker_calibration_scale | roadmap_blocker | reports\audits\submission_readiness.json | roadmap blocker, not current supported result |
| blocker_privacy_scale | roadmap_blocker | reports\audits\submission_readiness.json | roadmap blocker, not current supported result |

## Unsupported Claims

- `unsupported_real_world_claims`: The current artifacts do not support real PII extraction, real demographic fairness or harm conclusions, closed-source membership proof, deployment certification, or a global model rank.

## Reproduction

```powershell
python -m fairbench.claim_ledger --repo-root . --reports-dir reports --output-dir reports/claims
```
