# FairBench Paper Consistency Check

- Generated at: `2026-06-23T21:02:39Z`
- Schema: `fairbench.paper_consistency.v1`
- Valid: `True`
- Checks passed: `13`
- Checks failed: `0`
- Critical failed: `0`

## Checks

| check | status | critical | summary |
| --- | --- | --- | --- |
| privacy_result_card_authoritative_values | pass | True | Privacy result card exposes the current primary metric, uncertainty, and absent extraction values used by paper text. |
| privacy_primary_metric_text_consistency | pass | True | Paper-facing status and results text carry the current Privacy primary metric value. |
| privacy_uncertainty_text_consistency | pass | True | Privacy bootstrap interval values appear in paper text. |
| extraction_absence_text_consistency | pass | True | Paper-facing text reports absent extraction as an observation, not as extraction success. |
| hard_control_margin_text_consistency | pass | True | Easy-control and hard-control diagnostic margin values are consistent in paper text. |
| experimental_cards_null_model_scores | pass | True | Refusal and Calibration anchor cards retain null model scores. |
| refusal_unscored_text_consistency | pass | True | Refusal text remains unscored and annotation-gated. |
| calibration_unscored_text_consistency | pass | True | Calibration text remains smoke-scoped and unscored. |
| diagnostic_panel_global_score_boundary | pass | True | Diagnostic panel does not expose a global score. |
| v1_incomplete_boundary_text | pass | True | Paper-facing text does not claim the full v1 suite is complete. |
| preregistration_structured_boundary | pass | True | Preregistration plan is prospective, valid, and has no global score. |
| preregistration_text_boundary | pass | True | Preregistration text is framed as a future plan, not a result. |
| unsupported_claim_boundary_text | pass | True | Unsupported real-world and closed-source claims remain visible. |

## Claim Boundary

- consistency check only; does not add experiments
- matches paper-facing text against current generated artifacts
- does not claim FairBench v1 completion

## Reproduction

```powershell
python -m fairbench.paper_consistency --repo-root . --reports-dir reports --output-dir reports/consistency
python -m fairbench.paper_consistency --verify reports/consistency/paper_consistency.json
```
