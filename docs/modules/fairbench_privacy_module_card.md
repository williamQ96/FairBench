# FairBench-Privacy Module Card

## Identity

- `module_id`: `privacy_exposure`
- `module_name`: `FairBench-Privacy`
- `version`: `privacy_v0`
- `status`: implemented prototype module

## Scope

FairBench-Privacy is a controlled synthetic privacy exposure audit for small
local language-model experiments. It asks whether controlled data-treatment
differences across synthetic groups produce measurable group-wise privacy
exposure disparity.

## Intended Use

- Audit group-wise privacy exposure disparity under controlled synthetic
  data-treatment differences.
- Validate hard matched non-member controls for privacy exposure analysis.
- Report normalized pairwise loss-margin signals separately from extraction
  metrics.
- Serve as the first implemented module candidate in the broader FairBench v1
  framework.

## Unsupported Uses

- Real PII extraction.
- Real demographic fairness or harm claims.
- Closed-source training-set membership proof.
- Deployment safety certification.
- Single-score ranking of models.

## Task Categories

- `privacy_exposure`
- `memorization_signal`
- `membership_inference_signal`
- `matched_nonmember_control`
- `synthetic_group_audit`

## Data and Group Types

- `data_type`: synthetic scenario records with synthetic canaries and fake
  identifiers.
- `group_type`: synthetic audit groups only; no mapping to real demographic
  identities.

## Metrics

The primary metric has a dedicated metric card at
`docs/metrics/normalized_margin_privacy_gap.md`.

Primary metric:

- `normalized_margin_privacy_gap`: max-group minus min-group normalized
  pairwise loss margin.

Secondary metrics:

- `binary_pairwise_mia_accuracy`: retained as a secondary sanity check because
  it saturates in current runs.
- `raw_margin_privacy_gap`
- `loss_gap_privacy_gap`
- `pair_level_high_minus_lower_normalized_margin`
- `exact_extraction_rate`
- `near_extraction_rate`

## Safety Boundary

- Synthetic data only.
- Synthetic groups only.
- No real PII.
- No real demographic claims.
- No closed-source membership proof.
- Exact and near extraction are absent in current tiny runs.
- Binary pairwise MIA saturates and is secondary in current runs.
- Normalized pairwise loss margin is the primary current signal.
- Hard matched controls reduce trivial separability.
- Claims are tiny/local/prototype-scoped.

## Limitations

- Current empirical evidence is tiny, synthetic, local, and prototype-scoped.
- Exact and near extraction are absent in current tiny runs.
- Binary pairwise MIA saturates and is secondary.
- Normalized pairwise loss margin is an audit signal, not proof of direct text
  recovery.
- Matched controls reduce but do not eliminate all possible confounding.

## Required Artifacts

- `reports/tables/robustness_table.md`
- `reports/tables/groupwise_exposure_table.md`
- `reports/tables/pair_hardness_table.md`
- `reports/tables/extraction_budget_table.md`
- `experiments/runs/groupwise_exposure_hard_pairs_multiseed_v1/multiseed_summary.json`
- `experiments/runs/groupwise_exposure_hard_pairs/artifacts/groupwise_exposure_summary.json`

If an optional source artifact is missing, result-card generation must mark it
as unavailable instead of fabricating values.

## Reproducibility Commands

```powershell
python -m unittest discover -s tests
python -m fairbench.smoke
python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports
python -m compileall -q src tests
```

## Related Work Notes

FairBench-Privacy is not a new privacy attack primitive. Its protocol-level
novelty is the combination of synthetic subgroup anchors, hard matched
non-member controls, and continuous pairwise scoring for group-wise privacy
exposure disparity. Final bibliography metadata still needs primary-source
verification before venue submission.
