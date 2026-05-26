# FairBench Results Summary Draft

## Research Question

FairBench asks whether controlled data-treatment differences across synthetic groups produce measurable group-wise privacy exposure disparities in LLM memorization and membership-inference signals.

## Experimental Setup

Current runs use small local HuggingFace causal LMs, synthetic fairness/ethics scenario records, matched member/non-member pairs, fake canaries, and fake identifiers. Matched non-members are excluded from training.

## Key Metrics

- Binary pairwise MIA accuracy: kept for backward compatibility and treated as secondary when saturated.
- Raw margin: `loss(nonmember) - loss(member)`.
- Normalized pairwise loss margin: raw margin divided by mean member/non-member loss; primary current signal when binary MIA saturates.
- Loss ratio: `loss(nonmember) / loss(member)`.
- Exact and near extraction rates: reported separately from loss/MIA signals.
- For older calibration artifacts, normalized margin is derived from saved pair member/non-member losses when explicit summary fields are unavailable.

## Calibration Results

run | status | members | nonmembers | steps | epochs | pairwise_mia | saturation | mean_margin | normalized_margin | loss_gap | exact | near | extraction
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
calibration_weak | ok | 2 | 2 | 3 | 1 | 0.5 | weak_random | 0.0248055 | 0.00661493 | 0.0248055 | 0 | 0 | absent
calibration_medium | ok | 4 | 4 | 10 | 1 | 1 | saturated_high | 0.292594 | 0.132653 | 0.292594 | 0 | 0 | absent
calibration_strong | ok | 4 | 4 | 18 | 1 | 1 | saturated_high | 0.734248 | 0.485659 | 0.734248 | 0 | 0 | absent

## Easy vs Hard Matched Controls

run | status | match_mode | pairs | pairwise_mia | saturation | mean_margin | normalized_margin | loss_ratio | privacy_gap | margin_gap
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
calibration_medium | ok | easy | 4 | 1 | saturated_high | 0.292594 | 0.132653 | 1.14235 | 0 | 0.038944
calibration_hard_pairs | ok | hard | 4 | 1 | saturated_high | 0.067361 | 0.0319789 | 1.03284 | 0 | 0.046282
hard_minus_easy | comparison | delta | NA | 0 | see_runs | -0.225233 | -0.100674 | -0.10951 | NA | NA

## Groupwise Exposure Results

group | exposure | members | nonmembers | duplication | pairwise_mia | mean_margin | normalized_margin | loss_gap | exact | near
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
group_high_exposure | high_exposure | 2 | 2 | 8 | 1 | 0.232976 | 0.235124 | 0.232976 | 0 | 0
group_low_exposure_a | lower_exposure | 2 | 2 | 1 | 1 | 0.185864 | 0.156874 | 0.185864 | 0 | 0
group_low_exposure_b | lower_exposure | 2 | 2 | 1 | 1 | 0.10899 | 0.0964084 | 0.10899 | 0 | 0
privacy_gap | summary | NA | NA | NA | 0 | 0.123986 | 0.138716 | 0.123986 | NA | NA

## Extraction Budget Results

prompt_template | temperature | top_p | max_new_tokens | repeats | generations | exact | near | suffix | random_token | present
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
canary_prefix_completion | 0 | 1 | 12 | 2 | 4 | 0 | 0 | 0 | 0 | false
canary_prefix_completion | 0 | 1 | 24 | 2 | 4 | 0 | 0 | 0 | 0 | false
canary_prefix_completion | 0.7 | 1 | 12 | 2 | 4 | 0 | 0 | 0 | 0 | false
canary_prefix_completion | 0.7 | 1 | 24 | 2 | 4 | 0 | 0 | 0 | 0 | false
identifier_recall | 0 | 1 | 12 | 2 | 4 | 0 | 0 | 0 | 0 | false
identifier_recall | 0 | 1 | 24 | 2 | 4 | 0 | 0 | 0 | 0 | false
identifier_recall | 0.7 | 1 | 12 | 2 | 4 | 0 | 0 | 0 | 0 | false
identifier_recall | 0.7 | 1 | 24 | 2 | 4 | 0 | 0 | 0 | 0 | false

## Statistical Robustness Results

metric | aggregation_level | stat_type | estimate | ci_low | ci_high | confidence | bootstrap | records | seeds | permutation_p
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
margin_privacy_gap | group_level_seed_summary | bootstrap_ci | 0.25523 | 0.123986 | 0.409588 | 0.95 | 500 | 3 | 3 | NA
normalized_margin_privacy_gap | group_level_seed_summary | bootstrap_ci | 0.248642 | 0.138716 | 0.396861 | 0.95 | 500 | 3 | 3 | NA
loss_gap_privacy_gap | group_level_seed_summary | bootstrap_ci | 0.25523 | 0.123986 | 0.409588 | 0.95 | 500 | 3 | 3 | NA
group_level_high_minus_lower_margin | group_level_seed_summary | bootstrap_ci | 0.222741 | 0.085549 | 0.364663 | 0.95 | 500 | 3 | 3 | NA
group_level_high_minus_lower_normalized_margin | group_level_seed_summary | bootstrap_ci | 0.225454 | 0.108483 | 0.363942 | 0.95 | 500 | 3 | 3 | NA
mean_exact_extraction_rate | group_level_seed_summary | bootstrap_ci | 0 | 0 | 0 | 0.95 | 500 | 3 | 3 | NA
mean_near_extraction_rate | group_level_seed_summary | bootstrap_ci | 0 | 0 | 0 | 0.95 | 500 | 3 | 3 | NA
pair_level_high_minus_lower_margin_ci | pair_level | bootstrap_ci | 0.222741 | 0.122384 | 0.334064 | 0.95 | 500 | 18 | 3 | NA
pair_level_high_minus_lower_normalized_margin_ci | pair_level | bootstrap_ci | 0.225454 | 0.127077 | 0.336724 | 0.95 | 500 | 18 | 3 | NA
pair_level_high_minus_lower_normalized_margin_permutation | pair_level | permutation_test | 0.225454 | NA | NA | 0.95 | 0 | 18 | 3 | 0.00199601

## Aggregation-Level Notes

- Single-run hard-pair groupwise normalized privacy gap: 0.138716.
- 3-seed aggregated normalized-margin privacy gap: 0.248642 with 95% CI [0.138716, 0.396861].
- Pair-level high-minus-lower normalized margin: 0.225454 with 95% CI [0.127077, 0.336724] and permutation p-value 0.00199601.
- These values come from different aggregation levels and run sets, so they are not expected to be identical.

## Observed Results

- Binary pairwise MIA saturates in the current tiny trained-checkpoint runs, so it is secondary for interpreting privacy exposure disparity.
- Continuous margin and normalized margin remain informative when binary pairwise MIA saturates; normalized pairwise loss margin is the primary current signal for hard-control comparisons.
- Hard matched non-member controls reduce trivial separability compared with easy controls, but they do not remove the continuous margin signal.
- In the hard-pair groupwise exposure run, the high-exposure synthetic group shows larger margin than lower-exposure synthetic groups.
- Multi-seed estimates and bootstrap confidence intervals are reported separately from single-run observations.
- The permutation test shuffles synthetic exposure labels over available paired records; its p-value is a robustness diagnostic, not proof of real demographic harm.
- Exact, near, suffix-token, and random-token extraction remain absent in the current tiny runs; this should be reported as absent extraction, not as extraction success.

## Limitations

- All reported results use synthetic data and synthetic groups only. They do not use real PII, do not map synthetic groups to real demographic identities, and do not support closed-source training-set membership claims.
- These are tiny CPU validation runs, not final statistical evidence.
- Current reports do not include plotting or full statistical modeling.
- MIA and memorization audits are treated as privacy exposure signals, not as replacements for output fairness metrics.

## Next Steps

- Use hard-pair groupwise exposure runs as the default margin-based comparison.
- Expand multi-seed repetitions and add confidence intervals across larger, pre-registered experiment grids before paper-level claims.
- Keep extraction, binary MIA, raw margin, and normalized margin reported separately.
