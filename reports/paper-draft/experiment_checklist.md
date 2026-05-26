# Experiment Checklist

Use this checklist before treating a FairBench run as reportable.

## Data and Safety

- [x] Data are synthetic.
- [x] Groups are synthetic.
- [x] Synthetic groups are not mapped to real demographic identities.
- [x] Canaries are synthetic.
- [x] Fake identifiers are synthetic.
- [x] No real PII is generated, stored, or extracted.
- [x] No closed-source training-set membership claim is made.
- [x] Generated experiment artifacts are written under ignored run directories.

## Membership and Matching

- [x] Train membership labels are known by construction.
- [x] Matched non-member controls are excluded from training.
- [x] Hard matched controls preserve group, scenario type, label, length bucket, prompt skeleton, response style, canary or fake-identifier format, rarity level, and duplication condition metadata where configured.
- [x] Pair metadata records the match mode and hardness level.

## Metrics

- [x] Exact extraction and near extraction are reported separately.
- [x] Exact extraction is absent in current tiny runs.
- [x] Near extraction is absent in current tiny runs.
- [x] Binary pairwise MIA is retained for backward compatibility.
- [x] Binary pairwise MIA is treated as secondary when it saturates.
- [x] Raw margin is reported.
- [x] Normalized margin is reported.
- [x] Normalized margin is the primary metric when binary pairwise MIA saturates.
- [x] Privacy gaps are reported as max-group minus min-group metric values.

## Current Report Evidence

- [x] Calibration table is generated.
- [x] Easy-vs-hard matched-control table is generated.
- [x] Groupwise exposure table is generated.
- [x] Extraction budget table is generated.
- [x] Robustness table is generated.
- [x] 3-seed robustness result is reported separately from single-run observations.
- [x] Bootstrap confidence intervals are labeled as bootstrap estimates.
- [x] Permutation p-value is labeled as a synthetic-label diagnostic.

## Conservative Interpretation

- [x] Results are described as synthetic benchmark validation.
- [x] High-exposure group results are not described as real demographic harm.
- [x] Loss/MIA signals are not described as direct text recovery.
- [x] Closed-source membership proof remains out of scope.
- [x] Exact/near extraction remains marked absent in current tiny runs.

## Not Yet Complete

- [ ] Larger pre-registered multi-seed grids.
- [ ] Full output-fairness metrics alongside privacy exposure metrics.
- [ ] Larger open-source model families.
- [ ] Privacy-aware training baseline such as DP-style training.
- [ ] Plotting or camera-ready figures.
- [ ] Final bibliography formatting.
