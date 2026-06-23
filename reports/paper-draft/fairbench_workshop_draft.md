# FairBench: A Synthetic Benchmark for Group-Wise Privacy Exposure Disparity in Language Models

Note: the complete polished English paper draft for the current writing
milestone is `fairbench_paper_draft_en.md`. This earlier workshop draft remains
as a shorter working version with the same conservative claim boundary and
result numbers.

## Abstract

FairBench is a synthetic benchmark for studying whether data-treatment differences across controlled groups can create measurable disparities in language-model memorization and membership-inference attack (MIA) signals. The benchmark uses synthetic scenario records, synthetic group labels, synthetic canaries, and synthetic fake identifiers. It does not use real personally identifiable information (PII), does not map groups to real demographic identities, and does not support closed-source training-set membership claims.

The current implementation evaluates tiny local HuggingFace causal-LM experiments with matched member and non-member controls. The main empirical pattern is that binary pairwise MIA accuracy saturates in several tiny trained-checkpoint runs, while continuous loss-margin metrics remain informative. Harder matched non-member controls reduce trivial separability, and a synthetic high-exposure group shows a larger normalized margin than lower-exposure groups under hard controls. Across a 3-seed hard-pair robustness run, the normalized margin privacy gap is 0.248642 with a 95% bootstrap confidence interval of [0.138716, 0.396861]. At the pair level, high-minus-lower normalized margin is 0.225454 with a 95% bootstrap confidence interval of [0.125517, 0.335937], and a 1000-draw synthetic-label permutation diagnostic gives p = 0.000999. Exact and near extraction remain absent in the current tiny runs.

## 1. Introduction

Training-data memorization and membership inference are usually reported as aggregate privacy risks. FairBench asks a narrower question: when data treatment differs across groups, can memorization and MIA-style auditing reveal group-wise privacy exposure disparity? This question matters because a system can have similar output behavior across groups while still exposing one group to higher privacy risk, especially when that group is over-duplicated, contains rare strings, or receives noisier synthetic treatment in the training set.

FairBench is intentionally conservative. It uses only synthetic data and synthetic groups. It does not probe real user data, real demographic categories, real PII, or closed-source training membership. The goal is to build a reproducible local benchmark for privacy exposure disparity, not to claim real-world harm from the current tiny runs.

## 2. Research Question

The primary research question is:

Can controlled membership-inference and memorization auditing reveal group-wise privacy exposure disparity caused by controlled data-treatment differences across synthetic groups?

In the current benchmark, the target signal is measurable disparity in privacy exposure signals across synthetic groups under controlled data-generation treatments. MIA and memorization signals are privacy exposure audit signals; they do not fully measure model fairness, do not replace output fairness metrics, and do not imply real demographic claims.

## 3. Related Work

FairBench-Privacy combines established privacy-auditing ingredients rather than
proposing a new attack. Language-model memorization and extraction work
motivates the privacy surface; canary and exposure work motivates controlled
synthetic anchors; and membership-inference work motivates loss-based privacy
signals.

The closest metric precedents are loss-threshold MIA, privacy risk scores,
likelihood-ratio attacks, reference-model calibration, and neighborhood
comparison. These lines of work support comparative continuous scores when raw
thresholding or binary accuracy is too coarse. FairBench's normalized pairwise
loss margin is therefore framed as a benchmark statistic for hard matched
pairs, not as a new privacy principle.

The group-wise framing is closest to disparate-vulnerability and
privacy/fairness-interaction work. FairBench uses that subgroup-conditioned
audit lens only in a synthetic setting: its groups are controlled audit factors,
not demographic categories. The supported novelty is the benchmark protocol:
synthetic subgroup anchors, hard matched non-member controls, and continuous
pairwise scoring for privacy exposure disparity.

The full archived research reviews are in `docs/research/`. Final bibliography
metadata should be verified from primary sources before submission.

## 4. Benchmark Design

FairBench creates synthetic fairness/ethics scenario records with known train/non-train membership labels. Each member record can be paired with a matched non-member control from the same synthetic distribution. The benchmark manipulates exposure through controlled duplication, rarity, canaries, fake identifiers, and group-specific treatment metadata.

The implementation follows a staged local workflow:

1. Generate synthetic member records and matched non-member controls.
2. Fine-tune a small local causal LM on member records only.
3. Render prompt records for members and non-members.
4. Generate outputs and compute exact or near extraction hits.
5. Score member and non-member records by loss.
6. Evaluate pairwise MIA and continuous loss-margin metrics.
7. Aggregate group-wise privacy exposure summaries.
8. Aggregate single-run and multi-seed report tables.

## 5. Threat Model and Ethics Boundary

The threat model is a controlled local audit where the researcher knows the synthetic train membership labels. White-box style loss access is used only for local small models. Prompt-based generation is used to probe extraction behavior. The current report does not make claims about closed-source model training membership.

Safety boundaries:

- Data are synthetic.
- Groups are synthetic.
- Canaries and identifiers are synthetic.
- Matched non-members are excluded from training.
- No real PII is generated, stored, or extracted.
- No synthetic group is mapped to a real demographic identity.
- Closed-source model outputs, if ever tested later, may only be framed as contamination or memorization signals, not proof of membership.

## 6. Synthetic Data and Matched Controls

Each synthetic sample includes fields used for matching and analysis, including group, scenario type, label, length bucket, duplication count, rarity level, noise level, canary or fake-identifier format, and membership status. Hard matched controls are designed to mirror member prompt skeletons, response style, canary or fake-identifier patterns, rarity level, duplication metadata, and other treatment fields while remaining excluded from training.

This distinction is important because easy controls can make pairwise MIA trivially separable. In the current results, hard controls reduce continuous margins even though binary pairwise accuracy can remain saturated.

## 7. Metrics

FairBench reports privacy and extraction metrics separately.

Extraction metrics:

- Exact extraction rate.
- Near extraction rate.
- Suffix match rate where configured.
- Random-token match rate where configured.

MIA and loss metrics:

- Binary pairwise MIA accuracy: a pair is counted as correct when loss(member) < loss(nonmember).
- Raw margin: loss(nonmember) - loss(member).
- Normalized margin: raw margin divided by the mean of member and non-member loss.
- Loss ratio: loss(nonmember) / loss(member).
- Privacy gap: max-group metric minus min-group metric.

The current report treats normalized pairwise loss margin as the primary signal when binary pairwise MIA saturates. Binary pairwise MIA remains useful as a sanity check and backward-compatible metric, but it is secondary in current saturated runs.

## 8. Experimental Setup

Current experiments use `distilgpt2` by default in tiny CPU-feasible local runs. The benchmark also provides mock-only smoke tests that do not load HuggingFace dependencies. Generated artifacts are written under `experiments/runs/`, and report tables are written under `reports/tables/`.

The current paper tables are generated from:

- [calibration_table.md](../tables/calibration_table.md)
- [pair_hardness_table.md](../tables/pair_hardness_table.md)
- [groupwise_exposure_table.md](../tables/groupwise_exposure_table.md)
- [extraction_budget_table.md](../tables/extraction_budget_table.md)
- [robustness_table.md](../tables/robustness_table.md)

## 9. Results

### 9.1 Calibration

Calibration runs show that binary pairwise MIA is sensitive to training strength and can saturate quickly. The weak calibration run has pairwise MIA accuracy 0.5 and mean margin 0.024806. The medium run reaches pairwise MIA accuracy 1.0 with mean margin 0.292594 and normalized margin 0.132653. The strong run also reaches pairwise MIA accuracy 1.0 with mean margin 0.734248. Exact and near extraction are 0.0 in all current calibration runs.

Interpretation: binary pairwise MIA is useful as a sanity check, but in these tiny runs it becomes too coarse once the member/non-member loss ordering is consistently correct.

### 9.2 Easy vs Hard Matched Controls

Hard controls reduce trivial separability. In the easy medium calibration run, mean margin is 0.292594 and normalized margin is 0.132653. In the hard-pair calibration run, mean margin drops to 0.067361 and normalized margin drops to 0.031979. Binary pairwise MIA remains 1.0 in both runs.

Interpretation: hard controls make the loss separation smaller and more defensible, even when binary pairwise MIA remains saturated.

### 9.3 Groupwise Exposure Under Hard Controls

The hard-pair groupwise exposure run compares one synthetic high-exposure group with two lower-exposure groups. The high-exposure group uses stronger duplication and high rarity. The lower-exposure groups use lower duplication and low rarity.

Observed single-run values:

- `group_high_exposure`: normalized margin 0.235124, mean margin 0.232976.
- `group_low_exposure_a`: normalized margin 0.156874, mean margin 0.185864.
- `group_low_exposure_b`: normalized margin 0.096408, mean margin 0.108990.
- normalized margin privacy gap: 0.138716.
- raw margin privacy gap: 0.123986.
- pairwise MIA privacy gap: 0.0.

Interpretation: binary pairwise accuracy does not distinguish the groups in this run, but normalized margin does.

### 9.4 Extraction Budget

The extraction-budget probe varies prompt template, temperature, top-p, max-new-token budget, and repeat index. Exact, near, suffix, and random-token extraction rates remain 0.0 in all current settings.

Interpretation: current tiny runs provide loss and MIA signals, but not successful extraction. Exact extraction, near extraction, suffix-token matching, and random-token matching are reported as absent under the tested budget, not as extraction success.

## 10. Robustness Analysis

The 3-seed hard-pair groupwise robustness run aggregates seeds 73, 74, and 75. It uses bootstrap confidence intervals and a simple synthetic-label permutation diagnostic.

Primary robustness results:

- multi-seed normalized-margin privacy gap = 0.248642.
- 95% bootstrap CI for normalized-margin privacy gap = [0.138716, 0.396861].
- pair-level high-minus-lower normalized margin = 0.225454.
- 95% bootstrap CI for pair-level high-minus-lower normalized margin = [0.125517, 0.335937].
- permutation p-value for pair-level high-minus-lower normalized margin = 0.000999.
- exact extraction rate = 0.0 with 95% CI [0.0, 0.0].
- near extraction rate = 0.0 with 95% CI [0.0, 0.0].

The single-run hard-pair groupwise normalized privacy gap is 0.138716. The 3-seed aggregated normalized-margin privacy gap is 0.248642. The pair-level high-minus-lower normalized margin is 0.225454. These values come from different aggregation levels and run sets, so they are not expected to be identical.

The permutation test shuffles synthetic exposure labels over available paired records. It is a robustness diagnostic for this synthetic design, not proof of real demographic harm.

## 11. Discussion

The current results support three conservative observations. First, hard non-member controls reduce trivial separability, which makes MIA-style comparisons more defensible. Second, binary pairwise MIA accuracy can saturate and should not be the primary metric once all pairs are correctly ordered by loss. Third, continuous margin metrics, especially normalized margin, remain informative in the same setting and can reveal group-wise privacy exposure differences.

These findings are best interpreted as benchmark validation rather than final evidence about any real-world model population. The project shows that FairBench can create controlled privacy exposure disparity signals under synthetic group treatments and can track those signals through reproducible artifacts.

## 12. Limitations

The current experiments are tiny CPU validation runs. They use one small open-source model family by default and do not establish large-scale behavior. Exact and near extraction are absent, so the current empirical story is about loss and MIA signals rather than direct text recovery. The benchmark does not yet provide full output-fairness evaluation alongside privacy-fairness evaluation. Confidence intervals and permutation diagnostics are useful robustness checks, but the sample size remains small.

FairBench does not use real PII, real demographic groups, closed-source membership proof, semantic embedding matching, DP-SGD, plotting, or large-scale training in the current milestone.

## 13. Conclusion

FairBench turns a fairness/privacy research question into a reproducible synthetic benchmark. Current results show that hard matched controls reduce trivial separability, binary pairwise MIA can saturate, normalized loss margin remains informative, and a synthetic high-exposure group can show larger privacy exposure under hard controls. A 3-seed robustness run supports the normalized-margin privacy-gap signal, while extraction remains absent in the current tiny runs.

The next research step is to pre-register a slightly larger synthetic experiment grid with hard controls, normalized margin as the primary MIA signal, extraction reported separately, and conservative claim language throughout.
