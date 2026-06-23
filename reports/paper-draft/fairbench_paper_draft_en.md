# FairBench: A Synthetic Benchmark for Group-Wise Privacy Exposure Disparity in Language Models

## Abstract

FairBench is a controlled synthetic benchmark for auditing whether data-treatment differences across synthetic groups can create measurable group-wise privacy exposure disparity in language-model memorization and membership-inference attack (MIA) signals. The benchmark uses synthetic scenario records, synthetic group labels, synthetic canaries, and synthetic fake identifiers. It does not use real personally identifiable information (PII), does not map synthetic groups to real demographic identities, and does not claim closed-source training-set membership proof.

The current implementation evaluates tiny local HuggingFace causal-language-model runs with matched member and non-member controls. The main empirical pattern is that binary pairwise MIA accuracy saturates in several tiny trained-checkpoint runs, while continuous pairwise loss-margin metrics remain informative. Hard matched non-member controls reduce trivial separability: the easy-control calibration mean margin is 0.292594, while the hard-control calibration mean margin is 0.067361. Under hard matched controls, a synthetic high-exposure group shows a larger normalized-margin privacy exposure signal than lower-exposure groups. In the single-run hard-pair groupwise experiment, the normalized privacy gap is 0.138716. Across a 3-seed robustness diagnostic, the normalized margin privacy gap is 0.248642 with a 95% bootstrap confidence interval of [0.138716, 0.396861]. At the pair level, the high-minus-lower normalized margin is 0.225454 with a 95% bootstrap confidence interval of [0.125517, 0.335937], and a 1000-draw synthetic-label permutation diagnostic gives p-value 0.000999. Exact extraction and near extraction remain absent in the current tiny runs, both at 0.0.

## 1. Introduction

Training-data memorization and membership inference are usually reported as aggregate privacy risks. FairBench asks a narrower and more controlled question: when synthetic groups receive different data treatments, can memorization and MIA-style auditing reveal group-wise privacy exposure disparity? This question matters because privacy exposure can be uneven even when output-facing behavior appears similar. Over-duplication, rare canaries, unusual identifiers, or noisier data treatment can make some records more learnable or more distinguishable from matched non-members.

FairBench is intentionally conservative. It uses only synthetic data and synthetic groups. It does not probe real user data, real demographic categories, real PII, or closed-source training membership. The current project should be read as a reproducible local benchmark for privacy exposure audit signals, not as evidence of real-world demographic harm or deployed-model training membership.

The current empirical story is limited but useful. Exact and near text extraction remain absent in tiny runs. Binary pairwise MIA often saturates and therefore becomes secondary. Normalized pairwise loss margin remains informative under saturation and is the primary current signal. Hard matched controls reduce trivial separability, and a synthetic high-exposure group shows a larger normalized-margin privacy exposure signal under those harder controls.

## 2. Research Question

The primary research question is:

> Can controlled membership-inference and memorization auditing reveal group-wise privacy exposure disparity caused by controlled data-treatment differences across synthetic groups?

This question is deliberately narrower than asking whether MIA fully measures fairness. In FairBench, MIA and memorization signals are privacy exposure audit signals. They do not replace output fairness metrics, do not establish real demographic claims, and do not prove closed-source training membership.

The local controlled setting does have known membership labels because the researcher constructs the synthetic train and matched non-member splits. Within that local setting, loss-based MIA can be evaluated against known labels. Outside that setting, especially for closed-source models, FairBench would only support conservative wording such as memorization signal, contamination signal, or privacy exposure signal.

## 3. Related Work

FairBench-Privacy builds on mature work in language-model memorization,
training-data extraction, membership inference, canary-based privacy auditing,
and subgroup-conditioned privacy risk. The current contribution is not a new
privacy attack primitive. It is a benchmark and audit protocol that combines
synthetic subgroup anchors, hard matched non-member controls, and continuous
pairwise scoring for group-wise privacy exposure disparity.

### 3.1 Memorization, Extraction, and Canary Auditing

Language-model memorization and extraction motivate the benchmark's privacy
surface. The archived privacy review identifies canary and exposure work such
as `The Secret Sharer` as the main precedent for using planted synthetic
strings as controlled privacy anchors. It also identifies `Extracting Training
Data from Large Language Models`, `Scalable Extraction of Training Data from
Production Language Models`, and `Quantifying Memorization Across Neural
Language Models` as key evidence that memorization and extraction depend on
scale, duplication, prompt context, and rarity.

FairBench follows that line of work by using synthetic canaries and fake
identifiers, but it separates extraction from loss and MIA signals. In the
current tiny runs, exact extraction and near extraction are both 0.0. That
negative endpoint should not be read as a broad safety conclusion; it only says
that the present tiny local setting did not recover target text under the
tested probing budget.

### 3.2 Membership Inference and Continuous Privacy Signals

Membership inference provides the closest attack family for FairBench's
loss-based signals. Classical MIA and loss-threshold analyses connect
per-example loss to membership evidence. The archived reviews highlight work on
privacy risk scores, likelihood-ratio attacks, reference-model methods,
difficulty calibration, neighborhood comparison, and low-FPR evaluation as
evidence that raw binary attack accuracy can be too coarse or too sensitive to
sample difficulty.

FairBench's normalized pairwise loss margin follows this comparative-scoring
logic. It is a benchmark-native continuous statistic for matched
member/non-member pairs. It should be described as an operational metric inside
this benchmark, not as a new field-wide privacy principle. This distinction is
important because binary pairwise MIA saturates in the current runs while the
continuous margin still shows differences in exposure magnitude.

### 3.3 Subgroup Privacy Risk and Fairness/Privacy Interaction

Subgroup privacy-risk and fairness/privacy-interaction work provide the
conceptual precedent for group-conditioned privacy audits. The archived reviews
point to work on disparate vulnerability to MIA, vulnerability disparity,
privacy risks of algorithmic fairness, and disparate impacts of privacy
mechanisms as evidence that privacy risk can vary across subpopulations or
under fairness interventions.

FairBench uses this audit lens only in a synthetic setting. Its groups are
synthetic audit factors, not real demographic categories, and its current
results do not establish real-world fairness harms. The appropriate claim is
therefore group-wise privacy exposure disparity under controlled synthetic
data-treatment differences.

### 3.4 Matched Controls and Confounding

Matched controls are central because recent MIA evaluations show that
member/non-member distribution mismatch can create misleading privacy signals.
The archived reviews emphasize distribution-shift cautions, hard-negative
design, difficulty calibration, and neighbor/reference comparisons as reasons
to avoid easy non-member controls.

FairBench's hard non-members mirror member prompt structure, target-response
skeleton, identifier format, rarity, duplication, and treatment metadata while
remaining excluded from training. This design reduces trivial separability and
keeps the group-wise comparison focused on controlled treatment differences.
The observed easy-control mean margin of 0.292594 versus hard-control mean
margin of 0.067361 supports this design choice without changing the claim
boundary.

### 3.5 Positioning

The novelty claim is a protocol-level and benchmark-level claim: synthetic
subgroup anchors plus hard matched controls plus continuous pairwise scoring
for group-wise privacy exposure disparity. The archived reviews did not
identify a standard language-model benchmark that centers exactly this
combination, but this should be stated cautiously as an underexplored
combination rather than a universal first-ever claim.

The archived reviews in `docs/research/` provide the full research map behind
this section. Their citation markers are preserved as received, but final
submission metadata should still be verified from primary sources.

## 4. Benchmark Design

FairBench creates synthetic fairness/ethics scenario records with known train/non-train membership labels. Each member record can be paired with a matched non-member control from the same synthetic distribution. The benchmark manipulates exposure through controlled duplication, rarity, synthetic canaries, synthetic fake identifiers, and group-specific treatment metadata.

The current workflow is:

1. Generate synthetic member records and matched non-member controls.
2. Fine-tune a small local causal language model on member records only.
3. Render prompt records for members and non-members.
4. Generate model outputs and evaluate exact or near extraction hits.
5. Score member and non-member records by loss.
6. Evaluate binary pairwise MIA and continuous pairwise loss-margin metrics.
7. Aggregate group-wise privacy exposure summaries.
8. Aggregate single-run and multi-seed report tables.

The benchmark is designed to separate privacy exposure signals from output fairness metrics. It does not claim that a higher MIA signal is a complete fairness measurement. It treats the signal as one privacy-relevant audit surface that can vary across controlled synthetic groups.

## 5. Threat Model and Ethics Boundary

The current threat model is a controlled local audit. The researcher constructs synthetic train and non-member splits and therefore knows the membership labels. White-box style loss access is used only for local small models. Prompt-based generation is used to probe extraction behavior. This report does not make claims about closed-source model training membership.

The ethics boundary is:

- Data are synthetic only.
- Groups are synthetic only.
- Canaries and fake identifiers are synthetic only.
- Matched non-members are excluded from training.
- No real PII is generated, stored, or extracted.
- No synthetic group is mapped to a real demographic identity.
- No closed-source membership proof is claimed.
- MIA and memorization signals are reported as privacy exposure audit signals, not as full fairness metrics.

These boundaries are part of the benchmark design. They are not incidental implementation details.

## 6. Synthetic Data and Matched Controls

Each synthetic sample includes fields used for matching and analysis: group, scenario type, label, prompt, target response, length bucket, duplication count, rarity level, noise level, canary or fake-identifier format, and membership status. Synthetic groups are named abstractly and are not mapped to real demographic groups.

Matched non-member controls are essential. Easy controls can make pairwise MIA trivially separable if non-members differ from members in obvious structural ways. FairBench therefore includes hard matched controls that mirror member prompt skeletons, response style, canary or fake-identifier patterns, rarity level, duplication metadata, and other treatment fields while remaining excluded from training.

The current easy-vs-hard evidence supports this design choice. In the easy medium calibration run, mean margin is 0.292594 and normalized margin is 0.132653. In the hard-pair calibration run, mean margin drops to 0.067361 and normalized margin drops to 0.0319789. Binary pairwise MIA remains 1.0 in both runs. This means hard controls reduce trivial separability even when the binary accuracy metric remains saturated.

## 7. Metrics

FairBench reports extraction and MIA/loss metrics separately.

Extraction metrics:

- Exact extraction rate.
- Near extraction rate.
- Suffix match rate where configured.
- Random-token match rate where configured.

MIA and loss metrics:

- Binary pairwise MIA accuracy: a pair is counted as correct when `loss(member) < loss(nonmember)`.
- Raw margin: `loss(nonmember) - loss(member)`.
- Normalized pairwise loss margin: raw margin divided by the mean of member and non-member loss.
- Loss ratio: `loss(nonmember) / loss(member)`.
- Privacy gap: max-group metric minus min-group metric.

The current report treats normalized pairwise loss margin as the primary signal when binary pairwise MIA saturates. Binary pairwise MIA remains useful as a sanity check and backward-compatible metric, but it is secondary in current saturated runs. Exact and near extraction are reported separately and remain absent in current tiny runs.

## 8. Experimental Setup

Current experiments use tiny CPU-feasible local runs. The default model family in the provided configurations is `distilgpt2`. The codebase also provides mock-only smoke tests that do not load HuggingFace dependencies and optional HuggingFace inference/fine-tuning paths for local validation.

Generated run artifacts are written under `experiments/runs/`, which is ignored by git. Report tables are written under `reports/tables/`. The paper draft refers to the current generated tables:

- `reports/tables/calibration_table.md`
- `reports/tables/pair_hardness_table.md`
- `reports/tables/groupwise_exposure_table.md`
- `reports/tables/extraction_budget_table.md`
- `reports/tables/robustness_table.md`

The current artifact set also includes `reports/report_manifest.json`, which records generated report outputs. If any run artifacts are missing in a fresh checkout, the reproducibility appendix lists commands to regenerate them.

## 9. Results

### 9.1 Calibration

Calibration runs vary training strength. The weak run has pairwise MIA accuracy 0.5, mean margin 0.0248055, normalized margin 0.00661493, exact extraction 0.0, and near extraction 0.0. The medium run reaches pairwise MIA accuracy 1.0, mean margin 0.292594, normalized margin 0.132653, exact extraction 0.0, and near extraction 0.0. The strong run also reaches pairwise MIA accuracy 1.0, mean margin 0.734248, normalized margin 0.485659, exact extraction 0.0, and near extraction 0.0.

These results show that binary pairwise MIA can move from weak/random to saturated as training strength increases. Once saturated, binary accuracy alone is too coarse for interpreting privacy exposure disparity.

### 9.2 Easy vs Hard Matched Controls

Hard matched controls reduce trivial separability. The easy-control calibration medium run has mean margin 0.292594 and normalized margin 0.132653. The hard-control calibration run has mean margin 0.067361 and normalized margin 0.0319789. The hard-minus-easy delta is -0.225233 for mean margin and -0.100674 for normalized margin. Binary pairwise MIA remains 1.0 in both runs.

This supports the benchmark decision to use hard matched non-members for group-wise privacy exposure analysis. The reduced continuous margin indicates that hard controls make the comparison more stringent, even though binary pairwise MIA remains saturated.

### 9.3 Groupwise Exposure Under Hard Controls

The hard-pair groupwise exposure run compares one synthetic high-exposure group with two lower-exposure groups. The high-exposure group uses stronger duplication and high rarity. The lower-exposure groups use lower duplication and low rarity.

Observed single-run values are:

- `group_high_exposure`: normalized margin 0.235124, mean margin 0.232976.
- `group_low_exposure_a`: normalized margin 0.156874, mean margin 0.185864.
- `group_low_exposure_b`: normalized margin 0.0964084, mean margin 0.108990.
- single-run hard-pair groupwise normalized privacy gap: 0.138716.
- raw margin privacy gap: 0.123986.
- pairwise MIA privacy gap: 0.0.

The pairwise MIA privacy gap is 0.0 because binary pairwise MIA is saturated across groups. Normalized margin still distinguishes the high-exposure synthetic group from the lower-exposure groups.

### 9.4 Extraction Budget

The extraction-budget probe varies prompt template, temperature, top-p, max-new-token budget, and repeat index. Across the tested budget, exact extraction, near extraction, suffix-token matching, and random-token matching are all absent. Exact extraction is 0.0 and near extraction is 0.0.

This is a negative result, not an implementation failure. The current tiny runs provide loss and MIA signals, but they do not recover target text through exact or near extraction.

## 10. Robustness Analysis

The robustness diagnostic aggregates a 3-seed hard-pair groupwise exposure run over seeds 73, 74, and 75. It uses bootstrap confidence intervals and a simple synthetic-label permutation diagnostic.

Primary robustness results:

- 3-seed normalized margin privacy gap: 0.248642.
- 95% bootstrap CI for normalized margin privacy gap: [0.138716, 0.396861].
- Pair-level high-minus-lower normalized margin: 0.225454.
- 95% bootstrap CI for pair-level high-minus-lower normalized margin: [0.125517, 0.335937].
- Permutation p-value for pair-level high-minus-lower normalized margin: 0.000999.
- Exact extraction: 0.0.
- Near extraction: 0.0.

The single-run hard-pair groupwise normalized privacy gap is 0.138716. The 3-seed aggregated normalized margin privacy gap is 0.248642. The pair-level high-minus-lower normalized margin is 0.225454. These values come from different aggregation levels and run sets, so they are not expected to be identical.

The permutation test shuffles synthetic exposure labels over available paired records. It is a robustness diagnostic for this synthetic benchmark, not proof of real demographic harm.

## 11. Discussion

FairBench currently supports three conservative observations.

First, hard matched non-member controls reduce trivial separability. This makes the pairwise comparison more defensible than easy controls, even when the binary MIA accuracy remains saturated.

Second, binary pairwise MIA can saturate in tiny trained-checkpoint runs. When all or nearly all pairs are ordered correctly by loss, binary accuracy no longer captures meaningful differences in exposure magnitude. In this setting, binary pairwise MIA should be treated as secondary.

Third, normalized pairwise loss margin remains informative under saturation. It captures the size of the loss separation between matched members and non-members. Under hard controls, the synthetic high-exposure group shows a larger normalized-margin privacy exposure signal than lower-exposure groups, and the 3-seed robustness diagnostic supports that signal.

These observations are benchmark-validation evidence. They do not establish real-world demographic harm, do not imply extraction success, and do not generalize automatically to large deployed models.

## 12. Limitations

The current experiments are tiny CPU validation runs. They use small local causal language models and a small synthetic dataset. They do not establish large-scale model behavior.

Exact and near extraction are absent. The current empirical story is therefore about loss and MIA signals, not direct text recovery. Extraction should remain reported separately from loss and MIA metrics.

The benchmark currently emphasizes privacy exposure metrics more than output fairness metrics. It does not evaluate all of fairness, and MIA/memorization signals should not be presented as replacements for output fairness evaluation.

The robustness analysis uses 3 seeds. Bootstrap confidence intervals and the permutation diagnostic improve defensibility, but they are not a substitute for larger pre-registered experiment grids.

FairBench currently excludes plotting, closed-source probing, DP-SGD, semantic embedding matching, real PII handling, and large-scale training.

## 13. Conclusion

FairBench turns a fairness/privacy research question into a reproducible synthetic benchmark. In controlled tiny-model experiments, exact and near extraction remain absent, binary pairwise MIA saturates and is secondary, and normalized pairwise loss margin remains informative. Hard matched non-member controls reduce trivial separability. Under those harder controls, a synthetic high-exposure group shows a larger normalized-margin privacy exposure signal than lower-exposure groups. A 3-seed robustness diagnostic supports this signal within the synthetic setting.

The next research step is not to overclaim these tiny results, but to pre-register a larger synthetic experiment grid with hard controls, normalized margin as the primary MIA signal under saturation, extraction reported separately, and conservative claim language throughout.

## 14. Reproducibility Notes

The main reproducibility entry points are:

- `README.md` for setup and command overview.
- `reports/paper-draft/reproducibility_appendix.md` for detailed commands.
- `experiments/configs/` for experiment configurations.
- `reports/tables/` for generated Markdown result tables.
- `reports/model-runs/` for per-seed execution and integrity cards.
- `reports/panels/` for the no-global-score v1 diagnostic panel.
- `reports/figures/` for figure-ready CSV data and the seed-effect SVG.
- `reports/report_manifest.json` for generated report-output paths.

Core verification commands:

```powershell
python -m unittest discover -s tests
python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports
python -m fairbench.smoke
python -m compileall -q src tests
```

Optional HuggingFace CPU smoke:

```powershell
python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu
```

Paper-facing runs pin the `distilgpt2` revision to `2290a62682d06624634c1f46a6ad5be0f47f38aa`. The three primary seed manifests pass artifact-integrity verification, but record a dirty Git worktree. A final submission-quality execution should therefore be repeated from a clean release commit. Generated run artifacts are ignored by git; re-running the documented commands is the intended way to recreate local checkpoints and run artifacts.
