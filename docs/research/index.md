# FairBench Research Archive

This directory archives the two current deep-research reports used for the
FairBench documentation and paper-convergence milestone. The reports are source
material, not submission-ready bibliography files.

## Archived Reports

### `fairbench_privacy_literature_review.md`

Source file: `C:\Users\izayo\Downloads\deep-research-report (5).md`
SHA256: `44EAC74DE7D6F623F2738F478AC55E7CD36A38C47138B0027848618EE10A07E8`

Original title: `FairBench-Privacy Deep Research Review`

Coverage:

- FairBench-Privacy novelty assessment.
- Language-model memorization and extraction literature.
- Canary and controlled-secret audit precedents.
- Membership inference and continuous loss-based scoring.
- Group-wise privacy risk and privacy/fairness interaction literature.
- Matched controls, hard negatives, and confounding risks.
- Publishability and conservative paper-framing recommendations.

Use it for:

- Structuring the FairBench-Privacy paper related-work section.
- Keeping the novelty claim at the benchmark/protocol level.
- Explaining why exact extraction remains a separate endpoint.
- Defending hard matched controls and normalized pairwise loss margin as a
  benchmark-native statistic.

It supports:

- FairBench-Privacy is a controlled synthetic privacy-audit benchmark.
- The strongest novelty is the combination of synthetic subgroup anchors, hard
  matched non-member controls, and continuous pairwise scoring.
- Binary pairwise MIA may be too coarse under saturation.
- Current results should be framed as workshop-scope prototype evidence.

It does not support:

- A claim that FairBench introduces a new privacy attack.
- A real demographic fairness or harm claim.
- A real PII extraction claim.
- Closed-source model training-membership proof.
- Broad generalization from tiny local runs to frontier-scale pretraining.

### `fairbench_framework_literature_review.md`

Source file: `C:\Users\izayo\Downloads\deep-research-report (6).md`
SHA256: `40B50D355539D5BF63FC3A83A145AB3C52680E7C71B88257845A6033804EEA57`

Original title: `FairBench-Privacy in the Privacy Auditing Literature`

Coverage:

- Extended privacy-auditing literature review.
- Direct answers to key questions about memorization, extraction, canaries,
  MIA, loss/perplexity/likelihood signals, subgroup leakage, fairness/privacy,
  matched controls, synthetic anchors, and small-model risk.
- Comparison of FairBench-Privacy against prior work.
- Novelty map and recommended future validation sequence.
- Benchmark-methodology implications for a broader FairBench suite.

Use it for:

- Building the longer related-work spine for FairBench-Privacy.
- Deriving claim boundaries for the broader FairBench v1 framework.
- Designing benchmark documentation that separates modules, metrics, and
  unsupported interpretations.
- Explaining why a leaderboard should use diagnostic panels, uncertainty, and
  caveats rather than a single aggregate score.

It supports:

- Treating FairBench-Privacy as one module in a broader benchmark family.
- Using synthetic anchors as validation tools when the claim is benchmark
  responsiveness, not real-world prevalence.
- Separating extraction, membership inference, and continuous exposure scores.
- Requiring matched-control and confound checks before stronger claims.

It does not support:

- Claiming a finished full FairBench v1 benchmark suite already exists.
- Adding new experiment results to the current paper.
- Treating normalized pairwise loss margin as a standardized field-wide metric.
- Ranking open-source models with a single global score.

## Citation and Metadata Caution

The archived reports contain deep-research citation markers from their original
generation environment. Those markers preserve the reports as received, but
they are not final bibliography metadata. Any submission version should verify
authors, titles, venues, years, and URLs from primary sources.

The hashes above were checked against the uploaded files on 2026-05-27 to
confirm the archive copies are byte-identical to the current uploaded reports.

No missing citation metadata has been fabricated in this archive. Where the
reports infer an open gap, use cautious wording such as "appears underexplored"
or "we did not find a standard benchmark combining these ingredients" rather
than universal first-ever claims.

## Supported Claim Boundary

The archive supports this consolidated framing:

> FairBench-Privacy is a controlled synthetic benchmark and audit protocol for
> measuring group-wise privacy exposure disparity in language models under hard
> matched non-member controls. Its current evidence supports normalized
> pairwise loss margin as the primary signal when binary pairwise MIA saturates,
> while exact and near extraction remain absent in the tiny local runs.

The archive does not support claims about real PII, real demographic groups,
closed-source training-set membership, extraction success, or deployment-level
model safety.
