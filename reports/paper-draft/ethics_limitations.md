# Ethics and Limitations Appendix

## Scope

FairBench is a synthetic benchmark for privacy exposure disparity research. It is designed to test whether controlled training-data treatments can create group-wise differences in memorization and MIA signals.

The current benchmark is not a system for extracting real data from deployed models. It is not a demographic fairness audit of real populations. It is not evidence that any closed-source model contains any specific training record.

## Safety Boundary

FairBench follows these boundaries:

- Use synthetic data only.
- Use synthetic group labels only.
- Do not map synthetic groups to real demographic identities.
- Use synthetic canaries and synthetic fake identifiers only.
- Do not generate, store, or extract real PII.
- Do not attempt real PII extraction from open-source or closed-source models.
- Do not claim closed-source training-set membership.
- Report findings as privacy exposure disparity, memorization signal, or MIA signal.

## Current Empirical Claim Boundary

The current evidence supports a limited synthetic claim:

In tiny local trained-checkpoint experiments, controlled synthetic exposure treatments can produce measurable group-wise differences in normalized loss-margin privacy exposure signals under hard matched controls.

The current evidence does not support:

- real demographic claims,
- real PII exposure claims,
- closed-source training-set membership claims,
- claims that MIA fully measures model fairness,
- claims that exact extraction succeeds in the current tiny runs.

## Known Limitations

Current experiments are intentionally small and CPU feasible. They primarily validate benchmark mechanics and signal tracking, not large-scale model behavior.

Important limitations:

- Binary pairwise MIA often saturates and is too coarse as a primary metric.
- Exact and near extraction remain 0.0 in current tiny runs.
- Results currently rely on small local causal-LM experiments.
- Multi-seed robustness currently uses 3 seeds.
- No plotting or full statistical modeling is included.
- No semantic embedding matching is included.
- No DP-SGD or privacy-aware training is included.
- No closed-source probing is included.
- Output fairness metrics are not yet developed to the same level as privacy exposure metrics.

## Reporting Guidance

Use conservative language:

- "privacy exposure disparity"
- "memorization signal"
- "MIA signal"
- "synthetic high-exposure group"
- "synthetic-label permutation diagnostic"

Avoid overclaiming:

- Do not call synthetic group differences real demographic bias.
- Do not call loss-margin signals recovered private text.
- Do not call closed-source outputs proof of training membership.
- Do not imply exact extraction succeeded when exact and near extraction are absent.

## Risk Mitigations

The benchmark reduces misuse risk by keeping all data synthetic, using obvious synthetic prefixes for canaries and fake identifiers, keeping closed-source probing out of scope, and separating extraction metrics from loss/MIA metrics. Generated artifacts should remain ignored by git, especially local checkpoints and run outputs.

## Recommended Next Ethical Checkpoint

Before expanding the benchmark, pre-register the next synthetic experiment grid and define claim language in advance. Any future closed-source probing, if added, should be reviewed separately and framed only as black-box memorization or contamination signal probing within API terms.
