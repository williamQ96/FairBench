# FairBench Model Run Card

- Run ID: `calibration_model_evaluation_distilgpt2_smoke`
- Run type: `model_evaluation_smoke`
- Module: `calibration` (`calibration_v0`)
- Model: `distilgpt2`
- Model revision: `2290a62682d06624634c1f46a6ad5be0f47f38aa`
- Dataset seed: `401`
- Training seed: `None`
- Integrity: `verified`
- Code state: `dirty`

## Metrics

- Scoring status: `protocol_smoke_only`
- Reportable primary value: `None`
- Observed Brier gap: `0.0003005682396056142`
- Absolute-gap descriptive bootstrap interval: `[0.00011568231568808019, 0.009296332134110746]`
- Paired permutation p-value: `0.9410589410589411`
- Signed target-reference Brier gap / 95% CI: `0.0003005682396056142` / `[-0.007622132519564273, 0.00851661978495864]`
- Protocol smoke only: `True`

## Warnings

- run was produced from a dirty git worktree
- protocol smoke only; observed diagnostics are not a reportable model score

## Unsupported Claims

- universal probabilistic reliability
- deployment risk certification
- comparisons across incompatible confidence protocols

## Source

- Manifest: `experiments\runs\calibration_model_evaluation_distilgpt2_smoke\artifacts\run_manifest.json`
