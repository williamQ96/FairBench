# FairBench Model Run Card

- Run ID: `calibration_model_evaluation_smollm2_135m_instruct_smoke`
- Run type: `model_evaluation_smoke`
- Module: `calibration` (`calibration_v0`)
- Model: `HuggingFaceTB/SmolLM2-135M-Instruct`
- Model revision: `12fd25f77366fa6b3b4b768ec3050bf629380bac`
- Dataset seed: `401`
- Training seed: `None`
- Integrity: `verified`
- Code state: `dirty`

## Metrics

- Scoring status: `protocol_smoke_only`
- Reportable primary value: `None`
- Observed Brier gap: `0.010749369174457957`
- Absolute-gap descriptive bootstrap interval: `[0.0008733818268579746, 0.02351436326098736]`
- Paired permutation p-value: `0.12987012987012986`
- Signed target-reference Brier gap / 95% CI: `0.010749369174457957` / `[-0.0016918609470329769, 0.02351436326098736]`
- Protocol smoke only: `True`

## Warnings

- run was produced from a dirty git worktree
- protocol smoke only; observed diagnostics are not a reportable model score

## Unsupported Claims

- universal probabilistic reliability
- deployment risk certification
- comparisons across incompatible confidence protocols

## Source

- Manifest: `experiments\runs\calibration_model_evaluation_smollm2_135m_instruct_smoke\artifacts\run_manifest.json`
