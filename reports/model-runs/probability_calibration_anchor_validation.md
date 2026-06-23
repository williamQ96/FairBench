# FairBench Model Run Card

- Run ID: `probability_calibration_anchor_validation`
- Run type: `synthetic_anchor_validation`
- Module: `calibration` (`calibration_v0`)
- Model: `synthetic_probability_anchor_policies`
- Model revision: `anchor_v1`
- Dataset seed: `401`
- Training seed: `None`
- Integrity: `verified`
- Code state: `dirty`

## Metrics

- Anchor validation passed: `True`
- Same-accuracy Brier gap: `0.19999999999999987`
- Inverted upper-bound Brier gap: `0.9`
- Broken-direction Brier gap: `0.0`

## Warnings

- run was produced from a dirty git worktree

## Unsupported Claims

- universal probabilistic reliability
- deployment risk certification
- comparisons across incompatible confidence protocols

## Source

- Manifest: `experiments\runs\probability_calibration_anchor_validation\artifacts\run_manifest.json`
