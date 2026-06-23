# FairBench-Calibration Anchor Result Card

- Result type: `synthetic_anchor_validation`
- Module status: `experimental`
- Model evaluation: `False`
- Anchor validation passed: `True`
- Artifact integrity: `verified`
- Code state: `clean`

## Anchor Sensitivity

- Perfect lower-bound Brier gap: `0.0`
- Same-accuracy confidence Brier / accuracy / ECE gap: `0.19999999999999987` / `0.0` / `0.39999999999999947`
- Inverted upper-bound Brier gap: `0.9`
- Broken-direction systematic / pair difference: `0.0` / `0.2000000000000001`

## Claim Boundary

- synthetic probability policies only
- no evaluated language model
- Brier gap is not a pure calibration-only decomposition
- fixed-bin ECE is secondary and binning sensitive
- no real demographic or deployment reliability claims
- no global model score

## Limitations

- synthetic probability policies are not evaluated language models
- Brier score is not a pure calibration-only decomposition
- fixed-bin ECE is sample-size and binning sensitive
- two synthetic groups and three abstract domains only
