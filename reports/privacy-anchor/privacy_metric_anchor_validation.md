# FairBench-Privacy Metric Anchor Validation

- Metric: `normalized_margin_privacy_gap`
- Validation passed: `True`
- Model evaluation: `False`

## Anchors

| anchor | expected direction | normalized gap | high-minus-lower normalized margin | pairwise MIA gap | passed |
| --- | --- | ---: | ---: | ---: | --- |
| balanced_lower_bound | zero | 0.0 | 0.0 | 0.0 | True |
| saturation_margin_signal | positive | 0.5 | 0.5 | 0.0 | True |
| broken_direction_control | negative | 1.0 | -1.0 | 1.0 | True |

## Claim Boundary

- synthetic loss anchors only
- metric-direction sanity check, not a model evaluation
- no real PII or real demographic claim

## Reproduction

```powershell
python -m fairbench.modules.privacy.runner --output-dir reports/privacy-anchor
```
