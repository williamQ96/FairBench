# Privacy Metric Anchor Validation

FairBench-Privacy uses `normalized_margin_privacy_gap` as the current primary
metric because binary pairwise MIA saturates in the tiny hard-control runs. The
metric anchor validation exercises the aggregation path on deterministic
synthetic loss records with known behavior.

Run:

```powershell
python -m fairbench.modules.privacy.runner --output-dir reports/privacy-anchor
```

The command writes:

- `reports/privacy-anchor/privacy_metric_anchor_validation.json`;
- `reports/privacy-anchor/privacy_metric_anchor_validation.md`.

## Anchors

- `balanced_lower_bound`: both groups have identical losses, so the normalized
  margin privacy gap is zero.
- `saturation_margin_signal`: both groups have saturated pairwise MIA, but the
  high-exposure group has the larger normalized margin. This validates why the
  continuous margin remains useful when binary MIA is uninformative.
- `broken_direction_control`: the lower-exposure group has the larger margin.
  The max-minus-min privacy gap remains positive, while the directional
  high-minus-lower diagnostic becomes negative.

This is a metric-direction sanity check, not a model evaluation and not a new
empirical Privacy result.
