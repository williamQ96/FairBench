# FairBench Anchor Result Card Schema

Anchor result cards describe controlled sensitivity validation for an
experimental module. They are not model result cards. The implemented schema
is `fairbench.anchor_result_card.v1`.

Required surfaces:

- module, module-version, run, and result-card identity;
- `result_type=synthetic_anchor_validation`;
- `model_evaluation=false`;
- candidate primary metric name with `primary_metric_value=null`;
- validation pass/fail;
- lower-bound, upper-bound, broken-label, and module-specific diagnostic
  anchor results;
- artifact integrity and Git code state;
- claim boundaries, limitations, source paths, and reproduction commands.

Diagnostic panels must render an anchor card as
`anchor_validated_experimental`, never as an available model score.
