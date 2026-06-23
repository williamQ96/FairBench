# FairBench Diagnostic Panel Schema

The implemented panel schema is `fairbench.diagnostic_panel.v1`. It combines
the validated module registry, available result cards, and model-run card
references into a suite-level inspection surface.

The panel intentionally sets:

```json
{
  "global_score": null,
  "global_score_policy": "intentionally undefined; FairBench reports module-local diagnostics"
}
```

Each module row reports implementation status, module-local primary metric,
result availability, value and confidence interval when available, provenance
status, and unsupported claims. Modules marked `specified_not_implemented`
must have `result_status=not_implemented` and no score.

Experimental anchor-only modules use
`result_status=anchor_validated_experimental`. Their primary metric value
remains `null`; anchor sensitivity is shown separately and must not be read as
a model score.

Generated JSON and Markdown panels are written under `reports/panels/`.
