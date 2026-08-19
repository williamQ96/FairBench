# Claim Evidence Ledger

FairBench keeps paper claims separate from broader roadmap language. The claim
ledger is a generated JSON/Markdown artifact that maps each current claim to
the result cards, model-run cards, audit output, tables, figures, or appendices
that support it.

Run:

```powershell
python -m fairbench.claim_ledger --repo-root . --reports-dir reports --output-dir reports/claims
```

The command writes:

- `reports/claims/claim_ledger.json`;
- `reports/claims/claim_ledger.md`.

## Semantics

Claim statuses distinguish:

- `supported_current_artifact`: supported by the current scoped artifact;
- `metric_anchor_supported`: supported as a deterministic metric sanity check;
- `training_audit_supported`: supported as a recorded training-metadata
  isolation audit, not as checkpoint-weight inspection;
- `experimental_anchor_supported`: supported only as synthetic anchor
  sensitivity evidence;
- `protocol_validation_supported`: supported as synthetic protocol-mechanics
  validation, not as model or human reliability evidence;
- `prospective_plan_supported`: supported as a prospective preregistration or
  reporting-gate plan, not as observed experimental evidence;
- `consistency_check_supported`: supported as an automated consistency check
  between paper-facing text and generated artifacts;
- `protocol_exercised_unscored`: the protocol ran, but the reportable model
  score remains null;
- `supported_boundary`: a boundary claim, such as audit-ready not meaning
  suite-complete;
- `unsupported_current_artifact`: explicitly not supported by the current
  artifact;
- `roadmap_blocker`: a blocker that prevents claiming FairBench v1 completion.

The ledger is not a new experiment and does not change reported metrics. It is
an evidence index for reviewers and future maintainers.
