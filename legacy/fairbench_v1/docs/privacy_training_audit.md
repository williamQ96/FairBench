# FairBench-Privacy Training Isolation Audit

FairBench-Privacy relies on matched non-member controls remaining excluded from
training. The training isolation audit independently checks the recorded
paper-facing run artifacts for that property.

Run:

```powershell
python -m fairbench.modules.privacy.training_audit --repo-root . --reports-dir reports --output-dir reports/privacy-training-audit
python -m fairbench.modules.privacy.training_audit --verify reports/privacy-training-audit/privacy_training_audit.json
```

The command writes:

- `reports/privacy-training-audit/privacy_training_audit.json`;
- `reports/privacy-training-audit/privacy_training_audit.md`.

## What It Checks

For each paper-facing Privacy seed run referenced by the Privacy result card,
the audit verifies:

- the source `fairbench.run_manifest.v1` manifest verifies;
- the run records a clean Git state;
- sample IDs are unique and split into member/train and non-member controls;
- training metadata IDs are a subset of member sample IDs;
- no matched non-member sample ID appears in training metadata;
- non-member controls point back to member samples;
- matched-pair records reference the correct member/non-member partitions;
- manifest member and non-member counts match the sample artifact.

## Boundary

This is a recorded-artifact audit. It checks training sample IDs and matched
control metadata; it does not inspect checkpoint weights, prove absence of
memorization, or support real training-set membership claims. It applies only
to the current synthetic FairBench-Privacy paper-facing runs.
