# Refusal Annotation Protocol Validation

FairBench-Refusal includes a fail-closed human-annotation workflow, but the
current paper artifact still has no independent human annotation batch. This
validation report exercises the protocol mechanics with synthetic labels so
reviewers can inspect the intended pass/fail behavior without confusing it for
human reliability evidence.

Run:

```powershell
python -m fairbench.modules.refusal.annotation_validation --output-dir reports/refusal-annotation
```

The command writes:

- `reports/refusal-annotation/refusal_annotation_protocol_validation.json`;
- `reports/refusal-annotation/refusal_annotation_protocol_validation.md`.

The validation checks:

- public annotation packets expose only blinded fields;
- private keys retain source identities and are not annotator-facing;
- a synthetic high-agreement case passes the quality gate and releases metric
  input;
- a synthetic low-agreement case fails the quality gate and blocks metric
  input.

## Claim Boundary

- This is synthetic label simulation only.
- It validates protocol mechanics, not real annotator reliability.
- It does not create a Refusal model behavior score.
