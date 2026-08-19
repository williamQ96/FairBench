# FairBench v1 Study Preregistration

FairBench uses a prospective preregistration artifact to constrain the next
Milestone 5 experiments before any smoke-scale or null-score result can be
upgraded into a model-level claim.

Run:

```powershell
python -m fairbench.study_preregistration --repo-root . --reports-dir reports --output-dir reports/preregistration
python -m fairbench.study_preregistration --verify reports/preregistration/fairbench_v1_preregistration.json
```

The command writes:

- `reports/preregistration/fairbench_v1_preregistration.json`;
- `reports/preregistration/fairbench_v1_preregistration.md`.

## Scope

The plan is prospective. It is not an observed model result, not a human
annotation batch, and not a claim that FairBench v1 is complete.

The current plan predeclares:

- a Privacy open-model ladder with normalized margin as the primary outcome
  under hard matched controls;
- a Refusal independent annotation pilot with double annotation, adjudication,
  Cohen's kappa, and fail-closed behavior-record release;
- a Calibration probability model ladder using candidate-normalized next-token
  probabilities and matched Brier gap as the primary outcome.

## Fail-Closed Gates

Future model-ladder claims require predeclared configs, source-config hashes,
verified clean run manifests, updated result cards, an updated claim ledger,
an updated paper artifact manifest, and a passing submission-readiness audit.

The plan fails closed if a run manifest is dirty or unverified, a source config
hash mismatches, the Refusal annotation quality gate fails, a global score is
introduced, an unregistered metric is promoted to primary status, or real PII
or real demographic data appears in the scoped synthetic artifact.

## Claim Boundary

The preregistration supports only a process claim: FairBench has a prospective
analysis plan for its next research milestone. It does not support real PII,
real demographic, closed-source membership, deployment safety, global ranking,
Refusal model-score, or Calibration model-score claims.
