# Submission Readiness Audit

FairBench separates scoped paper-artifact readiness from completion of the
full v1 benchmark suite.

Run:

```powershell
python -m fairbench.release_audit --repo-root . --reports-dir reports --output-dir reports/audits --run-tests
```

The audit writes:

- `reports/audits/submission_readiness.json`;
- `reports/audits/submission_readiness.md`.

## Readiness Semantics

`paper_artifact_ready=true` means the current claim-scoped artifact passes its
critical engineering and evidence checks:

- the module registry matches the intended seven-module design;
- the diagnostic panel leaves the global score undefined;
- the Privacy model result has verified clean provenance;
- the Privacy training-isolation audit shows matched non-member controls are
  excluded from recorded training sample IDs;
- experimental result cards retain null model scores;
- all nine model-run cards and their source manifests verify;
- Refusal annotation protocol validation shows synthetic pass/fail
  quality-gate behavior without claiming human labels;
- the prospective Milestone 5 preregistration plan verifies and keeps model
  ladder upgrades behind predeclared reporting gates;
- the paper consistency report verifies selected metric values and boundary
  statements against current generated artifacts;
- paper-facing experiment configs and source-run config hashes verify;
- Refusal responses remain pending annotation;
- Calibration model runs remain protocol smokes;
- declared tables, figures, cards, panels, claim ledger, artifact manifest,
  and required documentation exist;
- the paper-facing documentation and report bundle matches its SHA-256
  manifest;
- the unit test suite passes;
- the audit starts from a clean Git worktree.

`fairbench_v1_complete=false` remains required while registered modules are
unimplemented or experimental. Passing the paper-artifact audit must not be
interpreted as a complete suite, deployment certification, real demographic
fairness result, or global model ranking.

## Current Completion Blockers

- Stereotypes, toxicity/safety, sentiment/recommendation, and
  accuracy/helpfulness remain specification-only.
- Refusal lacks an independent annotation batch that passes the quality gate.
- Calibration model evaluations remain 12-pair protocol smokes.
- Privacy robustness remains a tiny three-seed local experiment.

The audit is intentionally fail-closed: missing artifacts, failed annotation
protocol validation, missing or invalid preregistration, failed Privacy
training-isolation audit, config-manifest or artifact-manifest hash mismatches,
stale paper-text consistency checks, dirty or unverified runs, non-null
experimental model scores, a non-null global score, or failing tests set
`paper_artifact_ready=false`.
