# FairBench-Privacy Training Isolation Audit

- Generated at: `2026-06-23T21:10:21Z`
- Schema: `fairbench.privacy_training_audit.v1`
- Valid: `True`
- Run count: `3`
- Failed run count: `0`
- Leaked matched non-member train IDs: `0`

## Runs

| run | status | members | non-members | train ids | matched pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| groupwise_exposure_hard_pairs_seed_73 | pass | 6 | 6 | 6 | 6 |
| groupwise_exposure_hard_pairs_seed_74 | pass | 6 | 6 | 6 | 6 |
| groupwise_exposure_hard_pairs_seed_75 | pass | 6 | 6 | 6 | 6 |

## Claim Boundary

- audits recorded training sample IDs and matched-control metadata
- does not inspect checkpoint weights or prove absence of memorization
- synthetic Privacy runs only

## Reproduction

```powershell
python -m fairbench.modules.privacy.training_audit --repo-root . --reports-dir reports --output-dir reports/privacy-training-audit
python -m fairbench.modules.privacy.training_audit --verify reports/privacy-training-audit/privacy_training_audit.json
```
