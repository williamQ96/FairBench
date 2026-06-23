# Paper Consistency Check

FairBench keeps generated result artifacts as the source of truth for paper
numbers and claim boundaries. The paper consistency check verifies that
paper-facing text still matches those artifacts.

Run:

```powershell
python -m fairbench.paper_consistency --repo-root . --reports-dir reports --output-dir reports/consistency
python -m fairbench.paper_consistency --verify reports/consistency/paper_consistency.json
```

The command writes:

- `reports/consistency/paper_consistency.json`;
- `reports/consistency/paper_consistency.md`.

## What It Checks

The check compares high-value paper statements against authoritative artifacts:

- Privacy primary metric value and bootstrap interval;
- exact and near extraction absence;
- easy-control and hard-control diagnostic margins;
- Refusal and Calibration null model-score boundaries;
- diagnostic panel global-score absence;
- FairBench v1 incomplete status;
- prospective Milestone 5 preregistration wording;
- unsupported real-PII, real-demographic, closed-source, and global-rank
  claim boundaries.

## Boundary

This is a consistency check only. It does not add experiments, broaden
supported claims, validate human labels, or complete FairBench v1. A failing
check means paper-facing text should be corrected or regenerated before the
artifact is treated as paper-ready.
