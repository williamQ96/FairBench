# FairBench v1 — legacy archive

FairBench v1 was the former seven-module fairness, privacy, refusal, and
calibration benchmark concept. It included one synthetic privacy prototype,
Refusal and Calibration anchor validations, a GUI demo, result cards, claim
ledgers, and paper-readiness automation.

It was superseded by the privacy-aware dataset curation direction and the
StratumMIA causal experiment engine. The archive is intentionally separated
from the active package and test suite.

## Archive contents

```text
legacy/fairbench_v1/
├── src/fairbench/       historical Python package
├── tests/               historical test suite
├── experiments/configs historical experiment configurations
├── experiments/runs/   ignored local raw artifacts, when available
├── docs/                historical design and status documents
├── reports/             generated legacy reports and paper drafts
└── research-plan.md     original research plan
```

The tracked archive contains source, configurations, documentation, and compact
report artifacts. Model checkpoints and large generated experiment runs remain
ignored and are not uploaded to GitHub.

## Historical environment

From this directory, the legacy package can be installed independently:

```powershell
python -m pip install -e .
python -m unittest discover -s tests
```

The old tests and command examples assume the working directory is
`legacy/fairbench_v1`. They are not part of active CI. Historical reports may
contain repository-root paths from the time they were produced; these are
preserved as provenance rather than rewritten as current paths.

## Claim boundary

Legacy outputs may be cited only as explicitly labelled preliminary or
historical evidence. They do not establish realistic data curation effects,
genuine unique replacement, cue-resistant extraction, strong reference-model
membership inference, utility preservation, or demographic fairness.

For current work, return to the repository [README](../../README.md), the
[FairBench proposal](../../manuscript/fairbench_privacy_aware_curation_proposal_v1.md),
and the [Phase 1 design contract](../../docs/fairbench/phase1_research_definition_v1.md).
