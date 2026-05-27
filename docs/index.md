# FairBench Documentation Index

## Current Prototype

- `research-plan.md`: project research plan and scope boundaries.
- `docs/progress.md`: running implementation, reporting, and verification log.
- `docs/ethics.md`: synthetic-data and safety boundary notes.
- `docs/threat-model.md`: controlled local audit threat model.

## Research Archive

- `docs/research/index.md`: archive map and supported/unsupported claims.
- `docs/research/fairbench_privacy_literature_review.md`: concise
  FairBench-Privacy deep-research review.
- `docs/research/fairbench_framework_literature_review.md`: extended
  privacy-auditing literature review used for paper convergence and framework
  design boundaries.

## Paper Drafts and Tables

- `reports/paper-draft/fairbench_paper_draft_en.md`: primary English
  FairBench-Privacy paper draft.
- `reports/paper-draft/fairbench_paper_draft_zh.md`: Chinese companion draft.
- `reports/paper-draft/fairbench_workshop_draft.md`: shorter workshop working
  draft.
- `reports/paper-draft/reproducibility_appendix.md`: command and artifact
  appendix.
- `reports/paper-draft/results_summary.md`: generated results summary.
- `reports/tables/`: generated Markdown tables.

## FairBench v1 Framework

- `docs/fairbench_v1_framework.md`: suite mission, module map, anchor
  validation strategy, scoring philosophy, and leaderboard cautions.
- `docs/fairbench_v1_roadmap.md`: staged migration path from FairBench-Privacy
  to the broader v1 suite.
- `docs/benchmark_schema.md`: benchmark item, model run, scoring, module card,
  and leaderboard panel schema plan.
- `docs/module_card_schema.md`: stable module-card schema for current and
  future modules.
- `docs/result_card_schema.md`: stable result-card schema for generated module
  results.
- `docs/modules/fairbench_privacy_module_card.md`: current FairBench-Privacy
  module card.
- `docs/gui_demo.md`: local GUI walkthrough for REAL current privacy results
  and MOCK future v1 workflow.
- `reports/result-cards/`: generated machine-readable and human-readable
  FairBench-Privacy result cards.

## Claim Boundary

FairBench-Privacy currently supports synthetic group-wise privacy exposure
auditing only. It does not support real PII extraction, real demographic harm
claims, closed-source training-membership proof, or a single-score deployment
safety ranking.
