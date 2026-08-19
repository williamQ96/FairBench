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
- `docs/module_registry.md`: machine-readable module registry contract and
  honest implemented/planned status semantics.
- `docs/benchmark_schema.md`: benchmark item, model run, scoring, module card,
  and leaderboard panel schema plan.
- `docs/reproducibility_contract.md`: v1 run-manifest provenance, model
  revision, SHA-256 inventory, and verification contract.
- `docs/experiment_config_manifest.md`: paper-facing experiment config hashes
  and source-run config integrity links.
- `docs/study_preregistration.md`: prospective Milestone 5 plan that
  predeclares next-step Privacy, Refusal, and Calibration reporting gates.
- `docs/paper_consistency.md`: automated check that paper-facing numbers and
  boundary language match generated artifacts.
- `docs/module_card_schema.md`: stable module-card schema for current and
  future modules.
- `docs/result_card_schema.md`: stable result-card schema for generated module
  results.
- `docs/anchor_result_card_schema.md`: experimental module anchor-validation
  card contract with no model score.
- `docs/model_run_card_schema.md`: per-execution model, environment, integrity,
  metric, and claim-boundary card contract.
- `docs/diagnostic_panel_schema.md`: registry-aware module panel with no global
  score and explicit unimplemented-module states.
- `docs/figure_artifacts.md`: figure-ready CSV contracts and generated
  seed-effect SVG.
- `docs/metrics/normalized_margin_privacy_gap.md`: formula, aggregation,
  assumptions, failure modes, and interpretation boundary for the current
  Privacy primary metric.
- `docs/metrics/matched_over_refusal_gap.md`: candidate Refusal metric,
  matched-cluster statistics, and interpretation boundary.
- `docs/metrics/matched_brier_score_gap.md`: candidate Calibration metric,
  matched probability scoring, and decomposition boundary.
- `docs/refusal_annotation_protocol.md`: blinded double-annotation,
  agreement, adjudication, and fail-closed release contract for free-text
  Refusal responses.
- `docs/refusal_annotation_protocol_validation.md`: synthetic pass/fail
  validation for Refusal annotation protocol mechanics.
- `docs/refusal_model_generation_protocol.md`: revision-pinned open-model
  response records, chat-template execution, structural diagnostics, and
  unscored annotation handoff.
- `docs/refusal_power_analysis.md`: exact paired-test power assumptions,
  minimum detectable gaps, and prospective sample-size requirements.
- `docs/calibration_model_probability_protocol.md`: answerable matched tasks,
  candidate-normalized next-token probabilities, and smoke-only boundary.
- `docs/claim_evidence_ledger.md`: generated ledger mapping supported,
  unsupported, experimental, and roadmap claims to evidence artifacts.
- `docs/privacy_metric_anchor_validation.md`: deterministic anchor checks for
  the Privacy normalized-margin primary metric.
- `docs/privacy_training_audit.md`: recorded training-metadata isolation audit
  for matched non-member controls in Privacy runs.
- `docs/paper_artifact_manifest.md`: SHA-256 manifest for the paper-facing
  documentation and generated report bundle.
- `docs/submission_readiness_audit.md`: fail-closed audit contract for the
  scoped paper artifact, with explicit suite-completion blockers.
- `docs/modules/fairbench_privacy_module_card.md`: current FairBench-Privacy
  module card.
- `docs/modules/fairbench_refusal_module_card.md`: experimental Refusal
  anchor-validation module card.
- `docs/modules/fairbench_calibration_module_card.md`: experimental
  Calibration anchor-validation module card.
- `docs/gui_demo.md`: local GUI walkthrough for REAL current privacy results
  and MOCK future v1 workflow.
- `reports/result-cards/`: generated machine-readable and human-readable
  Privacy model-result plus Refusal and Calibration anchor-validation cards.
- `reports/privacy-anchor/`: generated Privacy primary-metric anchor
  validation report.
- `reports/privacy-training-audit/`: generated Privacy training-isolation
  report.
- `reports/refusal-annotation/`: generated Refusal annotation protocol
  validation report.
- `reports/preregistration/`: generated prospective study preregistration
  plan for the next FairBench v1 milestone.
- `reports/consistency/`: generated paper-text consistency report.
- `reports/configs/`: generated experiment-config manifest for the
  paper-facing reproduction path.
- `reports/claims/`: generated claim/evidence JSON and Markdown ledger.
- `reports/artifacts/`: generated SHA-256 manifest for paper-facing docs and
  reports.
- `reports/audits/`: generated submission-readiness JSON and Markdown reports
  after running the audit command.

## Claim Boundary

FairBench-Privacy currently supports synthetic group-wise privacy exposure
auditing only. It does not support real PII extraction, real demographic harm
claims, closed-source training-membership proof, or a single-score deployment
safety ranking.
