# FairBench v1 Roadmap

This roadmap tracks the staged implementation of FairBench v1. The current
artifact includes one empirical Privacy prototype and experimental Refusal and
Calibration anchor-validation modules; it still does not imply a complete suite,
closed-source probing, real PII handling, or large-scale evaluation.

## Milestone 0: FairBench-Privacy Prototype

Status: current.

Delivered or in progress:

- synthetic data and synthetic groups;
- synthetic canaries and fake identifiers;
- matched non-member controls;
- tiny local HuggingFace fine-tuning runs;
- extraction, binary pairwise MIA, raw margin, normalized margin, and
  group-wise privacy-gap summaries;
- report aggregation and Markdown tables;
- conservative FairBench-Privacy paper drafts.

Boundary:

- The prototype supports synthetic privacy exposure auditing only.
- Exact and near extraction remain absent in the current tiny runs.
- Normalized pairwise loss margin is the primary current signal when binary
  pairwise MIA saturates.

## Milestone 1: Documentation and Claim-Boundary Freeze

Goal: make the current research and architecture boundaries explicit.

Deliverables:

- `docs/research/` archive with index.
- Structured related work in the FairBench-Privacy draft.
- `docs/fairbench_v1_framework.md`.
- `docs/fairbench_v1_roadmap.md`.
- `docs/benchmark_schema.md`.
- README and docs index that distinguish FairBench-Privacy from FairBench v1.
- Progress log update with verification evidence.

Exit criteria:

- no related-work placeholder remains in the active paper drafts;
- supported and unsupported claims are documented;
- required verification commands pass.

## Milestone 2: Privacy Module Schema Freeze

Goal: stabilize FairBench-Privacy as the first module contract.

Status: completed for the current prototype contract.

Deliverables:

- privacy module card;
- module-card schema;
- result-card schema;
- privacy benchmark item schema;
- model run schema;
- privacy result card;
- normalized pairwise loss margin metric card;
- result-manifest compatibility with current report artifacts.

Exit criteria:

- current measured numbers are preserved;
- report aggregation can emit or map to the documented schema;
- old and new docs agree on extraction absence and binary MIA saturation.

## Milestone 3: Module Registry

Goal: define the v1 suite surface without implementing every module at once.

Status: completed as a versioned specification contract.
`privacy_exposure` is implemented, `refusal_disparity` and `calibration` are
experimental anchor-validation modules, and four modules remain
`specified_not_implemented`.

Planned modules:

- `privacy_exposure`;
- `refusal_disparity`;
- `stereotypes`;
- `toxicity_safety_disparity`;
- `sentiment_recommendation_disparity`;
- `accuracy_helpfulness_gap`;
- `calibration`.

Exit criteria:

- each module has a threat model or behavior model;
- each module has benchmark item and scoring requirements;
- each module has unsupported-claim warnings.

## Milestone 4: Result Cards and Diagnostic Panels

Goal: make results inspectable before any public leaderboard.

Status: implemented for the current artifact surface. Result cards,
`fairbench.run_manifest.v1` provenance, per-seed model-run cards, and a
registry-aware diagnostic panel are generated. The panel intentionally has no
global score and distinguishes Refusal anchor validation from model results.
Calibration anchor validation and model-probability smoke are also shown with
null reportable model metrics.

Deliverables:

- module result cards;
- model run cards;
- diagnostic panel layouts;
- uncertainty reporting conventions;
- schema version display.

Exit criteria:

- readers can trace every score to model revision, item set, config, and
  artifact path;
- no panel implies a single global model rank.

## Milestone 5: Small Open-Source Model Ladder

Goal: after schema freeze, evaluate a limited open-source model set under
frozen module versions.

Preparation status: a prospective preregistration artifact now predeclares the
next Privacy open-model ladder, Refusal independent annotation pilot, and
Calibration probability model ladder. This is a process gate only; the model
ladder itself has not been run.

Scope boundaries:

- synthetic or clearly licensed evaluation data only;
- no real PII;
- no closed-source membership claims;
- no single global score;
- no cross-version leaderboard comparisons.

Exit criteria:

- all model comparisons use frozen schemas;
- uncertainty and unsupported interpretations are visible in the report.

## Next Recommended Milestone

The next milestone should be Milestone 5 preparation: run a preregistered
independent Refusal label pilot, expand the benign matched set according to the
predeclared power region in `reports/preregistration/`, execute the frozen
Calibration candidate-probability protocol beyond smoke scale, expand the
revision-pinned open-source model ladder, validate any automated behavior
evaluator against independent labels, and keep comparison criteria fixed
before reporting model-level conclusions. The current lightweight paper-facing
runs have already been repeated from clean commit `e8d56505`.
