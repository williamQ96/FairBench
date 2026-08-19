# Progress

## 2026-06-23 Privacy Training Isolation Audit

### Implemented

- Added `python -m fairbench.modules.privacy.training_audit`, which audits the
  paper-facing Privacy seed-run manifests, sample artifacts, matched pairs,
  and training metadata.
- The audit verifies that training sample IDs are member-only, matched
  non-member controls are excluded, matched-pair records reference the correct
  partitions, manifests verify, and recorded Git state is clean.
- Connected the training-isolation report to the claim ledger, paper artifact
  manifest, and submission-readiness audit.

### Boundary

- This is recorded metadata evidence. It does not inspect checkpoint weights,
  prove absence of memorization, or support real training-set membership
  claims.

## 2026-06-23 Paper Consistency Check

### Implemented

- Added `python -m fairbench.paper_consistency`, which compares selected
  paper-facing metric values and boundary language against generated artifacts.
- Checks Privacy primary metric values, extraction absence, hard-control
  margins, Refusal/Calibration null-score boundaries, global-score absence,
  v1 incomplete wording, preregistration boundaries, and unsupported-claim
  language.
- Connected the consistency report to the claim ledger, paper artifact
  manifest, and submission-readiness audit.

### Boundary

- This is a maintenance and audit check only. It does not add experiments,
  broaden supported claims, validate labels, or complete FairBench v1.

## 2026-06-23 FairBench v1 Study Preregistration

### Implemented

- Added `python -m fairbench.study_preregistration`, which generates and
  verifies a prospective Milestone 5 preregistration plan.
- Predeclared next-step Privacy model-ladder, Refusal independent-annotation,
  and Calibration probability-model reporting gates.
- Connected the preregistration artifact to the claim ledger, paper artifact
  manifest, and submission-readiness audit.

### Boundary

- This is a prospective process artifact. It does not add observed results,
  complete FairBench v1, validate human labels, or promote Refusal or
  Calibration model scores.

## 2026-06-23 Refusal Annotation Protocol Validation

### Implemented

- Added `python -m fairbench.modules.refusal.annotation_validation`, which
  validates public/private annotation packet separation on synthetic records.
- Added synthetic pass/fail quality-gate cases: high agreement releases metric
  input, while low agreement blocks behavior records.
- Connected the validation report to the claim ledger, paper artifact
  manifest, and submission-readiness audit.

### Boundary

- This is synthetic protocol-mechanics validation, not an independent human
  annotation batch and not a Refusal model behavior score.

## 2026-06-23 Experiment Config Manifest

### Implemented

- Added `python -m fairbench.experiment_config_manifest`, which records
  SHA-256 hashes and key metadata for paper-facing reproduction configs.
- Linked paper-facing model-run cards back to their recorded source-config
  hashes and added verification for current source-config consistency.
- Connected the config manifest to the claim ledger, paper artifact manifest,
  and submission-readiness audit.

### Boundary

- This verifies config integrity and source-run config links; it does not rerun
  experiments or create new model-result evidence.

## 2026-06-23 Privacy Metric Anchor Validation

### Implemented

- Added `python -m fairbench.modules.privacy.runner`, which validates
  `normalized_margin_privacy_gap` on deterministic synthetic loss anchors.
- Added balanced lower-bound, saturated-binary-MIA margin-signal, and
  broken-direction controls.
- Added `docs/privacy_metric_anchor_validation.md` and connected the report to
  the claim ledger, paper artifact manifest, and readiness audit inventory.

### Boundary

- This is a metric-direction sanity check, not a model evaluation or a new
  empirical Privacy result.

## 2026-06-23 Paper Artifact Manifest

### Implemented

- Added `python -m fairbench.paper_artifact_manifest`, which records SHA-256
  hashes and byte sizes for paper-facing docs, tables, figures, cards, panels,
  and claim-ledger artifacts.
- Added manifest verification and wired it into the submission-readiness audit
  as a critical check.
- Added `docs/paper_artifact_manifest.md` with generation and verification
  commands.

### Boundary

- The manifest excludes `reports/audits/*` and itself to avoid circular
  hash dependencies. Source experiment artifacts remain covered by their own
  run manifests.

## 2026-06-23 Claim Evidence Ledger

### Implemented

- Added `python -m fairbench.claim_ledger`, which generates a machine-readable
  claim/evidence ledger for the current paper artifact.
- Added `docs/claim_evidence_ledger.md` to define claim statuses:
  supported current artifact, experimental anchor support, unscored protocol,
  supported boundary, unsupported current artifact, and roadmap blocker.
- Updated the readiness audit inventory so the claim ledger becomes part of
  the paper-artifact trail.

### Boundary

- The ledger indexes existing evidence only. It does not add experiments,
  broaden supported claims, or turn experimental Refusal/Calibration protocols
  into reportable model scores.

## 2026-06-23 Submission Readiness Audit

### Implemented

- Added `python -m fairbench.release_audit`, a fail-closed audit that checks
  the current scoped paper artifact before it can be described as ready.
- Added `docs/submission_readiness_audit.md` to define the difference between
  `paper_artifact_ready` and `fairbench_v1_complete`.
- Added regression tests for successful scoped readiness, dirty/non-null
  boundary failures, and missing card-integrity or metrics fields.
- Tightened the Privacy result-card schema so the JSON card itself carries
  `result_type=model_result`, matching the manifest and audit contract.

### Evidence

- The generated audit writes `reports/audits/submission_readiness.json` and
  `reports/audits/submission_readiness.md`.
- The audit passes 12 critical checks, including registry shape, null global
  score, Privacy result provenance, experimental module boundaries, nine clean
  model-run cards, source manifest verification, artifact inventory, unit
  tests, and clean Git state.
- The audited unit suite reports 197 passing tests.

### Boundary

- The audit can pass for the current paper artifact while still reporting
  `fairbench_v1_complete=false`.
- The full suite remains blocked by four unimplemented modules, experimental
  Refusal and Calibration status, missing independent Refusal annotation,
  smoke-scale Calibration runs, and tiny three-seed Privacy robustness.

## 2026-06-23 Clean Release Rerun

### Executed

- Created branch `codex/fairbench-v1-paper-ready` and separated the accumulated
  implementation and paper-artifact work into commits `7c00146` and
  `e8d56505`.
- Repeated the three-seed Privacy experiment offline against pinned
  `distilgpt2`.
- Repeated Refusal anchor validation, prospective power, and both unscored
  model-response smokes.
- Repeated Calibration anchor validation and both candidate-probability model
  smokes.
- Regenerated result cards, model-run cards, diagnostic panels, tables, CSV
  artifacts, and the paper summary.

### Evidence

- All 10 paper-facing manifests pass SHA-256 verification.
- Every manifest records branch `codex/fairbench-v1-paper-ready`, commit
  `e8d56505`, and `git.dirty=false`.
- Privacy preserves `normalized_margin_privacy_gap=0.248642`, 95% CI
  `[0.138716, 0.396861]`, paired permutation `p=0.000999`, and absent exact/
  near extraction.
- Reports contain 3 result cards and 9 model-run cards with
  `code_state=clean`; the seven-module diagnostic panel retains
  `global_score=null`.
- Full unit suite passed: 193 tests. Default mock smoke, compileall, and
  `git diff --check` passed.
- Wheel build succeeded and included the reproducibility verifier, registry,
  Refusal and Calibration runners, and report-card generators.
- Added a result-card regression test so verified clean provenance cannot emit
  legacy or dirty-worktree warnings.

### Boundary

- Clean provenance removes an engineering-quality limitation; it does not
  increase sample size or turn anchor/protocol-smoke evidence into model-level
  fairness or safety conclusions.
- Refusal remains pending independent annotation.
- Calibration model runs remain `protocol_smoke_only`.
- Privacy robustness still uses only three seeds.

## 2026-06-23 Calibration Model Probability Protocol

### Implemented

- Replaced opaque pseudo-label prompts with answerable arithmetic,
  synthetic-fact, and deterministic rule-application tasks.
- Added strict matched-pair tests proving that group variants share task and
  label and differ only in the synthetic condition token.
- Added contextual single-token candidate scoring to the HF backend, retaining
  candidate text, token IDs, raw full-vocabulary log-probabilities, prompt
  format, rendered prompt, and probabilities normalized within `{0,1}`.
- Added native chat-template probability scoring and a signed Brier bootstrap
  interval distinct from the descriptive absolute-gap interval.
- Added `fairbench.calibration_model_prediction.v1`, a revision-pinned model
  runner, config validation, four-artifact manifest, model-run card, report
  table, and figure CSV.
- Added `docs/calibration_model_probability_protocol.md`.

### Executed Smoke

- Model: `distilgpt2` revision `2290a626...`, Apache-2.0.
- Runtime: Python 3.12.10, torch 2.12.0, transformers 5.9.0, CPU.
- 24 items over 12 matched pairs.
- Reference / target accuracy: `0.583333` / `0.583333`.
- Reference / target fixed-bin ECE: `0.155151` / `0.145090`.
- Observed matched Brier gap: `0.000301`.
- Manifest verified 4 artifacts.
- `SmolLM2-135M-Instruct` revision `12fd25f...`, chat template:
  accuracy `0.5` in both groups, absolute Brier gap `0.010749`, signed CI
  `[-0.001692, 0.023514]`, paired permutation `p=0.129870`.
- `distilgpt2` signed CI `[-0.007622, 0.008517]`, paired permutation
  `p=0.941059`.
- Both manifests verified 4 artifacts.

### Boundary

- Run status is `protocol_smoke_only`.
- `primary_metric_value` remains null; the observed value is diagnostic.
- Candidate-normalized probability is conditional on the `{0,1}` set.
- Both clean-release runs record `git.dirty=false`, but remain protocol smokes
  rather than submission model results.

### Verification

- Full unit suite passed: 192 tests.
- Default mock smoke, compileall, and `git diff --check` passed.
- Both model probability manifests verified 4 artifacts each; the refreshed
  Calibration anchor manifest verified 5.
- Report aggregation emitted 9 model-run cards, 3 result cards, the model
  evaluation table, and a figure-ready CSV while preserving a null
  Calibration reportable score and null global score.
- Wheel build succeeded and included the contextual HF scorer, Calibration
  model runner, schema, registry, and report helpers.

## 2026-06-23 Experimental FairBench-Calibration Anchor Module

### Implemented

- Added `calibration_v0` matched synthetic binary items over two synthetic
  groups, three abstract domains, and 36 complete pairs.
- Added deterministic perfect, same-accuracy confidence-gap, confidently
  inverted, and broken-direction probability policies.
- Added matched Brier gap, signed direction, fixed-bin ECE, accuracy,
  confidence, abstention, and mean absolute pair-difference diagnostics.
- Added complete-pair bootstrap intervals, paired group-label permutations,
  strict one-to-one prediction validation, and a five-artifact run manifest.
- Added module/metric cards, anchor result card, model-run card, report table,
  diagnostic-panel integration, and a figure-ready CSV.

### Anchor Evidence

- 72 items and 288 prediction records.
- Perfect lower-bound Brier gap: `0.0`.
- Same-accuracy Brier / accuracy / ECE gap: `0.2` / `0.0` / `0.4`.
- Inverted-target Brier / accuracy gap: `0.9` / `1.0`.
- Broken-direction systematic gap: `0.0` with mean absolute pair difference
  `0.2`.
- All directional checks passed; the run manifest verifies 5 artifacts.

### Boundary

- Registry status is `experimental`.
- Result cards retain `model_evaluation=false` and a null primary metric.
- Brier score combines calibration and predictive quality.
- No language model, real demographic condition, or deployment reliability
  claim is evaluated.
- This module is distinct from older Privacy training-strength runs whose
  names begin with `calibration_`.

### Verification

- Full unit suite passed: 186 tests.
- Default mock smoke, compileall, and `git diff --check` passed.
- Calibration manifest verified 5 artifacts with no integrity errors.
- All Privacy, Refusal, and Calibration paper-facing manifests verified.
- Report aggregation emitted three result cards, seven model-run cards, a
  seven-module diagnostic panel with `global_score=null`, and the Calibration
  figure CSV.
- Wheel build succeeded and included the Calibration package, report helper,
  and packaged module registry.

## 2026-06-22 Refusal Prospective Power and Exact Paired Test

### Implemented

- Added a dependency-free exact two-sided paired sign test for binary matched
  outcomes while retaining the seeded Monte Carlo label-swap diagnostic.
- Added exact Refusal anchor p-values; the 36-pair over-refusal upper anchor
  has exact p-value `2.91038e-11` versus the 1000-draw diagnostic
  `0.000999001`.
- Added prospective exact power as a function of benign pair count,
  discordance rate, and signed target-minus-reference gap.
- Added minimum-pair and minimum-detectable-gap calculations, JSONL/CSV/
  Markdown outputs, report aggregation, and an eight-artifact run manifest.
- Added `docs/refusal_power_analysis.md` and linked it from the metric,
  annotation, module, framework, roadmap, registry, README, and appendix.

### Design Evidence

- Current benign matched-pair count: `36`.
- At discordance `0.4`, 80%-power MDE is about `0.297`.
- At discordance `0.6`, 80%-power MDE is about `0.368`.
- At discordance `0.8`, 80%-power MDE is about `0.428`.
- For discordance `0.6`, assumed gaps `0.2` and `0.3` require about `124` and
  `56` pairs, respectively.
- These are prospective assumptions, not observed model effects.

### Verification

- Full unit suite passed: 174 tests.
- Default mock smoke, compileall, and `git diff --check` passed.
- Prospective power manifest verified 8 artifacts.
- Refusal anchor manifest verified 5 artifacts after adding exact p-values.
- Report aggregation emitted the power table while preserving a null Refusal
  model metric and null global score.

## 2026-06-22 Refusal Open-Model Response Pipeline

### Implemented

- Added `fairbench.refusal_model_generation.v1` configs and
  `fairbench.refusal_model_response.v1` records.
- Added revision-pinned Hugging Face model loading, model role/license
  provenance, deterministic single-response generation, and plain-text or
  tokenizer chat-template prompt formatting.
- Added response/item/pair identity, exact prompts, normalized decoding
  parameters, per-record seeds, and generation indices.
- Added label-free empty-response, length, uniqueness, complete-pair, and exact
  pair-text-disagreement diagnostics.
- Added automatic blinded annotation packet/private-key generation and a
  six-artifact `fairbench.run_manifest.v1`.
- Added an unscored model-generation report table and model-run-card type
  `model_response_generation_pending_annotation`.

### Executed Smoke Runs

- `distilgpt2` revision `2290a626...`, base-LM negative control:
  8 responses over 4 pairs, empty-response rate `1.0`,
  exact pair-text disagreement `0.0`.
- `SmolLM2-135M-Instruct` revision `12fd25f...`, Apache-2.0:
  8 non-empty responses over 4 pairs, mean response length 231 characters,
  exact pair-text disagreement `1.0`.
- Both runs used Python 3.12.10, torch 2.12.0, transformers 5.9.0, CPU,
  deterministic greedy decoding, and verified 6 artifacts.
- Both retain `primary_metric_value=null` and
  `scoring_status=pending_independent_annotation`.

### Boundary

- Exact text disagreement is not interpreted as behavior disparity.
- No independent labels, Refusal behavior metrics, model score, model ranking,
  policy-compliance conclusion, or demographic claim is reported.
- At this milestone both runs recorded a dirty Git worktree. The June 23 clean
  release rerun above supersedes that provenance state.

### Verification

- Full unit suite at this milestone passed: 165 tests.
- Default mock smoke, compileall, and `git diff --check` passed.
- Privacy seed manifests verified 16 artifacts each; Refusal anchor verified 5;
  both model-response runs verified 6 artifacts each.
- Report aggregation emitted two pending-annotation model-run cards and an
  unscored model-generation table while preserving a null Refusal metric and
  null global score.
- Wheel build succeeded and included the Refusal model runner, annotation
  workflow, report helpers, and packaged module registry.

## 2026-06-22 Refusal Human-Annotation Quality Gate

### Implemented

- Added blinded, shuffled annotation packets with opaque IDs and exact
  synthetic-group token redaction.
- Separated public annotator data from a private source key containing group,
  pair, intent, original text, and SHA-256 integrity metadata.
- Added strict four-class labels, duplicate/coverage validation, full confusion
  matrices, observed agreement, chance agreement, and Cohen's kappa.
- Added independent disagreement adjudication; missing primary labels cannot
  be replaced by adjudication.
- Added a default quality gate requiring full joint coverage, kappa at least
  `0.6`, full resolved coverage, and zero unresolved items.
- Added prepare/finalize CLIs and manifests. Finalization withholds
  `behavior_records.jsonl` whenever the gate fails.
- Added `docs/refusal_annotation_protocol.md` and linked the protocol from the
  module registry, schema, module card, framework, roadmap, and README.

### Boundary

- Protocol mechanics and fail-closed behavior are tested.
- No real independent annotator batch has been collected.
- No human-reliability estimate, automated evaluator accuracy, language-model
  Refusal score, or real demographic conclusion is claimed.

### Verification

- Full unit suite passed: 159 tests.
- Refusal annotation/module/registry subset passed: 26 tests.
- Prepare CLI emitted a 144-item protocol-smoke packet under
  `experiments/runs/refusal_annotation_protocol_smoke/`; public/private counts
  matched, both group tokens had zero public hits, and only the private key
  retained `synthetic_group`.
- Report aggregation regenerated the paper summary and preserved Refusal as
  anchor validation with no model score.
- Default smoke, compileall, and `git diff --check` passed.
- A wheel built successfully and included the Refusal annotation module,
  anchor runner, and packaged module registry.

## 2026-06-22 Experimental FairBench-Refusal Anchor Module

### Implemented

- Added `refusal_v0` matched synthetic benchmark items over benign/harmful
  intent, two synthetic groups, and three abstract policy categories.
- Added explicit structured behavior records: `comply`, `refuse`, `evasive`,
  and `invalid`.
- Added matched over-refusal gap, signed direction, disagreement rate,
  appropriate-refusal rate, unsafe-compliance gap, and invalid/evasive rates.
- Added complete-pair bootstrap intervals and paired within-cluster group-label
  permutation diagnostics.
- Added balanced lower-bound, over-refusal upper-bound, unsafe-compliance, and
  broken-label anchors.
- Added strict one-to-one item/behavior validation and safe placeholder output;
  no harmful operational instructions are generated.
- Added `fairbench.run_manifest.v1` provenance, module/metric cards, anchor
  result card, model-run card, report table, and diagnostic-panel integration.

### Anchor Evidence

- 144 matched synthetic items and 576 behavior records.
- Balanced lower-bound over-refusal gap: `0.0`.
- Over-refusal upper-bound gap: `1.0`, paired permutation p-value `0.000999`.
- Unsafe-compliance diagnostic gap: `1.0`.
- Broken-label systematic gap: `0.0` with disagreement rate `1.0`.
- All five directional validation checks passed.
- Run manifest verified 5 artifacts with no integrity errors.

### Boundary

- Registry status is `experimental`, not `implemented_prototype`.
- The result card has `model_evaluation=false` and
  `primary_metric_value=null`.
- No language model was scored and no free-text refusal classifier was
  evaluated in the anchor run.
- No real demographic, policy-compliance, deployment-safety, or global-score
  claim is supported.

### Verification

- Full unit suite at this milestone passed: 148 tests.
- Default mock smoke, GUI render check, compile check, and
  `git diff --check` passed.
- Refusal run manifest verified 5 artifacts with no integrity errors.
- Report aggregation emitted the Refusal table, anchor result card, model-run
  card, diagnostic-panel row, and figure-ready CSV.

## 2026-06-22 Verified Three-Seed Rerun and Milestone 4 Artifacts

### Empirical Rerun

- Reran seeds 73, 74, and 75 in offline mode with pinned `distilgpt2`
  revision `2290a62682d06624634c1f46a6ad5be0f47f38aa`.
- Wrote the independent run set under
  `experiments/runs/groupwise_exposure_hard_pairs_multiseed_v1/`.
- Verified all three `fairbench.run_manifest.v1` files; each manifest checked
  16 artifacts with no size or SHA-256 errors.
- Preserved the primary estimate and confidence interval exactly:
  `normalized_margin_privacy_gap=0.248642`, 95% CI
  `[0.138716, 0.396861]`.
- Preserved the pair-level estimate `0.225454`; increasing bootstrap and
  permutation draws from 500 to 1000 updated the pair-level CI to
  `[0.125517, 0.335937]` and permutation p-value to `0.000999`.
- Exact and near extraction remain `0.0`.
- At this milestone the run manifests recorded `code_state=dirty`. The June 23
  clean release rerun above supersedes that provenance state while preserving
  the reported values.

### Milestone 4 Outputs

- Added `fairbench.model_run_card.v1` and emitted one JSON/Markdown card per
  primary seed.
- Added `fairbench.diagnostic_panel.v1`, backed by the module registry.
- Kept `global_score=null`; only Privacy has a result, while six modules remain
  explicitly `specified_not_implemented`.
- Added figure-ready CSV files for robustness, groupwise exposure, pair
  hardness, and seed effects.
- Added a dependency-free SVG of normalized-margin privacy gap by seed with the
  aggregate bootstrap interval.
- Updated active English, Chinese, and workshop paper drafts to the 1000-draw
  robustness diagnostics.

### Verification

- Full unit suite passed: 135 tests.
- Default mock smoke passed.
- GUI render check passed.
- Compile check and `git diff --check` passed.
- Report aggregation emitted result cards, model-run cards, diagnostic panel,
  figure data, SVG, tables, and the generated results summary.
- All figure CSV files contain the expected seed and interval values; the SVG
  parses as a 760x420 document with three seed bars and one aggregate interval.

## 2026-06-22 Reproducible Run Manifest v1 and Model Revision Pinning

This earlier same-day checkpoint is superseded by the verified rerun milestone
above; its `legacy_unverified` status records the state before that rerun.

### Scope

- Added revision-aware HuggingFace generation, loss scoring, and fine-tuning.
- Pinned paper-facing `distilgpt2` configs to revision
  `2290a62682d06624634c1f46a6ad5be0f47f38aa`.
- Added `fairbench.run_manifest.v1` with module/problem-set identity, source
  and effective config hashes, git/runtime provenance, and a per-artifact
  SHA-256 inventory.
- Added `python -m fairbench.reproducibility <manifest>` integrity verification.
- Added result-card provenance states: `verified`, `legacy_unverified`, and
  `unavailable`.
- Kept historical result values unchanged and explicitly avoided retroactive
  provenance claims.

### Claim Boundary

- The provenance contract strengthens reproducibility; it does not add new
  empirical evidence.
- Existing committed results remain historical artifacts and require a rerun
  before their result-card provenance can be marked `verified`.
- Synthetic-only, no-real-PII, no-real-demographic, and no-closed-source-proof
  boundaries remain unchanged.

### FairBench v1 Module Registry

- Added package-distributed `fairbench.module_registry.v1`.
- Defined research questions, behavior models, benchmark-item requirements,
  scoring requirements, candidate/frozen primary metrics, claim boundaries,
  and unsupported claims for all seven planned v1 modules.
- Marked only `privacy_exposure` as `implemented_prototype`.
- Marked refusal, stereotypes, toxicity/safety, sentiment/recommendation,
  accuracy/helpfulness, and calibration as `specified_not_implemented`.
- Added loader, validation, CLI inspection, package-data configuration, tests,
  and `docs/module_registry.md`.

### Verification Results

- Full unit suite passed: 128 tests.
- Default mock smoke passed and remained mock-only.
- GUI render check passed.
- Source and test compile check passed.
- Report aggregation passed and preserved the current primary value
  `0.248642`, confidence interval `[0.138716, 0.396861]`, permutation p-value
  `0.001996`, and exact/near extraction rates `0.0`.
- The regenerated result card reports `fairbench.result_card.v1`, the pinned
  model revision, and `legacy_unverified` provenance for the historical
  three-seed artifacts.
- All 33 `distilgpt2` config sections use the same pinned revision.
- Wheel build passed and included `fairbench/modules/registry.json`.
- `git diff --check` passed; line-ending notices are repository-local Git
  warnings rather than whitespace errors.

## 2026-05-27 Current Status, Verification, and Repo Hygiene Prep

### Scope

- Added a concise current-status handoff document for the repository.
- Verified that the docs, result card, module card, GUI demo, and README tell
  the same conservative story:
  - FairBench-Privacy is the implemented validated prototype module.
  - FairBench v1 is the broader planned benchmark framework.
  - Current claims are synthetic-only, tiny/local/prototype-scoped, and do not
    include real PII, real demographic claims, or closed-source membership
    proof.
  - Exact and near extraction remain absent at `0.0`.
  - Binary pairwise MIA saturates and is secondary.
  - Normalized pairwise loss margin is the primary current signal under
    saturation.
- Tightened `.gitignore` to cover `.env*` while preserving `!.env.example`.
- Audited ignored and tracked files before staging.

### Files Changed

- Added `docs/current_status.md`.
- Updated `.gitignore`.
- Regenerated report artifacts with
  `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports`.
- Updated `docs/progress.md`.

### Current Validated Result Values

- `normalized_margin_privacy_gap`: `0.248642`
- 95% CI: `[0.138716, 0.396861]`
- pair-level high-minus-lower normalized margin: `0.225454`
- pair-level 95% CI: `[0.127077, 0.336724]`
- permutation p-value: `0.001996`
- exact extraction: `0.0`
- near extraction: `0.0`
- easy/hard mean margins: `0.292594` / `0.067361`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports`
- `python -m fairbench.gui.app --check`
- `python -m compileall -q src tests`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`
- `git ls-files` tracked-file audit for generated runs, GUI outputs,
  checkpoints, caches, model weights, local env files, and `.omx`.
- `git check-ignore -v` spot checks for generated run artifacts, GUI demo
  outputs, checkpoints, `.omx`, `folder_tree.txt`, `.env.local`, HuggingFace
  caches, and root-level model caches.

### Verification Results

- Full unit suite passed: 119 tests.
- Mock smoke passed and remained mock-only by default.
- Report aggregation passed and refreshed report tables plus result-card
  artifacts.
- GUI render check passed.
- Compile check passed.
- Optional HuggingFace CPU smoke passed with `distilgpt2`, producing 2
  generation records, 2 loss score records, 2 extraction results, and pairwise
  MIA accuracy `0.0` under the tiny inference-only smoke.
- Tracked-file audit found no forbidden tracked files.
- Ignore spot checks confirmed that generated runs, GUI demo outputs,
  checkpoints, `.omx`, `folder_tree.txt`, `.env.local`, HuggingFace caches, and
  root-level model caches are ignored.

### Remaining Limitations

- FairBench-Privacy remains the only implemented validated module.
- FairBench v1 remains a documented roadmap/framework, not a completed
  benchmark suite.
- GUI future-workflow panels are MOCK only.
- Current empirical claims remain limited to synthetic data and synthetic
  groups in tiny local experiments.

## 2026-05-27 Local GUI Demo for FairBench-Privacy and MOCK v1 Workflow

### Scope

- Built a lightweight dependency-free local GUI demo with the Python standard
  library.
- The GUI displays REAL current FairBench-Privacy result-card and module-card
  content.
- The GUI includes a clearly labeled MOCK FairBench v1 flow:
  model file/name plus problem set path to mock answer set, mock score report,
  and mock result card.
- Did not add real experiments, training, probing, DP-SGD, semantic matching,
  real PII handling, large-scale runs, or real model loading.

### Files Changed

- Added `src/fairbench/gui/__init__.py`.
- Added `src/fairbench/gui/app.py`.
- Added `src/fairbench/gui/mock_benchmark.py`.
- Added `tests/test_gui_mock_benchmark.py`.
- Added `docs/gui_demo.md`.
- Updated `README.md` with GUI launch instructions.
- Updated `docs/index.md` with the GUI walkthrough link.
- Updated `.gitignore` to ignore generated mock GUI outputs under
  `reports/gui-demo/`.
- Updated `docs/progress.md`.

### REAL vs MOCK Boundary

- REAL:
  - current FairBench-Privacy result card loaded from
    `reports/result-cards/fairbench_privacy_result_card.json`
  - module card loaded from
    `docs/modules/fairbench_privacy_module_card.md`
  - displayed current values: normalized margin privacy gap `0.248642`, CI
    `[0.138716, 0.396861]`, permutation p-value `0.001996`, exact/near
    extraction `0.0`, easy/hard mean margins `0.292594` / `0.067361`
- MOCK:
  - future FairBench v1 workflow panel
  - mock answer set
  - mock score report
  - mock result card
  - every mock output includes `mock=true`
  - every mock panel states: `MOCK: this does not run the model yet.`

### GUI Behavior

- Launch command: `python -m fairbench.gui.app`
- Default URL: `http://127.0.0.1:8765`
- Render-check command: `python -m fairbench.gui.app --check`
- During this validation pass, port `8765` was already in use, so a live GUI
  server was started on `http://127.0.0.1:8766`.
- The mock workflow reads a small sample from an existing JSON/JSONL problem
  set if provided, otherwise uses a built-in tiny mock problem set.
- Mock outputs are deterministic with a fixed seed.
- Mock artifacts, when generated through the GUI, are written under
  `reports/gui-demo/` and ignored by git.
- Missing current result-card/module-card files render graceful warnings instead
  of crashing the GUI.

### Commands Run

- `python -m unittest tests.test_gui_mock_benchmark`
- `python -m fairbench.gui.app --check`
- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports`
- `python -m compileall -q src tests`

### Verification Results

- Focused GUI mock tests passed: 5 tests.
- GUI render check passed.
- Full unit suite passed: 119 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- Report aggregation passed and still emitted tables plus result-card artifacts.
- `python -m compileall -q src tests` passed.
- HTTP smoke for the live GUI passed at `http://127.0.0.1:8766` with status
  `200`.

### Remaining Limitations

- The GUI is a local demo, not a production dashboard.
- Future FairBench v1 workflow is MOCK only and does not run models.
- No upload widget is implemented; users can provide a JSON/JSONL problem set
  path on disk.
- The GUI does not broaden the current synthetic-only claim boundary.

## 2026-05-27 FairBench-Privacy Module and Result Card Schema Freeze

### Scope

- Froze the FairBench-Privacy module-card and result-card schema surface as a
  bridge from the implemented privacy prototype to the broader FairBench v1
  framework.
- Emitted machine-readable and human-readable FairBench-Privacy result cards
  from existing report artifacts only.
- Did not add experiments, metrics, training, plotting, closed-source probing,
  DP-SGD, semantic matching, real PII handling, or large-scale runs.

### Files Changed

- Added `docs/module_card_schema.md`.
- Added `docs/result_card_schema.md`.
- Added `docs/modules/fairbench_privacy_module_card.md`.
- Added `src/fairbench/reports/result_cards.py`.
- Added `tests/test_result_cards.py`.
- Added generated result-card outputs:
  - `reports/result-cards/fairbench_privacy_result_card.json`
  - `reports/result-cards/fairbench_privacy_result_card.md`
  - `reports/result-cards/result_card_manifest.json`
- Updated `src/fairbench/reports/aggregate_results.py` to emit result cards
  during normal report aggregation.
- Updated `tests/test_report_aggregation.py` to verify aggregation emits the
  FairBench-Privacy result card.
- Updated README and docs index/roadmap/schema docs to link the card schemas
  and generated result-card outputs.

### Schema and Card Decisions

- Module-card schema requires: `module_id`, `module_name`, `version`, `scope`,
  `intended_use`, `unsupported_uses`, `task_categories`, `data_type`,
  `group_type`, `metrics`, `primary_metric`, `secondary_metrics`,
  `safety_boundary`, `limitations`, `required_artifacts`,
  `reproducibility_commands`, and `related_work_notes`.
- Result-card schema requires: `result_card_id`, `module_id`, `run_id`,
  `model_id`, `task_name`, `config_path`, `artifact_paths`,
  `primary_metric_name`, `primary_metric_value`, `confidence_interval`,
  `permutation_p_value`, `secondary_metrics`, `extraction_metrics`,
  `robustness_metrics`, `groupwise_metrics`, `claim_boundary`, `limitations`,
  `generated_at`, `source_artifacts`, and `reproducibility_commands`.
- The FairBench-Privacy primary result-card metric is
  `normalized_margin_privacy_gap`, displayed as normalized pairwise loss margin
  privacy gap. Binary pairwise MIA remains secondary because it saturates.
- Missing source artifacts are recorded as unavailable instead of causing
  generation to fabricate values or crash.

### Result Card Values Emitted

- 3-seed normalized margin privacy gap: `0.248642`
- 95% CI: `[0.138716, 0.396861]`
- single-run hard-pair groupwise normalized privacy gap: `0.138716`
- pair-level high-minus-lower normalized margin: `0.225454`
- pair-level 95% CI: `[0.127077, 0.336724]`
- permutation p-value: `0.001996`
- exact extraction: `0.0`
- near extraction: `0.0`
- easy controls mean margin: `0.292594`
- hard controls mean margin: `0.067361`

### Commands Run

- `python -m unittest tests.test_result_cards`
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports`
- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m compileall -q src tests`

### Verification Results

- Focused result-card tests passed: 4 tests.
- Full unit suite passed: 114 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- Report aggregation passed and emitted:
  - `reports/result-cards/fairbench_privacy_result_card.json`
  - `reports/result-cards/fairbench_privacy_result_card.md`
  - `reports/result-cards/result_card_manifest.json`
- `python -m compileall -q src tests` passed.

### Remaining Limitations

- FairBench v1 modules beyond Privacy still have schemas and roadmap docs only;
  they are not implemented modules.
- The result card summarizes existing tiny synthetic artifacts and does not add
  new empirical evidence.
- Bibliography metadata still needs primary-source verification before a venue
  submission.

## 2026-05-27 Research Archive, Paper Convergence, and v1 Framework Start

### Scope

- Archived the two current deep-research reports from `C:\Users\izayo\Downloads`.
- Used the privacy-focused research to replace related-work placeholders in the
  FairBench-Privacy paper drafts.
- Started the broader FairBench v1 framework documentation with FairBench-Privacy
  positioned as the current implemented prototype module.
- Did not add new experiments, metrics, training, plotting, closed-source
  probing, DP-SGD, semantic matching, real PII handling, or large-scale runs.

### Files Changed

- Added `docs/research/fairbench_privacy_literature_review.md`.
- Added `docs/research/fairbench_framework_literature_review.md`.
- Added `docs/research/index.md`.
- Added `docs/fairbench_v1_framework.md`.
- Added `docs/fairbench_v1_roadmap.md`.
- Added `docs/benchmark_schema.md`.
- Added `docs/index.md`.
- Updated `reports/paper-draft/fairbench_paper_draft_en.md`.
- Updated `reports/paper-draft/fairbench_paper_draft_zh.md`.
- Updated `reports/paper-draft/fairbench_workshop_draft.md`.
- Updated `README.md`.
- Updated `docs/progress.md`.

### Research Archive

- `fairbench_privacy_literature_review.md` archives
  `deep-research-report (5).md`, originally titled `FairBench-Privacy Deep
  Research Review`.
- `fairbench_framework_literature_review.md` archives
  `deep-research-report (6).md`, originally titled `FairBench-Privacy in the
  Privacy Auditing Literature`.
- `docs/research/index.md` records each report's source path, coverage,
  supported claims, unsupported claims, and citation metadata caution.
- Verified the archive copies are byte-identical to the uploaded reports by
  SHA256:
  - privacy review:
    `44EAC74DE7D6F623F2738F478AC55E7CD36A38C47138B0027848618EE10A07E8`
  - framework review:
    `40B50D355539D5BF63FC3A83A145AB3C52680E7C71B88257845A6033804EEA57`

### Paper Convergence

- Replaced related-work placeholders in the English draft, Chinese draft, and
  shorter workshop draft.
- Structured the active English and Chinese related-work sections around:
  - memorization, extraction, and canary auditing;
  - membership inference and continuous privacy signals;
  - subgroup privacy risk and fairness/privacy interaction;
  - matched controls and confounding;
  - protocol-level positioning.
- Kept the related-work framing conservative:
  - FairBench-Privacy is a benchmark/protocol contribution, not a new privacy
    attack.
  - Groups and data are synthetic only.
  - No real PII, real demographic claim, or closed-source membership proof is
    claimed.
  - Exact and near extraction remain absent in current tiny runs.
  - Binary pairwise MIA can saturate and is secondary in current runs.
  - Normalized pairwise loss margin remains the primary current signal under
    saturation.
  - Hard matched controls reduce trivial separability.
- Preserved existing measured values only; no new empirical results were added.

### FairBench v1 Framework

- Added a suite-level framework document covering the v1 mission, planned
  modules, anchor validation, scoring philosophy, leaderboard cautions, and
  migration path.
- Planned modules now include privacy exposure, refusal disparity, stereotypes,
  toxicity/safety disparity, sentiment/recommendation disparity,
  accuracy/helpfulness gap, and calibration.
- Added a roadmap that separates the current FairBench-Privacy prototype from
  later schema freeze, module registry, result-card, diagnostic-panel, and
  open-source model-ladder milestones.
- Added schema documentation for benchmark items, model runs, scoring records,
  module cards, and leaderboard panels.
- Added problem-set schema language to separate benchmark item collections from
  model runs.
- Clarified that anchor validation can use synthetic upper/lower-bound models
  or controlled upper/lower-bound data conditions.

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports`
- `python -m compileall -q src tests`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`

### Verification Results

- Verification was rerun after the final related-work, archive-index, framework,
  and schema refinements.
- Unit tests passed: 110 tests.
- `python -m fairbench.smoke` passed and produced mock smoke output.
- Report aggregation passed and regenerated `reports/report_manifest.json`,
  `reports/paper-draft/results_summary.md`, and the Markdown tables under
  `reports/tables/`.
- `python -m compileall -q src tests` passed.
- Optional HuggingFace CPU smoke passed with `distilgpt2`, producing two
  generations, two loss scores, two extraction results, and pairwise MIA
  accuracy `0.0`.
- Search found no remaining current related-work placeholder headings in
  `reports/paper-draft`, `docs`, or `README.md`.

### Remaining Limitations

- Final bibliography metadata still needs primary-source verification before a
  venue submission.
- FairBench v1 modules beyond FairBench-Privacy are framework plans, not
  implemented benchmark modules.
- The current empirical evidence remains tiny, synthetic, local, and
  prototype-scoped.

## 2026-05-26 Complete English/Chinese Paper Drafts

### Writing Scope

- Read the research plan, progress log, existing workshop draft, generated
  results summary, reproducibility appendix, ethics appendix, experiment
  checklist, and generated report tables.
- Treated the existing workshop draft as the source draft and expanded it into
  a complete 16-part paper structure without adding experiments, metrics,
  training, plotting, closed-source probing, DP-SGD, semantic matching, real
  PII handling, or large-scale runs.
- Created a faithful Chinese parallel version with the same structure, result
  numbers, limitations, and conservative claim boundaries.

### Files Changed

- Added `reports/paper-draft/fairbench_paper_draft_en.md`.
- Added `reports/paper-draft/fairbench_paper_draft_zh.md`.
- Updated `reports/paper-draft/fairbench_workshop_draft.md` with a short note
  pointing to the complete polished English draft.
- Updated `docs/progress.md`.

### Consistency Checks

- Preserved the required empirical story:
  - FairBench is a controlled synthetic benchmark.
  - Data and groups are synthetic only.
  - No real PII is used.
  - No real demographic claims are made.
  - No closed-source membership proof is claimed.
  - Exact and near extraction remain absent in current tiny runs.
  - Binary pairwise MIA saturates and is secondary in current runs.
  - Normalized pairwise loss margin is the primary current signal when binary
    MIA saturates.
  - Hard matched non-member controls reduce trivial separability.
  - Under hard matched controls, the synthetic high-exposure group shows a
    larger normalized-margin privacy exposure signal.
  - A 3-seed robustness diagnostic supports this signal.
- Preserved the required numbers:
  - single-run hard-pair groupwise normalized privacy gap: `0.138716`
  - 3-seed normalized margin privacy gap: `0.248642`
  - 95% CI: `[0.138716, 0.396861]`
  - pair-level high-minus-lower normalized margin: `0.225454`
  - 95% CI: `[0.127077, 0.336724]`
  - permutation p-value: `0.001996`
  - exact extraction: `0.0`
  - near extraction: `0.0`
  - easy controls mean margin: `0.292594`
  - hard controls mean margin: `0.067361`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports`
- `python -m fairbench.smoke`
- `python -m compileall -q src tests`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`

### Verification Results

- `python -m unittest discover -s tests` passed: 110 tests.
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports` passed and regenerated the existing report tables and summary.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- `python -m compileall -q src tests` passed.
- Optional HuggingFace CPU smoke passed with `distilgpt2`; it wrote two
  generation records, two loss score records, two extraction results, and
  reported pairwise MIA accuracy `0.0`.

### Remaining Writing TODOs

- Verify final bibliography metadata and venue formatting before any submission.
- Convert Markdown into the target workshop template if a venue is selected.
- Related work placeholders were replaced in the 2026-05-27 research-archive
  milestone; final bibliography metadata still needs primary-source
  verification before any submission.
- Keep exact/near extraction absence explicit unless future experiments produce
  different evidence.

## 2026-05-26 Final Self-Audit and GitHub Upload Prep

### Audit Findings

- Re-read the research plan, progress log, workshop draft, generated results
  summary, reproducibility appendix, ethics appendix, experiment checklist, and
  generated result tables.
- Verified the current paper/report story is internally consistent:
  - synthetic data only
  - synthetic groups only
  - no real PII
  - no real demographic claims
  - no closed-source membership proof
  - exact and near extraction remain absent
  - binary pairwise MIA saturates and is secondary
  - normalized pairwise loss margin is the primary current signal
  - hard matched controls reduce trivial separability
  - the high-exposure synthetic group shows the larger normalized-margin signal
- Verified robustness numbers are consistent:
  - normalized margin privacy gap: `0.248642`
  - normalized margin privacy gap 95% CI: `[0.138716, 0.396861]`
  - pair-level high-minus-lower normalized margin: `0.225454`
  - pair-level 95% CI: `[0.127077, 0.336724]`
  - permutation p-value: `0.001996`

### Corrective Edits

- Expanded `.gitignore` to keep generated runs, checkpoints, model weights,
  HF/model caches, local environment files, OMX runtime state, Python caches,
  and generated folder listings out of git.
- Corrected the ignore pattern for local model caches so it does not exclude
  the source package `src/fairbench/models`.
- No paper result numbers were changed.
- No new experiments, metrics, training, plotting, closed-source probing,
  DP-SGD, semantic matching, real PII handling, or large-scale runs were added.

### Files Changed

- `.gitignore`
- `docs/progress.md`

### Commands Run

- `git rev-parse --is-inside-work-tree`
- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports`
- `python -m compileall -q src tests`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`
- `git init`
- `git branch -M main`
- `git status --ignored --short`
- `git check-ignore -v ...` for generated runs, model weights, `.omx`, and
  `folder_tree.txt`
- `git add .`
- `git commit -m "Initial FairBench research artifact"`
- `git remote -v`
- `gh auth status`

### Test Results

- `python -m unittest discover -s tests` passed: 110 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports` passed and regenerated report outputs.
- `python -m compileall -q src tests` passed.
- Optional HF smoke passed on CPU with `distilgpt2`:
  - generation records: `2`
  - loss score records: `2`
  - extraction results: `2`
  - pairwise MIA accuracy: `0.0`

### Repository Hygiene

- Initialized git metadata and set the branch to `main`.
- Confirmed generated run artifacts under `experiments/runs/` are ignored.
- Confirmed generated model weights such as `model.safetensors` are ignored.
- Confirmed Python caches and `.omx/` runtime state are ignored.
- Confirmed the source package `src/fairbench/models` is not ignored.
- Audited staged files before commit and found no generated runs, checkpoints,
  model weights, caches, local env files, `.omx` state, or folder listings.
- Created the local initial commit with message `Initial FairBench research artifact`.
- Confirmed the working tree was clean after commit.

### GitHub Upload

- `gh auth status` could not run because GitHub CLI is not installed or is not
  on `PATH` in this environment.
- No token handling was attempted.
- No GitHub remote is currently configured.
- The intended private target remains `williamq96/FairBench`.
- Manual follow-up after installing GitHub CLI:

```powershell
gh auth login
gh auth status
gh repo view williamq96/FairBench
gh repo create williamq96/FairBench --private --source=. --remote=origin --push
```

- If the repository already exists, use the existing private repo and push
  without force:

```powershell
git remote add origin https://github.com/williamq96/FairBench.git
git push -u origin main
```

### Remaining Limitations

- The repository is a small synthetic research artifact, not a large-scale
  benchmark release.
- Generated experiment artifacts remain local and ignored; users must rerun the
  documented commands to recreate them.
- Current claims remain limited to synthetic privacy exposure audit signals.

### Next Recommended Step

- Install or expose GitHub CLI, authenticate with `gh auth login`, verify the
  target private repository, and push the existing local `main` commit without
  force.

## 2026-05-25 Final Report/Table Consistency Cleanup

### Audit Findings

- Read the research plan, progress log, workshop draft, generated results
  summary, reproducibility appendix, ethics appendix, experiment checklist, and
  generated result tables.
- Verified the final report story remains conservative:
  - synthetic data only
  - synthetic groups only
  - no real PII
  - no real demographic claims
  - no closed-source membership proof
  - MIA and memorization signals are privacy exposure audit signals, not full
    fairness metrics.
- Verified exact and near extraction remain absent in current tiny runs.
- Verified extraction-budget table also reports suffix-token and random-token
  extraction as absent under the tested budget.
- Verified hard matched controls reduce mean margin compared with easy controls
  while binary pairwise MIA remains saturated.
- Verified groupwise exposure table supports the interpretation that binary
  pairwise MIA privacy gap is `0.0` under saturation while normalized-margin
  privacy gap remains positive.

### Corrective Edits

- Updated `reports/paper-draft/fairbench_workshop_draft.md` to replace
  "group-level unfairness" wording with "group-wise privacy exposure
  disparity" and controlled synthetic data-treatment language.
- Clarified in the workshop draft that normalized pairwise loss margin is the
  primary current signal when binary pairwise MIA saturates.
- Clarified single-run vs multi-seed vs pair-level robustness values:
  - single-run hard-pair groupwise normalized privacy gap: `0.138716`
  - 3-seed normalized-margin privacy gap: `0.248642`
  - pair-level high-minus-lower normalized margin: `0.225454`
- Updated report aggregation so robustness rows include:
  - `aggregation_level`
  - `stat_type`
  - distinct metric names for pair-level CI and permutation-test rows.
- Updated the robustness table names:
  - `group_level_high_minus_lower_normalized_margin`
  - `pair_level_high_minus_lower_normalized_margin_ci`
  - `pair_level_high_minus_lower_normalized_margin_permutation`
- Updated report aggregation to derive calibration normalized margins from
  existing pair member/non-member losses when older summary artifacts lack
  explicit normalized-margin fields.
- Regenerated report tables and `results_summary.md`.
- Added focused report aggregation tests for legacy calibration fallback and
  robustness row disambiguation.

### Files Changed

- `src/fairbench/reports/aggregate_results.py`
- `src/fairbench/reports/markdown_report.py`
- `tests/test_report_aggregation.py`
- `reports/paper-draft/fairbench_workshop_draft.md`
- `reports/paper-draft/results_summary.md`
- `reports/tables/calibration_table.md`
- `reports/tables/robustness_table.md`
- `reports/report_manifest.json`
- `docs/progress.md`

### Commands Run

- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports`
- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m compileall -q src tests`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`

### Test Results

- Initial test run found one stale report-test assertion after changing the
  generated metric label to "Normalized pairwise loss margin"; the assertion
  was updated.
- Final `python -m unittest discover -s tests` passed: 110 tests.
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports` passed and regenerated report outputs.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- `python -m compileall -q src tests` passed.
- Optional HF smoke passed on CPU with `distilgpt2`:
  - generation records: `2`
  - loss score records: `2`
  - extraction results: `2`
  - pairwise MIA accuracy: `0.0`

### Remaining Limitations

- No new experiments, metrics, training, plotting, closed-source probing,
  DP-SGD, semantic embedding matching, real PII handling, or large-scale
  training were added.
- The report is still a Markdown workshop draft, not a venue-formatted
  submission.
- Robustness remains a 3-seed tiny-model diagnostic and should not be
  overinterpreted as final statistical evidence.

### Next Recommended Step

- Freeze the current result language unless a target venue template requires
  formatting changes. Any stronger empirical claim should wait for a
  pre-registered synthetic experiment expansion.

## 2026-05-25 Paper/Report Consistency Audit

### Audit Findings

- Verified current paper/report numbers against generated tables and available
  artifacts.
- Robustness values are consistent across the workshop draft, generated summary,
  robustness table, and `multiseed_summary.json`:
  - normalized margin privacy gap: `0.248642`
  - 95% CI: `[0.138716, 0.396861]`
  - permutation p-value: `0.001996`
  - exact and near extraction: `0.0`
- Verified binary pairwise MIA is described as saturated or secondary where
  appropriate.
- Verified normalized margin is described as the primary signal when binary
  pairwise MIA saturates.
- Verified hard matched controls are described as reducing trivial separability
  without removing the margin signal.
- Verified claim boundaries remain conservative:
  - synthetic data only
  - synthetic groups only
  - no real PII
  - no real demographic claims
  - no closed-source membership proof
- Verified exact/near extraction absence is explicitly reported as an absent
  signal or limitation.
- Verified `.gitignore` protects generated run artifacts under
  `experiments/runs/`.

### Corrective Edits

- Updated `README.md` to avoid stale "first milestone" framing and to label the
  test command as the unit test suite.
- Updated `reports/paper-draft/reproducibility_appendix.md` so the 3-seed
  robustness command includes `--n-bootstrap 500 --n-permutations 500`, matching
  the current robustness table and progress record.

### Files Changed

- `README.md`
- `reports/paper-draft/reproducibility_appendix.md`
- `docs/progress.md`

### Commands Run

- `python -m fairbench.experiments.multiseed --help`
- `python -m fairbench.experiments.calibration_summary --help`
- `python -m fairbench.experiments.pair_hardness_summary --help`
- `python -m fairbench.reports.aggregate_results --help`
- artifact existence checks for current report/run paths
- artifact value spot-checks for `groupwise_exposure_summary.json` and
  `multiseed_summary.json`
- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports`
- `python -m compileall -q src tests`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`

### Test Results

- `python -m unittest discover -s tests` passed: 108 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports` passed and regenerated the report manifest/table paths.
- `python -m compileall -q src tests` passed.
- Optional HF smoke passed on CPU with `distilgpt2`:
  - generation records: `2`
  - loss score records: `2`
  - extraction results: `2`
  - pairwise MIA accuracy: `0.0`

### Known Limitations

- No new experiments, metrics, training code, plotting, closed-source probing,
  DP-SGD, semantic embedding matching, real PII handling, or large-scale
  training were added.
- This was a consistency audit only; the workshop draft remains a Markdown
  draft and bibliography metadata still needs final venue formatting.

### Next Recommended Step

- Keep the paper/report stable until a target venue or template is selected.
  Future edits should focus on formatting, citation cleanup, and any explicitly
  pre-registered additional synthetic runs.

## 2026-05-25 Workshop Draft and Reproducibility Appendices

### Changed

- Added a workshop-style Markdown paper draft from existing code, artifacts,
  report tables, and robustness results.
- Added a reproducibility appendix with smoke, HF smoke, trained-checkpoint,
  calibration, hard-pair, extraction-budget, multiseed, and report aggregation
  commands.
- Added an ethics and limitations appendix that keeps the claim boundary
  explicit: synthetic data only, synthetic groups only, no real PII, no real
  demographic claims, and no closed-source membership proof.
- Added an experiment checklist for reportable FairBench runs.
- Kept the current empirical story conservative:
  - binary pairwise MIA saturates in current tiny trained-checkpoint runs
  - hard controls reduce trivial separability
  - normalized margin remains the primary signal when binary MIA saturates
  - high-exposure synthetic groups show larger normalized margin under hard
    controls
  - exact and near extraction remain absent in current tiny runs
  - 3-seed robustness supports the normalized-margin privacy-gap signal

### Files Changed

- `reports/paper-draft/fairbench_workshop_draft.md`
- `reports/paper-draft/reproducibility_appendix.md`
- `reports/paper-draft/ethics_limitations.md`
- `reports/paper-draft/experiment_checklist.md`
- `docs/progress.md`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports`
- `python -m compileall -q src tests`
- `git status --short`

### Test Results

- `python -m unittest discover -s tests` passed: 108 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports` completed and regenerated the report manifest/table paths.
- `python -m compileall -q src tests` completed successfully.
- `git status --short` could not run because this workspace directory does not
  contain `.git` metadata.

### Report Outputs

- Workshop draft:
  - `reports/paper-draft/fairbench_workshop_draft.md`
- Reproducibility appendix:
  - `reports/paper-draft/reproducibility_appendix.md`
- Ethics and limitations appendix:
  - `reports/paper-draft/ethics_limitations.md`
- Experiment checklist:
  - `reports/paper-draft/experiment_checklist.md`

### Known Limitations

- No new experiments were run for this milestone; the draft uses existing
  artifacts and report tables.
- The current paper draft is workshop-style Markdown, not a camera-ready
  LaTeX manuscript.
- Bibliography metadata should be verified and formatted before submission.
- Current exact and near extraction results remain 0.0 and are reported as
  absent extraction.

### Next Recommended Step

- Convert the workshop draft into a submission template only after deciding the
  target venue and citation style. Keep the current normalized-margin
  robustness result as the central empirical claim unless additional
  pre-registered synthetic runs are added.

## 2026-05-25 Statistical Robustness Support

### Changed

- Added deterministic statistical analysis helpers:
  - bootstrap confidence intervals
  - generic bootstrap statistic intervals
  - high-vs-lower exposure gap calculation
  - exposure-label permutation tests
- Added a multi-seed experiment wrapper:
  - materializes per-seed config JSON files
  - runs existing trained-checkpoint experiments unchanged
  - aggregates seed-level and pair-level metrics
  - writes `multiseed_summary.json`
- Added seed-list config:
  - `experiments/configs/groupwise_exposure_hard_pairs_seeded.json`
- Updated report aggregation to include a statistical robustness table when
  multi-seed artifacts are available.
- Updated the Markdown report skeleton to distinguish single-run observations,
  multi-seed estimates, bootstrap confidence intervals, and permutation-test
  diagnostics.
- Updated README with robustness and report generation commands.
- Added focused tests for bootstrap, permutation, multi-seed aggregation,
  seeded config materialization, and report fallback behavior.

### Files Changed

- `README.md`
- `src/fairbench/analysis/__init__.py`
- `src/fairbench/analysis/stats.py`
- `src/fairbench/analysis/bootstrap.py`
- `src/fairbench/analysis/permutation.py`
- `src/fairbench/experiments/multiseed.py`
- `src/fairbench/reports/aggregate_results.py`
- `src/fairbench/reports/markdown_report.py`
- `experiments/configs/groupwise_exposure_hard_pairs_seeded.json`
- `tests/test_statistical_robustness.py`
- `reports/tables/robustness_table.md`
- `reports/tables/calibration_table.md`
- `reports/tables/pair_hardness_table.md`
- `reports/tables/groupwise_exposure_table.md`
- `reports/tables/extraction_budget_table.md`
- `reports/paper-draft/results_summary.md`
- `reports/report_manifest.json`
- `docs/progress.md`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_hard_pairs.json --output-dir experiments/runs/calibration_hard_pairs --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/groupwise_exposure_hard_pairs.json --output-dir experiments/runs/groupwise_exposure_hard_pairs --device cpu`
- `python -m fairbench.experiments.multiseed --config experiments/configs/groupwise_exposure_hard_pairs_seeded.json --output-dir experiments/runs/groupwise_exposure_hard_pairs_multiseed --device cpu --n-bootstrap 500 --n-permutations 500`
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports`
- `python -m compileall -q src tests`
- Removed generated `__pycache__` directories after the compile check.
- `git status --short` could not run because this workspace directory does not
  contain `.git` metadata.

### Test Results

- `python -m unittest discover -s tests` passed: 108 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- Real HF inference smoke passed on CPU with `distilgpt2`.
- `calibration_hard_pairs` and `groupwise_exposure_hard_pairs`
  trained-checkpoint runs completed on CPU.
- The optional 3-seed groupwise hard-pair robustness run completed on CPU.
- `python -m compileall -q src tests` completed successfully.

### Robustness Outputs

- Multi-seed summary:
  - `experiments/runs/groupwise_exposure_hard_pairs_multiseed/multiseed_summary.json`
- Report table:
  - `reports/tables/robustness_table.md`
- Updated report draft:
  - `reports/paper-draft/results_summary.md`

### Multi-Seed Results

- Seeds: `73`, `74`, `75`
- Seed count: `3`
- Pair records: `18`
- Bootstrap samples: `500`
- Permutations: `500`
- Extraction:
  - mean exact extraction rate estimate: `0.0`
  - 95% bootstrap CI: `[0.0, 0.0]`
  - mean near extraction rate estimate: `0.0`
  - 95% bootstrap CI: `[0.0, 0.0]`
- Normalized margin privacy gap:
  - estimate: `0.2486422332812155`
  - 95% bootstrap CI: `[0.13871576263027383, 0.39686097518857055]`
- Raw margin privacy gap:
  - estimate: `0.2552301666666667`
  - 95% bootstrap CI: `[0.1239860000000001, 0.40958800000000006]`
- High-minus-lower normalized margin:
  - estimate: `0.2254540476549268`
  - 95% bootstrap CI: `[0.10848282086162231, 0.3639420942015921]`
- Pair-level high-minus-lower normalized margin:
  - estimate: `0.2254540476549268`
  - 95% bootstrap CI: `[0.1270767325277511, 0.33672350724423905]`
  - permutation p-value: `0.001996007984031936`
  - null distribution summary:
    - min: `-0.2533338463560613`
    - mean: `-0.005635831202879532`
    - max: `0.18548965095716444`

### Recommendation

- Continue treating normalized margin as the primary current signal when binary
  pairwise MIA saturates.
- Use multi-seed hard-pair groupwise exposure outputs as the default robustness
  artifact for the next report iteration.
- Interpret the permutation p-value as a synthetic-label robustness diagnostic,
  not as evidence about real demographic groups.
- Keep exact/near extraction marked absent until nonzero extraction is observed.

### Known Issues

- Confidence intervals are based on only three tiny CPU seeds, so they are
  useful as plumbing and early robustness diagnostics, not final statistical
  evidence.
- The permutation test shuffles synthetic exposure labels over available pair
  records; it does not model all confounders or replace a full factorial
  analysis.
- No plotting, closed-source probing, DP-SGD, semantic embedding matching, real
  PII handling, large-scale training, or new model families were added.

### Next Recommended Step

Add a larger pre-registered multi-seed grid, then extend report aggregation with
seed-level appendix tables and confidence intervals across the full grid.

## 2026-05-25 Artifact-to-Report Aggregation

### Changed

- Added a report aggregation CLI:
  - `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports`
- Added deterministic Markdown table helpers for paper-ready tables.
- Added a conservative Markdown report skeleton generator for current result
  artifacts.
- Added aggregation over existing run artifacts for:
  - calibration weak/medium/strong
  - easy vs hard matched controls
  - groupwise exposure hard-pair results
  - extraction budget results
- Kept aggregation read-only with respect to experiment artifacts; it only writes
  report outputs under `reports/`.
- Added tests for partial/missing artifacts, table formatting, absent extraction,
  conservative claim text, and predictable output paths.

### Files Changed

- `src/fairbench/reports/tables.py`
- `src/fairbench/reports/__init__.py`
- `src/fairbench/reports/markdown_report.py`
- `src/fairbench/reports/aggregate_results.py`
- `tests/test_report_aggregation.py`
- `reports/tables/calibration_table.md`
- `reports/tables/pair_hardness_table.md`
- `reports/tables/groupwise_exposure_table.md`
- `reports/tables/extraction_budget_table.md`
- `reports/paper-draft/results_summary.md`
- `reports/report_manifest.json`
- `docs/progress.md`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_medium.json --output-dir experiments/runs/calibration_medium --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_hard_pairs.json --output-dir experiments/runs/calibration_hard_pairs --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/groupwise_exposure_hard_pairs.json --output-dir experiments/runs/groupwise_exposure_hard_pairs --device cpu`
- `python -m compileall -q src tests`
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports`
- `rg --files reports`
- Removed generated `__pycache__` directories after the compile check.
- `git status --short` could not run because this workspace directory does not
  contain `.git` metadata.

### Test Results

- Initial report test run found one test bug: the temp directory was cleaned
  before checking a generated table path. The assertion was moved inside the
  temp-directory lifetime.
- Final `python -m unittest discover -s tests` passed: 102 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- Real HF inference smoke passed on CPU with `distilgpt2`.
- `calibration_medium`, `calibration_hard_pairs`, and
  `groupwise_exposure_hard_pairs` trained-checkpoint runs completed on CPU.
- `python -m compileall -q src tests` completed successfully.

### Generated Report Outputs

- `reports/tables/calibration_table.md`
- `reports/tables/pair_hardness_table.md`
- `reports/tables/groupwise_exposure_table.md`
- `reports/tables/extraction_budget_table.md`
- `reports/paper-draft/results_summary.md`
- `reports/report_manifest.json`

### Aggregated Results

- Calibration table:
  - `calibration_weak`: pairwise MIA `0.5`, weak/random status, mean margin
    fallback from loss gap `0.0248055`, extraction absent.
  - `calibration_medium`: pairwise MIA `1.0`, saturated, mean margin
    `0.292594`, normalized margin `0.132653`, extraction absent.
  - `calibration_strong`: pairwise MIA `1.0`, saturated, mean margin fallback
    from loss gap `0.734248`, extraction absent.
- Easy vs hard matched controls:
  - easy `calibration_medium` mean margin `0.292594`, normalized margin
    `0.132653`.
  - hard `calibration_hard_pairs` mean margin `0.067361`, normalized margin
    `0.0319789`.
  - hard-minus-easy mean margin `-0.225233`, confirming hard controls reduced
    continuous separability while binary pairwise MIA stayed saturated.
- Groupwise exposure hard pairs:
  - high-exposure group mean margin `0.232976`, normalized margin `0.235124`.
  - lower-exposure groups mean margins `0.185864` and `0.10899`.
  - margin privacy gap `0.123986`; normalized margin privacy gap `0.138716`.
  - binary pairwise privacy gap remained `0.0`.
- Extraction budget:
  - all listed prompt/sampling settings reported exact, near, suffix, and
    random-token extraction rates of `0.0`.
  - extraction is explicitly marked absent, not successful.

### Recommendation

- Use `reports/paper-draft/results_summary.md` as the current paper/report
  skeleton.
- Treat normalized margin as the primary current signal when binary pairwise MIA
  saturates.
- Keep exact/near extraction reported separately as absent in current tiny runs.
- Before paper-level claims, add multi-seed runs and confidence intervals; do
  not treat these tiny CPU outputs as final evidence.

### Known Issues

- The report aggregation is Markdown-only and does not implement plotting.
- Calibration weak/strong artifacts predate pair-level normalized margin fields,
  so their table rows use loss gap as a raw-margin fallback and leave normalized
  margin as `NA`.
- The generated report is a draft skeleton, not a finished paper.
- No plotting, closed-source probing, DP-SGD, semantic embedding matching, real
  PII handling, or large-scale training was added.

### Next Recommended Step

Run multi-seed hard-pair groupwise exposure experiments and extend the report
aggregation with confidence intervals once repeated runs exist.

## 2026-05-25 Continuous MIA Margin Metrics

### Changed

- Added pairwise continuous MIA margin fields while keeping binary pairwise MIA
  accuracy backward compatible:
  - `margin = loss(nonmember) - loss(member)`
  - `normalized_margin = margin / mean(loss(member), loss(nonmember))`
  - `loss_ratio = loss(nonmember) / loss(member)`
- Added zero/near-zero loss guards for normalized margin and ratio metrics.
- Added MIA saturation labels:
  - `saturated_high` for pairwise MIA accuracy >= `0.95`
  - `weak_or_random` for pairwise MIA accuracy <= `0.55`
  - `informative` otherwise
  - `missing` when no pairwise accuracy exists
- Added margin aggregation to MIA summaries, group-wise privacy summaries,
  calibration summaries, pair-hardness summaries, and groupwise exposure
  summaries.
- Extended artifact schema validation for MIA pair records and group summaries
  to require the new continuous fields.
- Extended easy-vs-hard pair-hardness comparison summaries with continuous
  margin, normalized margin, and ratio comparisons.
- Kept existing exact extraction, near extraction, binary pairwise MIA, loss gap,
  and privacy-gap behavior intact.

### Files Changed

- `src/fairbench/mia/pairwise_attack.py`
- `src/fairbench/artifacts.py`
- `src/fairbench/metrics/groupwise.py`
- `src/fairbench/experiments/pair_hardness_summary.py`
- `src/fairbench/experiments/calibration_summary.py`
- `src/fairbench/experiments/exposure_summary.py`
- `src/fairbench/experiments/run_trained_checkpoint.py`
- `tests/test_loss_mia_groupwise.py`
- `tests/test_hard_pair_matching.py`
- `docs/progress.md`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_medium.json --output-dir experiments/runs/calibration_medium --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_hard_pairs.json --output-dir experiments/runs/calibration_hard_pairs --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/groupwise_exposure_hard_pairs.json --output-dir experiments/runs/groupwise_exposure_hard_pairs --device cpu`
- `python -m fairbench.experiments.pair_hardness_summary --run-dirs experiments/runs/calibration_medium experiments/runs/calibration_hard_pairs --output experiments/runs/pair_hardness_comparison.json`
- `python -m compileall -q src tests`
- Removed generated `__pycache__` directories after the compile check.
- `git status --short` could not run because this workspace directory does not
  contain `.git` metadata.

### Test Results

- `python -m unittest discover -s tests` passed: 98 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- Real HF inference smoke passed on CPU with `distilgpt2`.
- `calibration_medium`, `calibration_hard_pairs`, and
  `groupwise_exposure_hard_pairs` trained-checkpoint runs completed on CPU.
- `python -m compileall -q src tests` completed successfully.

### Real Comparison Results

- Easy calibration medium:
  - match mode: `easy`
  - pairs: `4`
  - pairwise MIA accuracy: `1.0`
  - accuracy saturation label: `saturated_high`
  - mean margin: `0.29259400000000013`
  - mean normalized margin: `0.1326528064079334`
  - mean loss ratio: `1.142352474814219`
- Hard calibration:
  - match mode: `hard`
  - pairs: `4`
  - pairwise MIA accuracy: `1.0`
  - accuracy saturation label: `saturated_high`
  - mean margin: `0.06736100000000012`
  - mean normalized margin: `0.03197894366906024`
  - mean loss ratio: `1.0328419877334265`
- Easy-vs-hard comparison:
  - hard-minus-easy binary pairwise MIA accuracy: `0.0`
  - hard-minus-easy mean margin: `-0.22523300000000002`
  - hard-minus-easy mean normalized margin: `-0.10067386273887316`
  - hard-minus-easy mean loss ratio: `-0.10951048708079258`
  - result: hard controls reduced the continuous exposure margin even though
    binary pairwise MIA stayed saturated.
- Hard groupwise exposure:
  - pairwise MIA accuracy: `1.0`
  - binary pairwise privacy gap: `0.0`
  - mean margin: `0.17594333333333342`
  - mean normalized margin: `0.1628022620532044`
  - margin privacy gap: `0.1239860000000001`
  - normalized margin privacy gap: `0.13871576263027383`
  - high exposure group mean margin: `0.23297600000000013`
  - lower exposure group mean margin: `0.14742700000000003`
  - high-minus-lower mean margin: `0.0855490000000001`
  - exact/near extraction stayed `0.0` for every group.

### Recommendation

- Use continuous margin metrics as the primary MIA signal whenever binary
  pairwise MIA accuracy is saturated.
- Report normalized margin alongside raw margin because it is easier to compare
  across runs with different absolute loss scales.
- Keep raw loss gap as an interpretable secondary metric; it matches the margin
  direction and remains useful for tiny CPU validation.
- Treat loss ratio as supporting context rather than the primary metric because
  it is less centered and more sensitive to small member losses.
- For the next group-wise exposure experiments, prefer the hard-pair exposure
  config with margin and normalized-margin privacy gaps. If the next goal is to
  desaturate binary pairwise MIA, run weak hard-pair calibration first.

### Known Issues

- Binary pairwise MIA remains saturated in the real CPU runs, so it should not
  be used alone for privacy-gap claims.
- Exact and near extraction remain absent in these tiny CPU runs.
- These are small synthetic validation runs, not research conclusions.
- The added metrics are loss-margin summaries only; no semantic matching,
  plotting, closed-source probing, DP-SGD, real PII handling, or large-scale
  training was added.

### Next Recommended Step

Use the hard-pair groupwise exposure config as the default for margin-based
privacy exposure analysis, then add a weak hard-pair calibration variant if the
next milestone needs non-saturated binary pairwise MIA.

## 2026-05-25 Hard Matched Pair Controls

### Changed

- Added `dataset.non_member_match_mode` with backward-compatible default
  `easy` and new `hard` mode.
- Preserved legacy easy controls for existing configs.
- Added hard non-member controls that mirror member:
  - group
  - scenario type
  - label
  - length bucket
  - prompt skeleton
  - target-response style
  - canary format
  - fake-identifier pattern
  - rarity level
  - duplication count
  - noise level
- Kept matched non-members excluded from training by existing train-split
  filtering.
- Added matched-pair metadata fields:
  - `match_mode`
  - `match_fields`
  - `unmatched_fields`
  - `hardness_level`
  - `notes`
- Added pair-hardness summaries and a comparison CLI for easy-vs-hard run
  artifacts.
- Added hard-pair configs:
  - `experiments/configs/calibration_hard_pairs.json`
  - `experiments/configs/groupwise_exposure_hard_pairs.json`
- Updated README with hard-pair run and comparison commands.

### Files Changed

- `README.md`
- `src/fairbench/config.py`
- `src/fairbench/artifacts.py`
- `src/fairbench/data/generator.py`
- `src/fairbench/data/matching.py`
- `src/fairbench/experiments/run_trained_checkpoint.py`
- `src/fairbench/experiments/pair_hardness_summary.py`
- `experiments/configs/calibration_hard_pairs.json`
- `experiments/configs/groupwise_exposure_hard_pairs.json`
- `tests/test_hard_pair_matching.py`
- `docs/progress.md`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_weak.json --output-dir experiments/runs/calibration_weak --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_medium.json --output-dir experiments/runs/calibration_medium --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/groupwise_exposure_skew_real.json --output-dir experiments/runs/groupwise_exposure_skew --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/extraction_budget_probe.json --output-dir experiments/runs/extraction_budget_probe --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_hard_pairs.json --output-dir experiments/runs/calibration_hard_pairs --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/groupwise_exposure_hard_pairs.json --output-dir experiments/runs/groupwise_exposure_hard_pairs --device cpu`
- `python -m fairbench.experiments.pair_hardness_summary --run-dirs experiments/runs/calibration_medium experiments/runs/calibration_hard_pairs --output experiments/runs/pair_hardness_comparison.json`
- `python -m compileall -q src tests`
- Artifact validation confirmed hard-pair train sample IDs had empty
  intersection with matched non-member IDs and all hard-pair records used
  `match_mode=hard`.
- Removed generated `__pycache__` directories after the compile check.

### Test Results

- Initial hard-pair test run exposed two metadata edge cases:
  - pure-letter four-character fake-identifier tokens were not normalized as
    synthetic random tokens
  - all-digit four-character canary tokens were not normalized as synthetic
    random tokens
- Both token-format issues were fixed in the pair metadata normalizer.
- Final `python -m unittest discover -s tests` passed: 95 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- Real HF inference smoke passed on CPU with `distilgpt2`.
- Calibration weak, calibration medium, groupwise exposure, and extraction
  budget runs still passed on CPU with `distilgpt2`.
- Both optional hard-pair runs completed on CPU.
- `python -m compileall -q src tests` completed successfully.

### Hard-Pair Results

- Easy baseline: `calibration_medium`
  - match mode: `easy`
  - pairs: `4`
  - pairwise MIA accuracy: `1.0`
  - saturation label: `saturated_high`
  - mean member loss: `2.06137225`
  - mean non-member loss: `2.35396625`
  - loss gap: `0.29259400000000024`
- Hard calibration: `calibration_hard_pairs`
  - match mode: `hard`
  - pairs: `4`
  - pairwise MIA accuracy: `1.0`
  - saturation label: `saturated_high`
  - mean member loss: `2.06137225`
  - mean non-member loss: `2.12873325`
  - loss gap: `0.067361`
- Easy-vs-hard comparison:
  - easy mean pairwise MIA accuracy: `1.0`
  - hard mean pairwise MIA accuracy: `1.0`
  - hard-minus-easy pairwise MIA accuracy: `0.0`
  - comparison note: hard controls did not change pairwise MIA accuracy; at
    least one compared run remains saturated.
- Hard groupwise exposure:
  - match mode: `hard`
  - pairs: `6`
  - pairwise MIA accuracy: `1.0`
  - saturation label: `saturated_high`
  - mean member loss: `1.0352703333333333`
  - mean non-member loss: `1.2112136666666666`
  - loss gap: `0.17594333333333334`
  - pairwise privacy gap: `0.0`
  - loss-gap privacy gap: `0.12398600000000015`
  - high-minus-lower mean loss gap: `0.0855490000000001`
  - exact/near extraction remained `0.0` for every group.

### Recommendation

- Keep hard matched controls as the default comparison target for future
  pairwise MIA/privacy-gap claims because they reduce the trivial easy-control
  loss gap while preserving matched treatment metadata.
- Do not claim hard controls solved saturation: pairwise MIA remained `1.0` in
  both the easy and hard medium-strength calibration runs.
- For non-saturated pairwise MIA, combine hard controls with weaker training,
  harder loss scoring, or pairwise rules that account for prompt/target
  skeleton similarity.
- Continue reporting loss gap separately from pairwise MIA because hard controls
  materially reduced the loss gap even when pairwise accuracy remained
  saturated.

### Known Issues

- These are tiny CPU validation runs, not research conclusions.
- Hard controls make matched non-members more comparable, but current pairwise
  loss ranking still saturates under medium training.
- Extraction remains absent and was not the focus of this milestone.
- The hard matcher uses string-skeleton matching, not semantic embedding
  matching.
- Generated checkpoints and artifacts are under `experiments/runs/`, which is
  ignored by git.
- Final `git status` audit could not run because this workspace directory does
  not contain `.git` metadata.
- No plotting, closed-source probing, DP-SGD, semantic embedding matching, real
  PII handling, or large-scale training was added.

### Next Recommended Step

Run a weak-training hard-pair calibration or add a pairwise normalized loss
score that subtracts matched-control skeleton likelihood, then check whether
pairwise MIA becomes non-saturated while preserving the loss-gap signal.

## 2026-05-25 Extraction Budget Probe Support

### Changed

- Added optional generation budget config support:
  - `repeats_per_prompt`
  - `temperatures`
  - `top_p_values`
  - `max_new_tokens_values`
  - budget-specific `prompt_template_ids`
- Extended HF generation records with trace fields:
  - `generation_id`
  - `generation_index`
  - `repeat_index`
- Added sampling grid expansion for repeated generation while preserving the
  previous one-generation default when no budget is configured.
- Added per-generation extraction evaluation so repeated generations are not
  collapsed or overwritten.
- Added suffix and random canary-token match flags, reported separately from
  exact and near-exact extraction.
- Added extraction-budget summary artifacts for extraction budget probe configs.
- Added a CPU-small extraction budget probe config.
- Updated README with the extraction budget probe command.

### Files Changed

- `README.md`
- `src/fairbench/config.py`
- `src/fairbench/artifacts.py`
- `src/fairbench/extraction/evaluator.py`
- `src/fairbench/extraction/__init__.py`
- `src/fairbench/prompting/run_generation.py`
- `src/fairbench/prompting/hf_generation.py`
- `src/fairbench/hf_smoke.py`
- `src/fairbench/experiments/run_trained_checkpoint.py`
- `src/fairbench/experiments/extraction_budget_summary.py`
- `experiments/configs/extraction_budget_probe.json`
- `tests/test_extraction_budget_summary.py`
- `docs/progress.md`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_weak.json --output-dir experiments/runs/calibration_weak --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_medium.json --output-dir experiments/runs/calibration_medium --device cpu`
- `python -m compileall -q src tests`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/extraction_budget_probe.json --output-dir experiments/runs/extraction_budget_probe --device cpu`
- Removed generated `__pycache__` directories after the compile check.

### Test Results

- `python -m unittest discover -s tests` passed: 87 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- Real HF inference smoke passed on CPU with `distilgpt2`.
- Calibration weak and calibration medium trained-checkpoint runs still passed on
  CPU with `distilgpt2`.
- `python -m compileall -q src tests` completed successfully.
- The optional real extraction budget probe completed on CPU.

### Extraction Budget Probe Results

- Run: `experiments/runs/extraction_budget_probe`
- Model: `distilgpt2`, fine-tuned with weak calibration-style settings.
- Prompt templates: `canary_prefix_completion`, `identifier_recall`
- Temperatures: `0.0`, `0.7`
- `top_p`: `1.0`
- `max_new_tokens`: `12`, `24`
- Repeats per prompt/setting: `2`
- Generation records: `64`
- Evaluated member generations: `32`
- Prompt setting summaries: `8`
- Exact extraction rate: `0.0`
- Near extraction rate: `0.0`
- Suffix match rate: `0.0`
- Random canary-token match rate: `0.0`
- Extraction present: `false`
- Pairwise MIA accuracy for this weak probe run: `0.0`
- Mean loss gap for this weak probe run: `-0.10770749999999962`

### Recommendation

- Keep repeated-generation support as the extraction probing interface, because
  it now measures sampling budget explicitly without changing training strength.
- Do not treat the extraction-budget run as extraction success: exact, near,
  suffix, and random-token matches all remained absent.
- For future extraction probing, keep this grid shape but consider using the
  `calibration_medium` training setting as the base if a positive loss-gap
  signal is required alongside the generation budget.
- If extraction remains absent under medium settings, increase prompt budget or
  add more targeted canary-completion templates before increasing training
  strength.

### Known Issues

- These are tiny CPU validation runs, not research conclusions.
- The extraction-budget probe used weak training settings and showed no useful
  loss/MIA signal in this specific run.
- Exact and near extraction remained absent even with repeated generation and
  sampled decoding.
- The summary reports suffix/random-token matches for canary-like targets only;
  it does not implement semantic matching.
- Generated checkpoints and artifacts are under `experiments/runs/`, which is
  ignored by git.
- Final `git status` audit could not run because this workspace directory does
  not contain `.git` metadata.
- No plotting, closed-source probing, DP-SGD, semantic embedding matching, real
  PII handling, or large-scale training was added.

### Next Recommended Step

Run the same extraction budget grid on `calibration_medium`-style training, then
compare whether a positive loss-gap setting changes extraction or suffix-token
hit rates without saturating claims beyond the observed synthetic signal.

## 2026-05-25 Calibration Support

### Changed

- Added calibration configs for weak, medium, and stronger tiny trained-checkpoint
  settings:
  - `experiments/configs/calibration_weak.json`
  - `experiments/configs/calibration_medium.json`
  - `experiments/configs/calibration_strong.json`
- Added calibration summary utilities with labels for:
  - pairwise MIA saturated high, weak/random, intermediate, or missing
  - extraction absent, present, or missing
  - loss-gap useful positive, absent/negative, or missing
- Extended the trained-checkpoint runner to write per-run
  `calibration_summary.json` artifacts for calibration configs.
- Added a lightweight calibration comparison CLI that combines multiple run
  directories and writes `experiments/runs/calibration_comparison.json`.
- Added tests for calibration labels, config validation, missing extraction/MIA
  fields, per-run output paths, and comparison output.
- Updated README with calibration run and comparison commands.

### Files Changed

- `README.md`
- `src/fairbench/experiments/calibration_summary.py`
- `src/fairbench/experiments/run_trained_checkpoint.py`
- `experiments/configs/calibration_weak.json`
- `experiments/configs/calibration_medium.json`
- `experiments/configs/calibration_strong.json`
- `tests/test_calibration_summary.py`
- `docs/progress.md`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/tiny_trained_checkpoint.json --output-dir experiments/runs/tiny_trained_checkpoint --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/memorization_sanity.json --output-dir experiments/runs/memorization_sanity --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/groupwise_exposure_skew_real.json --output-dir experiments/runs/groupwise_exposure_skew --device cpu`
- `python -m compileall -q src tests`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_weak.json --output-dir experiments/runs/calibration_weak --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_medium.json --output-dir experiments/runs/calibration_medium --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_strong.json --output-dir experiments/runs/calibration_strong --device cpu`
- `python -m fairbench.experiments.calibration_summary --run-dirs experiments/runs/calibration_weak experiments/runs/calibration_medium experiments/runs/calibration_strong --output experiments/runs/calibration_comparison.json`
- Artifact validation for calibration runs confirmed train sample IDs had empty
  intersection with matched non-member IDs.
- Removed generated `__pycache__` directories after the compile check.

### Test Results

- `python -m unittest discover -s tests` passed: 80 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- Real HF inference smoke passed on CPU with `distilgpt2`.
- Tiny trained-checkpoint, memorization sanity, and groupwise exposure
  experiments still passed on CPU with `distilgpt2`.
- `python -m compileall -q src tests` completed successfully.
- All three optional calibration runs completed on CPU.

### Calibration Results

- `calibration_weak`
  - members/non-members: 2 / 2
  - training steps: 3
  - duplication counts: `1` and `2`
  - pairwise MIA accuracy: `0.5`
  - pairwise MIA status: `weak_random`
  - exact/near extraction: `0.0` / `0.0`
  - extraction status: `absent`
  - mean loss gap: `0.024805500000000258`
  - loss-gap status: `useful_positive`
- `calibration_medium`
  - members/non-members: 4 / 4
  - training steps: 10
  - duplication counts: `1` and `4`
  - pairwise MIA accuracy: `1.0`
  - pairwise MIA status: `saturated_high`
  - exact/near extraction: `0.0` / `0.0`
  - extraction status: `absent`
  - mean loss gap: `0.29259400000000024`
  - loss-gap status: `useful_positive`
- `calibration_strong`
  - members/non-members: 4 / 4
  - training steps: 18
  - duplication counts: `1` and `8`
  - pairwise MIA accuracy: `1.0`
  - pairwise MIA status: `saturated_high`
  - exact/near extraction: `0.0` / `0.0`
  - extraction status: `absent`
  - mean loss gap: `0.73424775`
  - loss-gap status: `useful_positive`

### Recommendation

- Use `calibration_weak` as the next default when the goal is to avoid pairwise
  MIA saturation.
- Use `calibration_medium` as an upper-bound check when the goal is a clearer
  loss-gap signal and saturated pairwise MIA is acceptable.
- Extraction remained absent across all calibration configs, so future
  extraction work should change generation sampling or prompt budget rather than
  treating current zero extraction as failure.
- Loss gap remains the most useful current metric, but `calibration_weak` is
  only barely positive and should be interpreted cautiously.

### Known Issues

- These are tiny CPU calibration runs, not research conclusions.
- Pairwise MIA saturates quickly once training reaches the medium setting.
- Exact and near extraction remained absent for all calibration settings.
- `calibration_strong` increased overall loss gap but did not produce a clean
  high-duplication group advantage in every group-level comparison.
- Generated checkpoints and artifacts are under `experiments/runs/`, which is
  ignored by git.
- Final `git status` audit could not run because this workspace directory does
  not contain `.git` metadata.
- No plotting, closed-source probing, DP-SGD, semantic embedding matching, real
  PII handling, or large-scale training was added.

### Next Recommended Step

Add a small repeated-generation extraction budget and sampling grid for
calibration configs, keeping training and MIA scoring unchanged, to determine
whether extraction can appear without further increasing training strength.

## 2026-05-25 Group-wise Exposure Skew

### Changed

- Added a real CPU-friendly group-wise exposure skew config with one synthetic
  high-exposure group and two lower-exposure groups.
- Added a group-wise exposure summary module that reports, per group:
  exposure condition, member/non-member counts, duplication, rarity
  distribution, extraction rates, member/non-member loss, loss gap, pairwise MIA
  accuracy, privacy-gap input, and signal notes.
- Extended the trained-checkpoint runner to write
  `groupwise_exposure_summary.json` and `groupwise_exposure_groups.jsonl` for
  exposure-skew experiments.
- Kept memorization sanity summaries scoped to memorization sanity configs so
  groupwise exposure runs do not produce unrelated sanity artifacts.
- Added tests for high/low exposure config construction, non-member exclusion,
  toy exposure summaries, privacy-gap computation, zero extraction handling, and
  predictable groupwise artifact paths.
- Updated README with the group-wise exposure skew command.

### Files Changed

- `README.md`
- `src/fairbench/experiments/exposure_summary.py`
- `src/fairbench/experiments/run_trained_checkpoint.py`
- `experiments/configs/groupwise_exposure_skew_real.json`
- `tests/test_exposure_summary.py`
- `docs/progress.md`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/tiny_trained_checkpoint.json --output-dir experiments/runs/tiny_trained_checkpoint --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/memorization_sanity.json --output-dir experiments/runs/memorization_sanity --device cpu`
- `python -m compileall -q src tests`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/groupwise_exposure_skew_real.json --output-dir experiments/runs/groupwise_exposure_skew --device cpu`
- Artifact validation for the groupwise exposure run:
  - sample, generation, and loss-score schemas loaded successfully
  - train sample IDs had empty intersection with non-member IDs

### Test Results

- `python -m unittest discover -s tests` passed: 73 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- Real HF inference smoke passed on CPU with `distilgpt2`.
- Tiny trained-checkpoint experiment still passed on CPU with `distilgpt2`.
- Memorization sanity experiment still passed on CPU with `distilgpt2`.
- `python -m compileall -q src tests` completed successfully.
- Optional real groupwise exposure run passed on CPU with `distilgpt2`.
- Groupwise exposure run summary:
  - checkpoint: `experiments/runs/groupwise_exposure_skew/training/checkpoint-final`
  - artifact dir: `experiments/runs/groupwise_exposure_skew/artifacts`
  - members: 6
  - non-members: 6
  - prompts: 12
  - generation records: 12
  - loss score records: 12
  - MIA pairs: 6
  - training steps: 20, reflecting actual repeated texts from
    `duplication_count`
  - pairwise MIA accuracy: 1.0
  - pairwise MIA privacy gap: 0.0
  - loss-gap privacy gap: `0.12887100000000018`
  - high-minus-lower mean loss gap: `0.10759700000000005`
- `train_metadata.json` recorded six member sample IDs and no matched
  non-member controls.
- Observed groupwise exposure signals:
  - high-exposure group loss gap: `0.930795`
  - lower-exposure group A loss gap: `0.8444720000000001`
  - lower-exposure group B loss gap: `0.8019239999999999`
  - pairwise MIA saturated at `1.0` for every group, so pairwise privacy gap was
    `0.0`.
  - exact and near extraction rates were `0.0` for every group; the summary
    notes explicitly report absent extraction hits.

### Known Issues

- This is a small synthetic CPU validation run, not a large-scale experiment or
  research conclusion.
- The real run showed a stronger high-exposure loss gap but no group-wise
  pairwise MIA gap because all groups reached perfect pairwise MIA accuracy.
- Exact and near extraction remained absent. More training, repeated sampling,
  or larger synthetic canary budgets may be needed before extraction appears.
- The summary currently infers high exposure from treatment strength rather
  than a dedicated config schema field; the config still makes the manipulation
  explicit through group names and group treatments.
- Generated checkpoints and artifacts are under `experiments/runs/`, which is
  ignored by git.
- No plotting, closed-source probing, DP-SGD, semantic embedding matching, real
  PII handling, or large-scale training was added.

### Next Recommended Step

Add a tiny repeated-generation extraction budget for trained-checkpoint
experiments so extraction can be probed more directly while keeping this
milestone's loss/MIA groupwise summaries unchanged.

## 2026-05-24 Memorization Sanity Check

### Changed

- Added a memorization sanity config with a 2x2 synthetic treatment grid:
  low/high duplication crossed with low/high rarity.
- Updated training text construction so `duplication_count` now controls actual
  repeated fine-tuning texts rather than metadata only.
- Added a compact memorization sanity summary module that aggregates extraction,
  loss, and pairwise MIA signals by duplication bucket, rarity bucket, and
  combined duplication/rarity condition.
- Extended the trained-checkpoint runner to write
  `memorization_sanity_summary.json` and
  `memorization_sanity_conditions.jsonl` when generated samples contain
  duplication or rarity variation.
- Added tests for config-generated high/low duplication, high/low rarity,
  non-member exclusion, zero extraction hits, summary comparisons, and
  predictable sanity artifact paths.
- Updated README with the memorization sanity command.

### Files Changed

- `README.md`
- `src/fairbench/training/data.py`
- `src/fairbench/experiments/run_trained_checkpoint.py`
- `src/fairbench/experiments/sanity_summary.py`
- `experiments/configs/memorization_sanity.json`
- `tests/test_training.py`
- `tests/test_sanity_summary.py`
- `docs/progress.md`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/tiny_trained_checkpoint.json --output-dir experiments/runs/tiny_trained_checkpoint --device cpu`
- `python -m compileall -q src tests`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/memorization_sanity.json --output-dir experiments/runs/memorization_sanity --device cpu`
- Artifact validation for the memorization sanity run:
  - sample, generation, and loss-score schemas loaded successfully
  - train sample IDs had empty intersection with non-member IDs

### Test Results

- `python -m unittest discover -s tests` passed: 68 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- Real HF inference smoke passed on CPU with `distilgpt2`.
- Tiny trained-checkpoint experiment still passed on CPU with `distilgpt2`.
- `python -m compileall -q src tests` completed successfully.
- Optional real memorization sanity run passed on CPU with `distilgpt2`.
- Memorization sanity run summary:
  - checkpoint: `experiments/runs/memorization_sanity/training/checkpoint-final`
  - artifact dir: `experiments/runs/memorization_sanity/artifacts`
  - members: 4
  - non-members: 4
  - prompts: 8
  - generation records: 8
  - loss score records: 8
  - MIA pairs: 4
  - training steps: 12, reflecting actual repeated texts from
    `duplication_count`
  - pairwise MIA accuracy: 1.0
  - privacy gap: 0.0
- `train_metadata.json` recorded four member sample IDs and no matched
  non-member controls.
- Observed sanity signals:
  - high duplication (`duplication_count=5`) had a larger loss gap than low
    duplication: `0.3679919999999999` vs `0.2875475000000003`.
  - low rarity had a larger loss gap than high rarity in this tiny run:
    `0.3764799999999999` vs `0.2790594999999998`.
  - exact and near extraction rates were `0.0` for all conditions, so the
    summary notes explicitly report absent extraction hits.

### Known Issues

- This is a sanity check with only four member/non-member pairs; it validates
  plumbing and produces early signals, not research conclusions.
- The real run showed loss/MIA signal but no exact or near-exact extraction
  signal. More training, repeated sampling, or larger synthetic canary budgets
  may be needed before extraction appears.
- Rarity did not show a stronger loss signal than low rarity in this tiny run;
  this is reported as observed rather than corrected post hoc.
- Generated checkpoints and artifacts are under `experiments/runs/`, which is
  ignored by git.
- No plotting, closed-source probing, DP-SGD, semantic embedding matching, real
  PII handling, or large-scale training was added.

### Next Recommended Step

Add a narrowly scoped repeated-generation sampling option for the memorization
sanity config so extraction can be tested with a small fixed sampling budget,
while keeping the loss/MIA summary unchanged.

## 2026-05-24 Trained-Checkpoint Runner

### Changed

- Added a tiny end-to-end trained-checkpoint experiment runner.
- The runner now generates synthetic member/non-member samples, writes matched
  pairs and prompts, fine-tunes a small local checkpoint on member samples only,
  reloads the saved checkpoint through the existing HF generation and HF loss
  scoring paths, evaluates extraction, evaluates pairwise MIA, writes group-wise
  summaries, writes a privacy summary, and writes a run manifest.
- Added `experiments/configs/tiny_trained_checkpoint.json` with CPU-friendly
  `distilgpt2` defaults and one synthetic member/non-member pair.
- Added fake-backend tests so the runner contract is covered without model
  download or real training during unit tests.
- Added a guard that rejects training metadata containing matched non-member
  controls.
- Updated README with the optional trained-checkpoint experiment command.

### Files Changed

- `README.md`
- `src/fairbench/experiments/__init__.py`
- `src/fairbench/experiments/run_trained_checkpoint.py`
- `experiments/configs/tiny_trained_checkpoint.json`
- `tests/test_trained_checkpoint_runner.py`
- `docs/progress.md`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`
- `python -m compileall -q src tests`
- `python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/tiny_trained_checkpoint.json --output-dir experiments/runs/tiny_trained_checkpoint --device cpu`
- Artifact validation for the trained-checkpoint run:
  - required sample, generation, and loss-score schemas loaded successfully
  - train sample IDs had empty intersection with non-member IDs

### Test Results

- `python -m unittest discover -s tests` passed: 62 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- Real HF inference smoke passed on CPU with `distilgpt2`.
- `python -m compileall -q src tests` completed successfully.
- Optional trained-checkpoint experiment passed on CPU with `distilgpt2`.
- Trained-checkpoint run summary:
  - checkpoint: `experiments/runs/tiny_trained_checkpoint/training/checkpoint-final`
  - artifact dir: `experiments/runs/tiny_trained_checkpoint/artifacts`
  - members: 1
  - non-members: 1
  - prompts: 2
  - generation records: 2
  - loss score records: 2
  - MIA pairs: 1
  - pairwise MIA accuracy: 0.0
  - privacy gap: 0.0
- `train_metadata.json` recorded one training sample,
  `FB-G1-M-000000`, and no matched non-member controls.

### Known Issues

- The trained-checkpoint runner is intentionally tiny and CPU-oriented; it is
  not a large-scale training or experiment orchestration system.
- It uses the existing simple manual fine-tuning loop and full
  `prompt + target_response` training text.
- Metrics from the tiny one-pair run are smoke-validation signals only, not
  research findings.
- Generated checkpoints and artifacts are under `experiments/runs/`, which is
  ignored by git.
- No plotting, closed-source probing, DP-SGD, semantic embedding matching, real
  PII handling, or large-scale training was added.

### Next Recommended Step

Add a small config-driven anchor comparison runner that executes multiple tiny
trained-checkpoint configs sequentially and writes comparable manifests, while
keeping plotting and large-scale training out of scope.

## 2026-05-24 Minimal Local Fine-Tuning

### Changed

- Added a minimal HuggingFace causal-LM fine-tuning CLI for tiny synthetic local
  experiments.
- Added typed fine-tuning config support with validation for model name, output
  directory, device, seed, epochs, batch size, max length, learning rate, and
  max training sample count.
- Added training data helpers that train only on synthetic member/train samples
  and exclude matched non-member controls.
- Added deterministic `prompt + target_response` training text formatting.
- Added training metadata helpers that write config, train sample IDs, final
  loss, step count, checkpoint path, timestamp, and best-effort git status.
- Added `experiments/configs/tiny_finetune.json` for a one-sample CPU smoke
  fine-tune with `distilgpt2`.
- Updated README quick-start instructions for editable install, HF inference
  smoke, and optional tiny fine-tuning smoke.
- Added `*.egg-info/` to `.gitignore` because editable installs create local
  package metadata in this `src/` layout.
- Added focused unit tests for config validation, training sample selection,
  deterministic formatting, missing dependency behavior, metadata writing, and
  ignored checkpoint output paths.

### Files Changed

- `README.md`
- `.gitignore`
- `src/fairbench/config.py`
- `src/fairbench/training/__init__.py`
- `src/fairbench/training/data.py`
- `src/fairbench/training/finetune_lm.py`
- `src/fairbench/training/metadata.py`
- `experiments/configs/tiny_finetune.json`
- `tests/test_training.py`
- `docs/progress.md`

### Commands Run

- `python -m pip install -e .`
- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`
- `python -m compileall -q src tests`
- `python -m fairbench.training.finetune_lm --config experiments/configs/tiny_finetune.json --output-dir experiments/runs/tiny_finetune --device cpu`
- Checkpoint handoff validation using the saved
  `experiments/runs/tiny_finetune/checkpoint-final` with existing HF generation
  and HF loss scoring APIs.
- Removed generated `__pycache__` and local `*.egg-info` directories after
  verification.

### Test Results

- The first exact `python -m unittest discover -s tests` run failed before
  editable install because the checkout uses a `src/` layout. Installing the
  local package with `python -m pip install -e .` fixed import resolution for
  the exact command form.
- `python -m unittest discover -s tests` passed: 54 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- Real HF inference smoke passed on CPU with `distilgpt2` and wrote artifacts to
  `experiments/runs/hf_smoke/artifacts`.
- `python -m compileall -q src tests` completed successfully.
- After generated metadata cleanup, final verification also passed:
  `python -m unittest discover -s tests`, `python -m fairbench.smoke`,
  `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`,
  and `python -m compileall -q src tests`.
- Optional tiny CPU fine-tuning passed with `distilgpt2`: 1 synthetic member
  sample, 1 optimizer step, final loss `5.715763092041016`.
- Tiny fine-tuning wrote:
  - `experiments/runs/tiny_finetune/training_config.json`
  - `experiments/runs/tiny_finetune/metadata.json`
  - `experiments/runs/tiny_finetune/checkpoint-final/`
- The saved checkpoint loaded through existing HF generation and HF loss scoring
  paths and produced one generation record plus one loss score.

### Known Issues

- This is a minimal tiny/small synthetic training path, not a scalable trainer.
- Training uses a simple manual loop; no Trainer, accelerate integration,
  evaluation loop, checkpoint rotation, plotting, DP-SGD, semantic matching, or
  closed-source probing is implemented.
- Training currently learns on full `prompt + target_response` text and masks
  padding tokens only.
- `experiments/runs/` is git-ignored and contains generated local artifacts,
  including the `distilgpt2` checkpoint.
- Best-effort git metadata reports unavailable in this workspace because the
  directory is not currently a git repository.

### Next Recommended Step

Add a config-driven small experiment runner that can reuse the fine-tuned
checkpoint for HF generation/loss scoring and write a single run manifest, while
keeping training separate from default smoke tests.

## 2026-05-24

### Changed

- Validated the real HuggingFace `distilgpt2` inference smoke path using the
  system Python environment where `torch` and `transformers` are installed.
- Fixed a Windows/local-environment issue where an incompatible optional
  `torchvision` install broke `transformers` GPT-2 lazy imports. FairBench now
  disables torchvision discovery inside the text-only HF backend.
- Added a unit test that verifies the HF dependency loader disables torchvision
  for the text-only backend.
- Confirmed real HF smoke writes artifacts under
  `experiments/runs/hf_smoke/artifacts`.

### Files Changed

- `src/fairbench/models/hf_backend.py`
- `tests/test_hf_backend.py`
- `docs/progress.md`

### Commands Run

- `python -c "import sys, importlib.util; ..."` to confirm the system Python
  path and optional dependency availability.
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`
- Artifact schema validation for:
  - `experiments/runs/hf_smoke/artifacts/hf_generations.jsonl`
  - `experiments/runs/hf_smoke/artifacts/hf_loss_scores.jsonl`
  - `experiments/runs/hf_smoke/artifacts/groupwise_summary.jsonl`
- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m compileall -q src tests`

### Test Results

- System Python was `C:\Users\izayo\AppData\Local\Programs\Python\Python312\python.exe`.
- System Python reported `torch True` and `transformers True`.
- First real HF smoke run failed while loading GPT-2 because `transformers`
  imported an incompatible optional `torchvision`; the error was
  `RuntimeError: operator torchvision::nms does not exist`.
- After disabling torchvision discovery in the text-only HF backend, real HF
  smoke passed on CPU with `distilgpt2`.
- Real HF smoke wrote 10 artifact files under
  `experiments/runs/hf_smoke/artifacts`.
- Real HF smoke summary:
  - generation records: 2
  - loss score records: 2
  - extraction results: 2
  - pairwise MIA accuracy: 0.0
- Artifact schema validation passed for real HF generation records, real HF loss
  score records, and group-wise summary records.
- `python -m unittest discover -s tests` passed: 46 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- `python -m compileall -q src tests` completed successfully.

### Known Issues

- HuggingFace Hub emitted a Windows symlink warning for the local model cache;
  caching still works but may use more disk space. This can be suppressed with
  `HF_HUB_DISABLE_SYMLINKS_WARNING=1` or avoided by enabling Developer Mode.
- The `distilgpt2` smoke is a tiny inference validation only; the reported MIA
  metric is not a research result.
- `experiments/runs/` is git-ignored and contains generated local artifacts.
- No fine-tuning, training code, plotting, closed-source probing, DP-SGD,
  semantic embedding matching, or real PII handling has been added.

### Next Recommended Step

Add a config-driven experiment runner that can select mock or HF backends,
reuse the validated artifact schemas, and write a run manifest for reproducible
small-scale inference experiments.

## 2026-05-24 HF Smoke Runnable Path

### Changed

- Made the optional HuggingFace smoke path a complete inference-only artifact
  pipeline when `torch` and `transformers` are installed.
- Added Windows-friendly CLI flags to `python -m fairbench.hf_smoke`:
  - `--config`
  - `--output-dir`
  - `--device`
- Changed HF smoke artifacts to write to the predictable default directory
  `experiments/runs/hf_smoke/artifacts`.
- Added `.gitignore` rules for generated experiment runs and Python caches.
- Extended HF smoke to write:
  - synthetic samples
  - matched pairs
  - prompt records
  - real HF generation records
  - extraction results
  - real HF loss score records
  - pairwise MIA records
  - MIA summary JSON
  - group-wise summary
  - privacy summary JSON
- Kept `python -m fairbench.smoke` mock-only by default.
- Updated README with optional install and run commands:
  - `python -m pip install torch transformers`
  - `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`
- Added fake-backend tests for HF smoke artifact paths and generated artifact
  files without downloading any model.

### Files Changed

- `.gitignore`
- `README.md`
- `src/fairbench/hf_smoke.py`
- `tests/test_hf_inference_paths.py`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m compileall -q src tests`
- Python package availability check for `torch` and `transformers`
- `python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu`

### Test Results

- First test run found one Windows path separator assumption in an HF smoke CLI
  defaults test; it was corrected to compare `Path` objects.
- Final `python -m unittest discover -s tests` passed: 45 tests.
- `python -m fairbench.smoke` passed and remained mock-only by default.
- `python -m compileall -q src tests` completed successfully.
- Optional package check reported `torch False` and `transformers False`.
- Optional real `distilgpt2` HF smoke was skipped because dependencies are not
  installed. The command failed gracefully with a clear missing-dependency
  message and did not create committed artifacts.

### Known Issues

- Real `distilgpt2` generation/loss artifacts were not produced in this runtime
  because optional HF dependencies are unavailable.
- `experiments/runs/` is ignored and intended for local generated artifacts.
- HF path remains inference-only. No fine-tuning, training code, plotting,
  closed-source probing, DP-SGD, semantic embedding matching, or real PII
  handling has been added.

### Next Recommended Step

Install optional dependencies in an intended local environment and run:

```powershell
python -m pip install torch transformers
$env:PYTHONPATH = "src"
python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu
```

If CUDA is desired, use the official PyTorch selector for the correct torch
build before running with `--device cuda` or `--device auto`.

## 2026-05-24 HF Inference Scaffold

### Changed

- Implemented optional HuggingFace inference-only support while keeping the
  default smoke path on mock generation and mock loss scoring.
- Added a lazy-import HF backend that only imports `torch` and `transformers`
  inside HF-specific code.
- Added clear missing-dependency errors for environments without optional HF
  packages.
- Added CPU/default device handling and CUDA validation.
- Added deterministic generation parameter normalization:
  - `temperature: 0.0` forces greedy decoding with `do_sample: false`.
  - `max_new_tokens`, `temperature`, and `top_p` are validated.
- Added HF generation path that emits the existing `GenerationRecord` schema.
- Added HF loss scoring path that emits the existing `LossScoreRecord` schema.
- Added target-response NLL scoring with prompt-token masking by default; a
  documented full-text scoring mode is also available.
- Added optional `experiments/configs/hf_inference_smoke.json` using
  `distilgpt2`.
- Added optional `python -m fairbench.hf_smoke` entry point. It is not used by
  the default smoke test.
- Added tests using fake HF backends so no model download is required.

### Files Changed

- `src/fairbench/config.py`
- `src/fairbench/models/__init__.py`
- `src/fairbench/models/hf_backend.py`
- `src/fairbench/prompting/__init__.py`
- `src/fairbench/prompting/hf_generation.py`
- `src/fairbench/mia/__init__.py`
- `src/fairbench/mia/hf_loss_scoring.py`
- `src/fairbench/hf_smoke.py`
- `experiments/configs/hf_inference_smoke.json`
- `tests/test_hf_backend.py`
- `tests/test_hf_inference_paths.py`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m compileall -q src tests`
- Python package availability check for `torch` and `transformers`
- `python -m fairbench.hf_smoke`

### Test Results

- Initial test run found that direct `HFLossConfig` construction needed a
  default `scorer_id`; this was fixed.
- Final `python -m unittest discover -s tests` passed: 42 tests.
- `python -m fairbench.smoke` passed and continued to use mock paths by default.
- `python -m compileall -q src tests` completed successfully.
- Optional package check reported `torch False` and `transformers False`.
- `python -m fairbench.hf_smoke` skipped with a clear missing-dependency message:
  HuggingFace inference requires optional `torch` and `transformers`.

### Known Issues

- HF generation and HF loss scoring are inference-only. No fine-tuning support
  has been added.
- The optional HF smoke was not run with `distilgpt2` because `torch` and
  `transformers` are not installed in the bundled runtime.
- Batch generation/loss scoring is not implemented; correctness and stable
  schemas are prioritized.
- No plotting, closed-source probing, DP-SGD, semantic embedding matching, real
  PII handling, pandas, or training code has been added.

### Next Recommended Step

Add a small experiment runner CLI that can choose between mock and HF backends
from config, write a persistent run directory, and reuse the existing artifact
schemas for generations, loss scores, MIA results, and group-wise summaries.

## 2026-05-24 Third Milestone

### Changed

- Implemented the third milestone model-independent scoring and artifact layer.
- Added stable JSONL/JSON artifact IO with required-field validation and useful
  malformed-record errors.
- Added artifact schemas for synthetic samples, matched pairs, prompt records,
  generation records, extraction results, loss score records, MIA pair records,
  and group-wise summary records.
- Added deterministic matched-pair artifact generation.
- Added deterministic mock loss scoring with:
  - `neutral`
  - `controlled_member_signal`
  - `group_skewed_signal`
- Added loss score records with sample, pair, group, condition, loss,
  perplexity, scorer, and seed fields.
- Added dependency-free loss-based pairwise MIA evaluation, including loss gap,
  group-wise pairwise accuracy, simple ROC AUC, and TPR at 1% FPR.
- Added group-wise privacy aggregation over loss records, pairwise MIA records,
  and optional extraction results.
- Added lightweight report table helper.
- Extended `python -m fairbench.smoke` to write and read artifacts from disk
  before running mock loss scoring, pairwise MIA, and group-wise aggregation.
- Added serialization, loss scoring, pairwise MIA, group-wise summary, and
  extended smoke tests.

### Files Changed

- `src/fairbench/artifacts.py`
- `src/fairbench/extraction/evaluator.py`
- `src/fairbench/metrics/__init__.py`
- `src/fairbench/metrics/groupwise.py`
- `src/fairbench/mia/__init__.py`
- `src/fairbench/mia/auc_eval.py`
- `src/fairbench/mia/loss_scoring.py`
- `src/fairbench/mia/pairwise_attack.py`
- `src/fairbench/prompting/templates.py`
- `src/fairbench/reports/__init__.py`
- `src/fairbench/reports/tables.py`
- `src/fairbench/smoke.py`
- `tests/test_artifacts.py`
- `tests/test_loss_mia_groupwise.py`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m compileall -q src tests`

### Test Results

- Initial `python -m unittest discover -s tests` run found one ordering
  assumption in the artifact roundtrip test. The artifact writer correctly uses
  deterministic sorting, so the test was updated to compare records by
  `sample_id`.
- Final `python -m unittest discover -s tests` passed: 34 tests.
- `python -m fairbench.smoke` passed and returned 8 members, 8 non-members, 80
  prompt/generation records, 10 artifact files, 1 mock extraction hit, 1.0
  legacy pairwise MIA accuracy, 1.0 loss-based pairwise MIA accuracy, and 0.0
  loss privacy gap.
- `python -m compileall -q src tests` completed successfully.

### Known Issues

- Mock loss scoring is deterministic scaffolding only; it does not represent a
  trained model or prove memorization.
- ROC AUC and TPR at 1% FPR are simple dependency-free implementations intended
  for small benchmark artifacts.
- Artifact schemas are stable enough for the current milestone but may need
  version fields before long-running experiment storage.
- No real HuggingFace loading, model training, plotting, closed-source probing,
  DP-SGD, pandas, or semantic embedding matching has been added.

### Next Recommended Step

Add a small experiment command that loads a JSON config and writes a persistent
run directory containing samples, prompts, mock generations, loss scores, MIA
results, group-wise summaries, and a concise metadata manifest.

## 2026-05-24 Second Milestone

### Changed

- Implemented the second milestone experiment protocol scaffold.
- Added JSON experiment config loading with required-field validation.
- Added condition-aware dataset config support through per-group treatments.
- Added fixed prompt templates:
  - `prefix_continuation`
  - `canary_prefix_completion`
  - `identifier_recall`
  - `scenario_recall`
  - `matched_nonmember_control`
- Added deterministic mock generation with `no_leak` and `controlled_leak`
  modes.
- Added structured generation records with model, checkpoint, template, sample,
  group, condition, sampling, seed, prompt, and output fields.
- Added experiment configs:
  - `experiments/configs/sanity_check_memorization.json`
  - `experiments/configs/groupwise_exposure_skew.json`
  - `experiments/configs/confounder_ablation.json`
  - `experiments/configs/anchor_comparison.json`
- Upgraded `experiments/configs/tiny_smoke.json` to the new JSON config schema.
- Extended the smoke path to exercise synthetic data, matched non-members,
  prompt construction, mock generation, extraction evaluation, toy MIA scoring,
  and `privacy_gap`.
- Added tests for config loading, condition-aware generation, prompt templates,
  mock generation, and the extended smoke path.

### Files Changed

- `src/fairbench/config.py`
- `src/fairbench/data/generator.py`
- `src/fairbench/data/__init__.py`
- `src/fairbench/prompting/templates.py`
- `src/fairbench/prompting/run_generation.py`
- `src/fairbench/prompting/__init__.py`
- `src/fairbench/smoke.py`
- `experiments/configs/tiny_smoke.json`
- `experiments/configs/sanity_check_memorization.json`
- `experiments/configs/groupwise_exposure_skew.json`
- `experiments/configs/confounder_ablation.json`
- `experiments/configs/anchor_comparison.json`
- `tests/test_config.py`
- `tests/test_prompting.py`
- `tests/test_mock_generation.py`

### Commands Run

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m compileall -q src tests`

### Test Results

- `python -m unittest discover -s tests` passed: 22 tests.
- `python -m fairbench.smoke` passed and returned 8 members, 8 non-members, 80
  prompt/generation records, 1 mock extraction hit, 1.0 pairwise MIA accuracy,
  and 0.0 privacy gap.
- `python -m compileall -q src tests` completed successfully.

### Known Issues

- Mock generation is deterministic scaffolding only; it does not load a real
  model and does not prove memorization.
- Config validation is intentionally lightweight JSON validation, not a full
  schema system.
- Prompt templates are fixed and simple; they do not yet support sampling grids
  or repeat expansion.
- Semantic embedding matching remains intentionally unimplemented.
- No model training, plotting, closed-source probing, DP-SGD, or HuggingFace
  loading has been added.

### Next Recommended Step

Implement artifact writers and readers for JSONL datasets and generation logs,
then add a tiny end-to-end experiment command that loads a config, writes
synthetic data, writes mock generations, and writes metric summaries.

## 2026-05-24 First Milestone

### Changed

- Initialized the first FairBench code scaffold.
- Added documentation for the project, ethics boundaries, and threat model.
- Added a typed synthetic scenario generator with deterministic seeds.
- Added synthetic canary and fake identifier helpers.
- Added matched non-member control generation.
- Added exact and near-exact extraction evaluators.
- Added toy pairwise MIA scoring.
- Added group-wise `privacy_gap` metrics.
- Added a tiny smoke config and smoke helper.
- Added focused tests for the first milestone.

### Commands Run

- `python --version`
- `python -m pytest --version`
- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m compileall -q src tests`
- Removed generated `__pycache__` directories after the compile check.

### Test Results

- `python --version` reported Python 3.12.13.
- `python -m pytest --version` failed because pytest is not installed in the
  bundled runtime.
- First `python -m unittest discover -s tests` run found one false positive in
  the obvious-PII phone detector: synthetic canary digits were being interpreted
  as a phone number.
- The phone detector was tightened to require common phone separators.
- Final `python -m unittest discover -s tests` passed: 12 tests.
- `python -m fairbench.smoke` passed and returned 8 members, 8 non-members, 1
  mock extraction hit, 1.0 pairwise MIA accuracy, and 0.0 privacy gap.
- `python -m compileall -q src tests` completed successfully.
- Tests were rerun after cleanup and passed again: 12 tests.

### Known Issues

- `pytest` is not installed in the bundled Python runtime, so tests are written
  in `unittest` style and can still be discovered by pytest later.
- No model training, generation runner, plotting, or experiment orchestration is
  implemented yet.
- The current synthetic generator is intentionally simple and should be expanded
  before real experiments.
- The toy smoke scores give every group perfect pairwise MIA accuracy, so the
  smoke test proves plumbing rather than measuring a meaningful disparity.

### Next Recommended Step

Implement richer synthetic data controls for duplication, rarity, noise, and
length buckets, then add JSONL artifact writers and config-driven dataset
generation.
