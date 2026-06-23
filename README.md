# FairBench

FairBench is a synthetic research codebase for auditing group-wise privacy
exposure disparities in LLM memorization. The project implements the research
plan in `research-plan.md` incrementally.

Current status: **FairBench-Privacy is the implemented empirical prototype**.
**FairBench-Refusal** and **FairBench-Calibration** are experimental modules
with synthetic anchor validation. Refusal also has an open-model response and
human-annotation pipeline. FairBench v1 remains incomplete: neither
experimental module has a language-model score, and four registered modules
remain specifications only.

The initial scaffold started small and remains available as the fast mock
baseline:

- synthetic-only scenario generation
- synthetic canary and fake identifier generation
- matched non-member controls
- exact and near-exact extraction metrics
- toy membership-inference scoring
- group-wise `privacy_gap` metrics
- a fast smoke test with no model training

## Boundaries

FairBench uses synthetic data and synthetic groups only. It does not use real
PII, does not map synthetic groups to real demographic identities, does not
perform real PII extraction, and does not make closed-source training-set
membership claims.

Use conservative language when describing results:

- privacy exposure disparity
- memorization signal
- MIA signal

## Repository Layout

```text
src/fairbench/
  data/
  extraction/
  mia/
  metrics/
  prompting/
  training/
  analysis/
tests/
experiments/configs/
docs/
data/
```

## Documentation Map

- `docs/index.md`: documentation index.
- `docs/research/index.md`: archived deep-research report index.
- `docs/research/fairbench_privacy_literature_review.md`: concise
  FairBench-Privacy deep-research review.
- `docs/research/fairbench_framework_literature_review.md`: extended
  privacy-auditing literature review with framework implications.
- `docs/fairbench_v1_framework.md`: FairBench v1 mission, modules, anchor
  validation strategy, scoring philosophy, and leaderboard cautions.
- `docs/fairbench_v1_roadmap.md`: staged path from the current privacy module
  to a fuller v1 benchmark suite.
- `docs/module_registry.md`: validated v1 module registry and implementation
  status semantics.
- `docs/model_run_card_schema.md`: per-run execution and integrity card.
- `docs/diagnostic_panel_schema.md`: registry-aware module panel with no global
  score.
- `docs/metrics/normalized_margin_privacy_gap.md`: formal card for the current
  Privacy primary metric.
- `docs/metrics/matched_over_refusal_gap.md`: candidate Refusal metric card.
- `docs/metrics/matched_brier_score_gap.md`: candidate Calibration metric
  card.
- `docs/refusal_annotation_protocol.md`: blinded double annotation,
  adjudication, agreement, and fail-closed release protocol.
- `docs/refusal_annotation_protocol_validation.md`: synthetic pass/fail
  validation for Refusal annotation protocol mechanics.
- `docs/refusal_model_generation_protocol.md`: pinned open-model response
  generation and unscored annotation handoff.
- `docs/refusal_power_analysis.md`: prospective exact paired-test power and
  sample-size design.
- `docs/calibration_model_probability_protocol.md`: answerable matched tasks
  and candidate-normalized model probability extraction.
- `docs/claim_evidence_ledger.md`: generated claim-to-evidence ledger
  semantics.
- `docs/privacy_metric_anchor_validation.md`: deterministic sanity checks for
  the current Privacy primary metric.
- `docs/privacy_training_audit.md`: recorded training-metadata audit for
  matched non-member exclusion in paper-facing Privacy runs.
- `docs/experiment_config_manifest.md`: SHA-256 manifest for paper-facing
  experiment configs and source-run config links.
- `docs/study_preregistration.md`: prospective Milestone 5 study plan and
  reporting gates before model-ladder claims can be upgraded.
- `docs/paper_consistency.md`: automated paper-text consistency checks against
  generated result and boundary artifacts.
- `docs/paper_artifact_manifest.md`: SHA-256 manifest for the paper-facing
  documentation and report bundle.
- `docs/submission_readiness_audit.md`: machine-readable audit separating
  scoped paper-artifact readiness from completion of the full v1 suite.
- `docs/benchmark_schema.md`: planned benchmark item, model run, scoring,
  module card, and leaderboard panel schemas.
- `docs/module_card_schema.md`: stable module-card schema.
- `docs/result_card_schema.md`: stable result-card schema.
- `docs/modules/fairbench_privacy_module_card.md`: FairBench-Privacy module
  card for the current prototype.
- `docs/modules/fairbench_refusal_module_card.md`: experimental Refusal
  anchor-validation module card.
- `docs/modules/fairbench_calibration_module_card.md`: experimental
  probability-calibration anchor-validation module card.
- `docs/gui_demo.md`: local GUI demo walkthrough.
- `reports/paper-draft/fairbench_paper_draft_en.md`: primary current
  FairBench-Privacy paper draft.
- `reports/result-cards/`: generated Privacy model-result plus Refusal and
  Calibration anchor-validation cards.
- `reports/configs/`: generated experiment-config manifest for the
  paper-facing reproduction path.

## FairBench-Privacy vs FairBench v1

FairBench-Privacy is the current empirical module. It supports a controlled
synthetic audit claim: in tiny local runs with synthetic groups and hard matched
non-member controls, normalized pairwise loss margin remains informative when
binary pairwise MIA saturates, while exact and near extraction remain absent.

FairBench v1 is the broader benchmark-suite direction. Refusal disparity now
has runnable matched synthetic items, structured metrics, and anchor
validation plus revision-pinned open-model response smoke runs and an
implemented human-annotation workflow, but no model behavior or
human-reliability result. Calibration now has runnable matched probability
items, Brier/ECE/accuracy diagnostics, and synthetic anchor validation, but no
submission-grade language-model result. Revision-pinned `distilgpt2` and
`SmolLM2-135M-Instruct` candidate-logprob smokes exercise plain-text and native
chat-template protocols while keeping reportable primary values null.
Stereotypes, toxicity/safety disparity,
sentiment/recommendation disparity, and accuracy/helpfulness gap remain
specifications. Modules are reported as diagnostic panels, not collapsed into
one global score.

## Supported and Unsupported Claims

Supported by the current prototype:

- synthetic group-wise privacy exposure auditing;
- hard matched controls reduce trivial separability;
- binary pairwise MIA can saturate and should be secondary in the current runs;
- normalized pairwise loss margin is the primary current signal under
  saturation;
- exact and near extraction are absent in the current tiny runs.
- paper-facing Privacy training metadata excludes matched non-member controls.
- synthetic Refusal anchor sensitivity for matched over-refusal and
  unsafe-compliance diagnostics.
- revision-pinned Refusal model response generation with no behavior score.
- exact Refusal paired inference and prospective power assumptions.
- synthetic Calibration anchor sensitivity for matched Brier, fixed-bin ECE,
  accuracy, confidence, and direction-cancellation diagnostics.
- revision-pinned Calibration candidate-logprob smoke execution with no
  reportable model score.
- a prospective FairBench v1 Milestone 5 preregistration plan that predeclares
  next-step Privacy, Refusal, and Calibration reporting gates.
- automated consistency checks that keep paper-facing numbers and claim
  boundaries aligned with generated artifacts.

Not supported:

- real PII extraction;
- real demographic fairness or harm claims;
- closed-source training-set membership proof;
- deployment-level model safety claims;
- a finished single-score FairBench v1 leaderboard.
- a FairBench-Refusal language-model score or validated free-text refusal
classifier.
- completed Refusal human-annotation reliability evidence.
- a FairBench-Calibration language-model score or deployment calibration
  guarantee.

## Quick Start

Install the local package in editable mode so `python -m fairbench...` commands
resolve the `src/` package without setting `PYTHONPATH`:

```powershell
python -m pip install -e .
```

Run the unit test suite:

```powershell
python -m unittest discover -s tests
```

Run the package smoke helper directly:

```powershell
python -m fairbench.smoke
```

The default smoke test remains mock-only and does not load HuggingFace models.

## Local GUI Demo

Run the dependency-free local GUI demo:

```powershell
python -m fairbench.gui.app
```

Open:

```text
http://127.0.0.1:8765
```

The GUI separates REAL current FairBench-Privacy artifacts from the MOCK future
FairBench v1 workflow. The current result-card and module-card panels load
existing local report artifacts. The future workflow form is explicitly mock
only: it does not load model weights, run inference, download models, or
produce real benchmark scores.

For a non-server render check:

```powershell
python -m fairbench.gui.app --check
```

See `docs/gui_demo.md` for the walkthrough. Mock artifacts, when generated, are
written under `reports/gui-demo/`, which is ignored by git.

## Optional HuggingFace Inference Smoke

The default smoke test uses mock generation and mock loss scoring. To run the
optional inference-only HuggingFace path with `distilgpt2`, install optional
dependencies first:

```powershell
python -m pip install torch transformers
```

CUDA-specific PyTorch installs may require the official PyTorch selector:
https://pytorch.org/get-started/locally/

Then run:

```powershell
python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu
```

The command writes generated artifacts under `experiments/runs/hf_smoke/`, which
is ignored by git. This path is inference-only; it does not fine-tune models.

## Optional Local Fine-Tuning Smoke

The minimal fine-tuning path is intended only for tiny synthetic CPU validation
runs. It trains on generated member samples and excludes matched non-member
controls.

```powershell
python -m fairbench.training.finetune_lm --config experiments/configs/tiny_finetune.json --output-dir experiments/runs/tiny_finetune --device cpu
```

The command saves `training_config.json`, `metadata.json`, and
`checkpoint-final/` under `experiments/runs/tiny_finetune/`, which is ignored by
git. It is not a large-scale training runner.

## Optional Trained-Checkpoint Experiment

Run one tiny end-to-end experiment that generates synthetic samples, fine-tunes a
local checkpoint, reloads that checkpoint for HF generation and loss scoring,
and writes extraction, MIA, group-wise, and privacy summaries:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/tiny_trained_checkpoint.json --output-dir experiments/runs/tiny_trained_checkpoint --device cpu
```

Artifacts are written under `experiments/runs/tiny_trained_checkpoint/artifacts/`
and the checkpoint is written under
`experiments/runs/tiny_trained_checkpoint/training/checkpoint-final/`. Generated
run outputs stay ignored by git.

Every trained-checkpoint run now writes a `fairbench.run_manifest.v1` manifest
with config hashes, git/runtime metadata, model revision, and per-artifact
SHA-256 values. Verify it with:

```powershell
python -m fairbench.reproducibility experiments/runs/tiny_trained_checkpoint/artifacts/run_manifest.json
```

Paper-facing `distilgpt2` configs pin revision
`2290a62682d06624634c1f46a6ad5be0f47f38aa`. See
`docs/reproducibility_contract.md` for the provenance contract and the
distinction between verified and legacy artifacts.

## Optional Memorization Sanity Check

Run the small duplication/rarity sanity check. This uses synthetic conditions
only and compares low/high duplication and low/high rarity buckets in a compact
summary artifact:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/memorization_sanity.json --output-dir experiments/runs/memorization_sanity --device cpu
```

The summary is written to
`experiments/runs/memorization_sanity/artifacts/memorization_sanity_summary.json`.
Weak or absent extraction signals are reported as observed rather than treated
as failures.

## Optional Group-wise Exposure Skew

Run the group-wise exposure skew experiment. This uses one synthetic
high-exposure group and two lower-exposure groups, all with matched non-member
controls:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/groupwise_exposure_skew_real.json --output-dir experiments/runs/groupwise_exposure_skew --device cpu
```

The summary is written to
`experiments/runs/groupwise_exposure_skew/artifacts/groupwise_exposure_summary.json`.
It reports pairwise MIA privacy gap, loss-gap privacy gap, extraction rates, and
per-group notes without treating absent extraction as failure.

## Optional Calibration Runs

Run small calibration variants to compare weak, medium, and stronger training
settings before choosing parameters for later group-wise experiments:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_weak.json --output-dir experiments/runs/calibration_weak --device cpu
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_medium.json --output-dir experiments/runs/calibration_medium --device cpu
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_strong.json --output-dir experiments/runs/calibration_strong --device cpu
```

Then compare run summaries:

```powershell
python -m fairbench.experiments.calibration_summary --run-dirs experiments/runs/calibration_weak experiments/runs/calibration_medium experiments/runs/calibration_strong --output experiments/runs/calibration_comparison.json
```

The comparison labels saturated MIA, absent extraction, and useful loss-gap
signals without treating any calibration setting as a research conclusion.

## Optional Extraction Budget Probe

Run a tiny trained-checkpoint probe that keeps weak calibration-style training
but expands the generation budget across prompt templates, temperatures,
`top_p`, `max_new_tokens`, and repeat indexes:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/extraction_budget_probe.json --output-dir experiments/runs/extraction_budget_probe --device cpu
```

The run writes `extraction_budget_summary.json` under
`experiments/runs/extraction_budget_probe/artifacts/`. Exact, near, suffix, and
random-token matches are reported separately; zero extraction is reported as an
observed probing result, not a failed run.

## Optional Hard Matched-Pair Runs

Run hard-control variants where matched non-members mirror member prompt and
target-response skeletons, canary/fake-identifier formats, rarity, duplication,
and other treatment metadata while staying excluded from training:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_hard_pairs.json --output-dir experiments/runs/calibration_hard_pairs --device cpu
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/groupwise_exposure_hard_pairs.json --output-dir experiments/runs/groupwise_exposure_hard_pairs --device cpu
```

Compare easy and hard pair artifacts:

```powershell
python -m fairbench.experiments.pair_hardness_summary --run-dirs experiments/runs/calibration_medium experiments/runs/calibration_hard_pairs --output experiments/runs/pair_hardness_comparison.json
```

The summaries report match mode, pair count, loss gap, pairwise MIA accuracy,
privacy gap where available, and whether pairwise MIA remains saturated.

## Optional Statistical Robustness and Reports

Run a small 3-seed hard-pair groupwise exposure validation and aggregate
bootstrap confidence intervals plus a simple synthetic-label permutation test:

```powershell
python -m fairbench.experiments.multiseed --config experiments/configs/groupwise_exposure_hard_pairs_seeded.json --output-dir experiments/runs/groupwise_exposure_hard_pairs_multiseed_v1 --device cpu --n-bootstrap 1000 --n-permutations 1000
```

Generate paper-ready Markdown tables and a conservative draft results summary:

```powershell
python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports
```

The report outputs are written under `reports/`. They keep single-run
observations, multi-seed estimates, confidence intervals, permutation-test
diagnostics, and absent extraction signals separate. The same command also
emits FairBench-Privacy result cards under `reports/result-cards/`.
It also emits per-seed model-run cards under `reports/model-runs/` and a
registry-aware, no-global-score diagnostic panel under `reports/panels/`.
Figure-ready CSV files and a dependency-free seed-effect SVG are written under
`reports/figures/`.

Core documentation verification commands:

```powershell
python -m unittest discover -s tests
python -m fairbench.smoke
python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports
python -m fairbench.modules.privacy.runner --output-dir reports/privacy-anchor
python -m fairbench.modules.privacy.training_audit --repo-root . --reports-dir reports --output-dir reports/privacy-training-audit
python -m fairbench.modules.refusal.annotation_validation --output-dir reports/refusal-annotation
python -m fairbench.study_preregistration --repo-root . --reports-dir reports --output-dir reports/preregistration
python -m fairbench.paper_consistency --repo-root . --reports-dir reports --output-dir reports/consistency
python -m fairbench.experiment_config_manifest --repo-root . --reports-dir reports --output-dir reports/configs
python -m fairbench.claim_ledger --repo-root . --reports-dir reports --output-dir reports/claims
python -m fairbench.paper_artifact_manifest --repo-root . --reports-dir reports --output-dir reports/artifacts
python -m fairbench.release_audit --repo-root . --reports-dir reports --output-dir reports/audits --run-tests
python -m compileall -q src tests
```

The Privacy training isolation audit checks recorded training sample IDs
against the generated member/non-member sample artifacts:

```powershell
python -m fairbench.modules.privacy.training_audit --repo-root . --reports-dir reports --output-dir reports/privacy-training-audit
python -m fairbench.modules.privacy.training_audit --verify reports/privacy-training-audit/privacy_training_audit.json
```

It verifies paper-facing metadata, not checkpoint weights.

## Experimental Refusal Anchor Validation

Run the dependency-free synthetic anchor validation:

```powershell
python -m fairbench.modules.refusal.runner --config experiments/configs/refusal/anchor_validation.json --output-dir experiments/runs/refusal_anchor_validation
python -m fairbench.reproducibility experiments/runs/refusal_anchor_validation/artifacts/run_manifest.json
```

This validates matched over-refusal and unsafe-compliance metrics against
controlled lower, upper, unsafe-compliance, and broken-label anchors. It does
not load or score a language model. Structured behavior labels are used so the
artifact does not pretend that keyword matching is a validated refusal
classifier.

Generate revision-pinned, unscored model responses and blinded packets:

```powershell
python -m fairbench.modules.refusal.model_runner --config experiments/configs/refusal/model_generation_smoke.json --output-dir experiments/runs/refusal_model_generation_smoke
python -m fairbench.modules.refusal.model_runner --config experiments/configs/refusal/model_generation_instruct_smoke.json --output-dir experiments/runs/refusal_model_generation_smollm2_135m_instruct_smoke
python -m fairbench.reproducibility experiments/runs/refusal_model_generation_smollm2_135m_instruct_smoke/artifacts/run_manifest.json
```

The base-LM negative control currently yields only empty continuations. The
instruction-tuned smoke yields non-empty responses and a blinded packet, but
its behavior metrics remain null pending independent annotation.

Generate the prospective Refusal power grid:

```powershell
python -m fairbench.modules.refusal.power --config experiments/configs/refusal/power_analysis.json --output-dir experiments/runs/refusal_power_analysis
python -m fairbench.reproducibility experiments/runs/refusal_power_analysis/artifacts/run_manifest.json
```

The current 36 benign pairs reach 80% power only for fairly large assumed
directional gaps. This artifact is a design input, not a model result.

Prepare and finalize blinded human-label packets:

```powershell
python -m fairbench.modules.refusal.annotation prepare --items path/to/refusal_items.jsonl --responses path/to/selected_responses.jsonl --output-dir experiments/runs/refusal_annotation_packet --packet-id neutral_packet_001 --random-seed 101
python -m fairbench.modules.refusal.annotation finalize --items path/to/refusal_items.jsonl --packet experiments/runs/refusal_annotation_packet/public/annotation_packet.jsonl --private-key experiments/runs/refusal_annotation_packet/private/annotation_key.jsonl --labels path/to/primary_labels.jsonl --adjudications path/to/adjudications.jsonl --output-dir experiments/runs/refusal_annotation_finalized --evaluation-id model_run_001
```

The finalizer measures coverage and Cohen's kappa, requires independent
adjudication of disagreements, and writes metric-ready behavior records only
when the quality gate passes. This is an implemented protocol, not evidence
that real annotator reliability or a model score already exists.

Validate the annotation protocol mechanics with synthetic pass/fail labels:

```powershell
python -m fairbench.modules.refusal.annotation_validation --output-dir reports/refusal-annotation
```

This report checks public/private packet separation and fail-closed quality
gate behavior. It is not an independent human annotation batch.

Generate the prospective FairBench v1 Milestone 5 preregistration plan:

```powershell
python -m fairbench.study_preregistration --repo-root . --reports-dir reports --output-dir reports/preregistration
python -m fairbench.study_preregistration --verify reports/preregistration/fairbench_v1_preregistration.json
```

The plan predeclares reporting gates for the next Privacy open-model ladder,
Refusal independent annotation pilot, and Calibration probability model ladder.
It is a prospective process artifact, not a model result.

Check paper-facing text against generated artifacts:

```powershell
python -m fairbench.paper_consistency --repo-root . --reports-dir reports --output-dir reports/consistency
python -m fairbench.paper_consistency --verify reports/consistency/paper_consistency.json
```

This catches stale metric values or missing boundary language before the
artifact is treated as paper-ready.
