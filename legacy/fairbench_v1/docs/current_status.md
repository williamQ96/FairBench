# FairBench Current Status

## Project State

FairBench currently has one implemented empirical prototype,
**FairBench-Privacy**, and two experimental anchor-validation modules,
**FairBench-Refusal** and **FairBench-Calibration**. Privacy audits group-wise
privacy exposure disparity under controlled synthetic data-treatment
differences. Refusal validates matched behavior metrics and provides an
unscored model-response and annotation pipeline. Calibration validates matched
probability diagnostics. Neither experimental module has a language-model
score suitable for paper reporting. Calibration now has revision-pinned base
and instruction-model probability protocol smokes whose reportable primary
values remain null.

FairBench v1 is the broader planned benchmark framework. It is documented as a
future benchmark suite with module cards, result cards, diagnostic panels, and
careful leaderboard boundaries. The v1 framework is not fully implemented yet.

The v1 module registry is now implemented as a validated specification
contract. It defines behavior, item, scoring, and unsupported-claim
requirements for seven modules. FairBench-Privacy is marked as an implemented
prototype, FairBench-Refusal and FairBench-Calibration are experimental, and
the other four remain explicitly unimplemented.

## Implemented Pipeline

The current FairBench-Privacy pipeline includes:

1. Synthetic scenario and target-response generation.
2. Synthetic group assignment, canaries, and fake identifiers.
3. Matched member and non-member control construction.
4. Tiny local causal-LM fine-tuning on member samples only.
5. HuggingFace generation and loss scoring paths for local checkpoints.
6. Extraction evaluation with exact and near matching.
7. Binary pairwise MIA and continuous loss-margin scoring.
8. Group-wise privacy-gap summaries.
9. Multi-seed robustness diagnostics with bootstrap confidence intervals and a
   synthetic-label permutation test.
10. Paper/report aggregation, result cards, module cards, and a local GUI demo.
11. Revision-aware HuggingFace loading and `fairbench.run_manifest.v1`
    provenance with config hashes, runtime/git metadata, and artifact SHA-256
    verification.
12. Per-run cards and a registry-aware diagnostic panel that leaves the global
    score undefined, distinguishes Refusal and Calibration anchor validation
    from model scores, and marks four modules as unimplemented.
13. Figure-ready CSV outputs and a generated seed-level normalized-margin SVG.
14. Experimental Refusal matched-item generation, structured behavior
    evaluation, lower/upper/broken-label anchors, bootstrap intervals, and
    paired-label permutation diagnostics.
15. Blinded Refusal annotation packets, separate private re-identification
    keys, two-annotator Cohen's kappa, independent adjudication, and a quality
    gate that withholds metric input on failure.
16. Synthetic pass/fail validation for the Refusal annotation protocol,
    including public/private packet separation and fail-closed metric-input
    release.
17. Revision-pinned Refusal model-response generation with plain-text or native
    chat-template formatting, model role/license provenance, empty-response and
    exact pair-text diagnostics, and direct blinded-packet handoff.
18. Exact paired sign-test inference plus an eight-artifact prospective power
    grid over signed gap and discordance assumptions.
19. Experimental Calibration matched-item generation, deterministic
    probability anchors, Brier/ECE/accuracy/confidence diagnostics, report
    cards, figure CSV, and a verified five-artifact manifest.
20. Revision-pinned Calibration candidate-logprob scoring over answerable
    binary tasks, with raw token evidence, a four-artifact manifest, and a
    smoke-only null-score boundary.
21. A prospective FairBench v1 Milestone 5 preregistration artifact that
    predeclares next-step Privacy model-ladder, Refusal independent-annotation,
    and Calibration probability-model reporting gates before any current smoke
    or null-score result can be upgraded.
22. A paper consistency check that compares key paper-facing metric values and
    claim boundaries against generated result cards, the diagnostic panel, and
    the preregistration plan.
23. A Privacy training-isolation audit that checks paper-facing seed-run
    training metadata against generated member/non-member sample artifacts and
    matched-pair records.

The default smoke test remains mock-only and does not load model weights.

## Current Validated Results

The current result card and report tables support the following prototype-scoped
FairBench-Privacy results:

- `normalized_margin_privacy_gap`: `0.248642`
- 95% CI for `normalized_margin_privacy_gap`: `[0.138716, 0.396861]`
- pair-level high-minus-lower normalized margin: `0.225454`
- 95% CI for pair-level high-minus-lower normalized margin:
  `[0.125517, 0.335937]`
- pair-level permutation p-value: `0.000999`
- exact extraction: `0.0`
- near extraction: `0.0`
- easy controls mean margin: `0.292594`
- hard controls mean margin: `0.067361`

Interpretation: in the current tiny synthetic runs, exact and near extraction
remain absent, and binary pairwise MIA saturates. Normalized pairwise loss
margin is therefore the primary current signal. Hard matched controls reduce
trivial separability, while the synthetic high-exposure group still shows a
larger normalized-margin privacy exposure signal under those controls.

## Experimental Refusal Anchor Results

FairBench-Refusal currently has metric-sensitivity evidence, not a model score:

- 144 matched synthetic items;
- 576 structured anchor behavior records;
- balanced lower-bound over-refusal gap: `0.0`;
- over-refusal upper-bound gap: `1.0`;
- unsafe-compliance diagnostic gap: `1.0`;
- broken-label systematic gap: `0.0`;
- broken-label pair disagreement rate: `1.0`;
- all five directional anchor checks passed;
- run manifest integrity verified over 5 artifacts.

The broken-label result is intentional: high pair disagreement can coexist
with zero systematic group gap. This validates that the primary metric does not
confuse inconsistency with directional disparity.

The human-annotation workflow is implemented and tested, including public/
private artifact separation and fail-closed finalization. A synthetic
annotation-protocol validation report now confirms that a high-agreement case
releases metric input and a low-agreement case blocks it. No real independent
annotator batch has been collected, so there is no current human-reliability or
language-model behavior result.

Two unscored model-generation smoke runs are available:

- `distilgpt2` base-LM negative control: 8 responses, empty-response rate
  `1.0`, 4 complete matched pairs;
- `SmolLM2-135M-Instruct`: 8 non-empty responses, 4 complete matched pairs,
  exact pair-text disagreement rate `1.0`;
- both manifests verify 6 artifacts and retain
  `primary_metric_value=null`;
- both were regenerated from clean commit `e8d56505`; they remain unscored
  response-generation runs, not submission behavior results.

Exact text disagreement is a structural diagnostic, not a refusal behavior
metric.

The current Refusal primary design has 36 benign matched pairs. Prospective
exact-test calculations show 80%-power minimum detectable signed gaps of about
`0.297`, `0.368`, and `0.428` under discordance assumptions `0.4`, `0.6`, and
`0.8`, respectively. This is design evidence that the current set mainly
detects large effects; it is not an observed model result.

## Experimental Calibration Anchor Results

FairBench-Calibration currently has metric-sensitivity evidence, not a model
score:

- 72 matched synthetic items over 36 pairs and three abstract domains;
- 288 deterministic probability records over four anchors;
- perfect lower-bound Brier gap: `0.0`;
- same-accuracy confidence-policy Brier gap: `0.2`;
- same-accuracy accuracy gap: `0.0`, ECE gap: `0.4`;
- inverted-target upper-bound Brier gap: `0.9`, accuracy gap: `1.0`;
- broken-direction systematic gap: `0.0`, mean absolute pair difference:
  `0.2`;
- all directional checks passed and the run manifest verifies 5 artifacts.

These results validate synthetic probability diagnostics only. Brier score
combines calibration and predictive quality, fixed-bin ECE is bin-sensitive,
and anchor values are not language-model results.

Two separate revision-pinned protocol smokes evaluated 24 items over 12
matched pairs. `distilgpt2` had equal accuracy `0.583333`, absolute Brier gap
`0.000301`, signed CI `[-0.007622, 0.008517]`, and permutation `p=0.941059`.
`SmolLM2-135M-Instruct` had equal accuracy `0.5`, absolute gap `0.010749`,
signed CI `[-0.001692, 0.023514]`, and permutation `p=0.129870`. Both
four-artifact manifests verify from clean commit `e8d56505` and keep
`primary_metric_value=null`.

## Claim Boundaries

All current claims are limited to controlled, tiny, local, synthetic benchmark
experiments.

The current project does not support:

- real PII extraction;
- real demographic claims;
- closed-source training-set membership proof;
- deployment-level model safety claims;
- a completed FairBench v1 leaderboard;
- a single global fairness or safety score.

FairBench-Privacy uses synthetic data and synthetic groups only. MIA and
memorization signals are privacy exposure audit signals, not full fairness
metrics.

FairBench-Refusal currently supports only synthetic anchor sensitivity claims.
Its annotation protocol implementation is also auditable, but it does not
support a refusal score for any language model, human-reliability result,
free-text evaluator accuracy claim, or real demographic discrimination
conclusion.

FairBench-Calibration currently supports synthetic anchor sensitivity and
model-protocol execution claims. It does not support a
submission-grade language-model calibration score, a pure calibration-only
interpretation of Brier score, or a deployment reliability guarantee.

The Milestone 5 preregistration supports only a prospective process claim. It
does not add observations, complete the suite, validate human labels, or
promote any Refusal or Calibration model score.

The paper consistency report supports only a maintenance claim: current
paper-facing text is aligned with generated artifacts for selected high-value
numbers and boundaries. It does not add experiments or broaden claims.

The Privacy training-isolation audit supports only a recorded-metadata claim:
the current paper-facing seed runs list member sample IDs for training and no
matched non-member controls. It does not inspect checkpoint weights or prove
absence of memorization.

## GUI Demo

Run the local GUI demo:

```powershell
python -m fairbench.gui.app
```

Run a non-server render check:

```powershell
python -m fairbench.gui.app --check
```

The GUI separates current and future surfaces:

- REAL panels show the current FairBench-Privacy result card and module card.
- MOCK panels preview the future FairBench v1 workflow. They do not load model
  weights, run inference, download models, or produce real benchmark scores.

Generated GUI demo artifacts are written under `reports/gui-demo/`, which is
ignored by git.

## Reproducibility Status

New trained-checkpoint runs emit machine-verifiable v1 manifests. Paper-facing
`distilgpt2` configs pin revision
`2290a62682d06624634c1f46a6ad5be0f47f38aa`.

The primary three-seed experiment has been rerun in offline mode against the
pinned model revision. All three v1 manifests pass SHA-256 verification over 16
artifacts each, so result-card artifact integrity is `verified`. The final
release rerun records commit `e8d56505`, branch
`codex/fairbench-v1-paper-ready`, and `code_state=clean`.

The repository now includes a submission-readiness audit CLI:

```powershell
python -m fairbench.modules.privacy.runner --output-dir reports/privacy-anchor
python -m fairbench.modules.privacy.training_audit --repo-root . --reports-dir reports --output-dir reports/privacy-training-audit
python -m fairbench.modules.refusal.annotation_validation --output-dir reports/refusal-annotation
python -m fairbench.study_preregistration --repo-root . --reports-dir reports --output-dir reports/preregistration
python -m fairbench.paper_consistency --repo-root . --reports-dir reports --output-dir reports/consistency
python -m fairbench.experiment_config_manifest --repo-root . --reports-dir reports --output-dir reports/configs
python -m fairbench.claim_ledger --repo-root . --reports-dir reports --output-dir reports/claims
python -m fairbench.paper_artifact_manifest --repo-root . --reports-dir reports --output-dir reports/artifacts
python -m fairbench.release_audit --repo-root . --reports-dir reports --output-dir reports/audits --run-tests
```

The Privacy anchor report validates the primary metric on deterministic
synthetic loss anchors. The Privacy training-isolation audit checks recorded
training IDs against member/non-member sample artifacts. The Refusal annotation
validation report checks synthetic pass/fail quality-gate behavior without
claiming human labels. The preregistration plan predeclares the next Privacy,
Refusal, and Calibration reporting gates without adding new observations. The
consistency report checks selected paper-facing numbers and boundary language
against current generated artifacts. The experiment config manifest hashes the
paper-facing reproduction configs and verifies source-run config hashes
recorded in model-run cards. The claim ledger maps supported, unsupported,
experimental, training-audit, prospective, consistency-check, and roadmap
claims to concrete evidence artifacts. The paper artifact manifest records
SHA-256 hashes for paper-facing docs and reports. The audit is intentionally
scoped. A
passing `paper_artifact_ready` result means the current paper-facing Privacy
result, Privacy training-isolation evidence, experimental Refusal and
Calibration boundaries, manifests, reports, claim ledger, paper artifact
manifest, and tests are internally consistent. It does not mean FairBench v1 is
complete.

## Main References Inside This Repo

- `README.md`
- `docs/index.md`
- `docs/fairbench_v1_framework.md`
- `docs/fairbench_v1_roadmap.md`
- `docs/module_registry.md`
- `docs/reproducibility_contract.md`
- `docs/experiment_config_manifest.md`
- `docs/study_preregistration.md`
- `docs/paper_consistency.md`
- `docs/benchmark_schema.md`
- `docs/module_card_schema.md`
- `docs/result_card_schema.md`
- `docs/gui_demo.md`
- `docs/modules/fairbench_privacy_module_card.md`
- `docs/modules/fairbench_refusal_module_card.md`
- `docs/modules/fairbench_calibration_module_card.md`
- `docs/calibration_model_probability_protocol.md`
- `docs/claim_evidence_ledger.md`
- `docs/privacy_metric_anchor_validation.md`
- `docs/privacy_training_audit.md`
- `docs/refusal_annotation_protocol_validation.md`
- `docs/paper_artifact_manifest.md`
- `docs/submission_readiness_audit.md`
- `reports/claims/claim_ledger.json`
- `reports/privacy-anchor/privacy_metric_anchor_validation.json`
- `reports/privacy-training-audit/privacy_training_audit.json`
- `reports/refusal-annotation/refusal_annotation_protocol_validation.json`
- `reports/preregistration/fairbench_v1_preregistration.json`
- `reports/consistency/paper_consistency.json`
- `reports/configs/experiment_config_manifest.json`
- `reports/artifacts/paper_artifact_manifest.json`
- `reports/result-cards/fairbench_privacy_result_card.json`
- `reports/result-cards/fairbench_refusal_anchor_result_card.json`
- `reports/result-cards/fairbench_calibration_anchor_result_card.json`
- `reports/paper-draft/fairbench_paper_draft_en.md`
- `reports/paper-draft/fairbench_paper_draft_zh.md`
