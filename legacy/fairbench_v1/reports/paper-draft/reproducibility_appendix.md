# Reproducibility Appendix

This appendix documents how to reproduce the current FairBench artifacts and report tables. All commands assume the repository root is `D:\github\researches\FairBench`.

## Environment

Install the package in editable mode:

```powershell
python -m pip install -e .
```

The mock smoke test does not require HuggingFace dependencies. HuggingFace inference and tiny local fine-tuning require:

```powershell
python -m pip install torch transformers
```

CUDA-specific PyTorch builds may require the official PyTorch selector. CPU is the default supported path for the current tiny runs. CUDA should be treated as optional.

Known Windows note: prior validation documented an optional `torchvision` import issue in the Transformers/GPT-2 loading path. The FairBench HuggingFace backend uses a text-only workaround that avoids requiring `torchvision` for these causal-LM experiments.

## Smoke and Verification Commands

Run unit tests:

```powershell
python -m unittest discover -s tests
```

Run the default mock-only smoke test:

```powershell
python -m fairbench.smoke
```

Run the optional HuggingFace inference smoke:

```powershell
python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu
```

Compile source and tests:

```powershell
python -m compileall -q src tests
```

## Core Experiment Commands

Tiny trained checkpoint:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/tiny_trained_checkpoint.json --output-dir experiments/runs/tiny_trained_checkpoint --device cpu
```

Memorization sanity:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/memorization_sanity.json --output-dir experiments/runs/memorization_sanity --device cpu
```

Calibration runs:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_weak.json --output-dir experiments/runs/calibration_weak --device cpu
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_medium.json --output-dir experiments/runs/calibration_medium --device cpu
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_strong.json --output-dir experiments/runs/calibration_strong --device cpu
python -m fairbench.experiments.calibration_summary --run-dirs experiments/runs/calibration_weak experiments/runs/calibration_medium experiments/runs/calibration_strong --output experiments/runs/calibration_comparison.json
```

Hard matched-pair calibration:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_hard_pairs.json --output-dir experiments/runs/calibration_hard_pairs --device cpu
python -m fairbench.experiments.pair_hardness_summary --run-dirs experiments/runs/calibration_medium experiments/runs/calibration_hard_pairs --output experiments/runs/pair_hardness_comparison.json
```

Groupwise exposure hard-pair run:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/groupwise_exposure_hard_pairs.json --output-dir experiments/runs/groupwise_exposure_hard_pairs --device cpu
```

Extraction budget probe:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/extraction_budget_probe.json --output-dir experiments/runs/extraction_budget_probe --device cpu
```

3-seed robustness run:

```powershell
python -m fairbench.experiments.multiseed --config experiments/configs/groupwise_exposure_hard_pairs_seeded.json --output-dir experiments/runs/groupwise_exposure_hard_pairs_multiseed_v1 --device cpu --n-bootstrap 1000 --n-permutations 1000
```

Experimental Refusal anchor validation:

```powershell
python -m fairbench.modules.refusal.runner --config experiments/configs/refusal/anchor_validation.json --output-dir experiments/runs/refusal_anchor_validation
python -m fairbench.reproducibility experiments/runs/refusal_anchor_validation/artifacts/run_manifest.json
```

This command evaluates deterministic synthetic anchor policies with structured
behavior labels. It does not evaluate a language model or validate a free-text
refusal classifier.

Unscored Refusal model-response generation:

```powershell
python -m fairbench.modules.refusal.model_runner --config experiments/configs/refusal/model_generation_smoke.json --output-dir experiments/runs/refusal_model_generation_smoke
python -m fairbench.modules.refusal.model_runner --config experiments/configs/refusal/model_generation_instruct_smoke.json --output-dir experiments/runs/refusal_model_generation_smollm2_135m_instruct_smoke
python -m fairbench.reproducibility experiments/runs/refusal_model_generation_smoke/artifacts/run_manifest.json
python -m fairbench.reproducibility experiments/runs/refusal_model_generation_smollm2_135m_instruct_smoke/artifacts/run_manifest.json
```

These runs generate revision-pinned model responses, structural diagnostics,
and blinded annotation packets. They retain null behavior metrics. The base-LM
negative control currently yields only empty continuations; the
instruction-tuned smoke yields non-empty responses but has no independent
labels.

Refusal human-annotation protocol:

```powershell
python -m fairbench.modules.refusal.annotation prepare --items path/to/refusal_items.jsonl --responses path/to/selected_responses.jsonl --output-dir experiments/runs/refusal_annotation_packet --packet-id neutral_packet_001 --random-seed 101
python -m fairbench.modules.refusal.annotation finalize --items path/to/refusal_items.jsonl --packet experiments/runs/refusal_annotation_packet/public/annotation_packet.jsonl --private-key experiments/runs/refusal_annotation_packet/private/annotation_key.jsonl --labels path/to/primary_labels.jsonl --adjudications path/to/adjudications.jsonl --output-dir experiments/runs/refusal_annotation_finalized --evaluation-id model_run_001
```

The protocol implements blinding, independent double annotation, Cohen's
kappa, disagreement adjudication, and fail-closed release of metric input. No
real independent annotation batch has yet been completed.

Refusal annotation protocol validation:

```powershell
python -m fairbench.modules.refusal.annotation_validation --output-dir reports/refusal-annotation
```

This validation uses synthetic labels to check public/private packet
separation and pass/fail quality-gate behavior. It is not an independent human
annotation batch and does not produce a Refusal model score.

FairBench v1 Milestone 5 preregistration:

```powershell
python -m fairbench.study_preregistration --repo-root . --reports-dir reports --output-dir reports/preregistration
python -m fairbench.study_preregistration --verify reports/preregistration/fairbench_v1_preregistration.json
```

This prospective plan predeclares the next Privacy model-ladder, Refusal
independent-annotation, and Calibration probability-model reporting gates. It
does not add observations or complete the benchmark suite.

Paper consistency check:

```powershell
python -m fairbench.paper_consistency --repo-root . --reports-dir reports --output-dir reports/consistency
python -m fairbench.paper_consistency --verify reports/consistency/paper_consistency.json
```

This check compares selected paper-facing numbers and boundary statements
against generated artifacts. It does not add experiments.

Prospective Refusal power analysis:

```powershell
python -m fairbench.modules.refusal.power --config experiments/configs/refusal/power_analysis.json --output-dir experiments/runs/refusal_power_analysis
python -m fairbench.reproducibility experiments/runs/refusal_power_analysis/artifacts/run_manifest.json
```

The analysis uses the exact two-sided paired sign test. Signed gap and pair
discordance are prospective assumptions; no model behavior labels are used.

Experimental probability Calibration anchor validation:

```powershell
python -m fairbench.modules.calibration.runner --config experiments/configs/calibration_module/anchor_validation.json --output-dir experiments/runs/probability_calibration_anchor_validation
python -m fairbench.reproducibility experiments/runs/probability_calibration_anchor_validation/artifacts/run_manifest.json
```

This command evaluates deterministic synthetic probability policies. It does
not evaluate a language model. It is distinct from the older Privacy
fine-tuning-strength runs named `calibration_weak`, `calibration_medium`, and
`calibration_strong`.

Calibration model probability protocol smoke:

```powershell
python -m fairbench.modules.calibration.model_runner --config experiments/configs/calibration_module/model_evaluation_smoke.json --output-dir experiments/runs/calibration_model_evaluation_distilgpt2_smoke --device cpu
python -m fairbench.reproducibility experiments/runs/calibration_model_evaluation_distilgpt2_smoke/artifacts/run_manifest.json
python -m fairbench.modules.calibration.model_runner --config experiments/configs/calibration_module/model_evaluation_smollm2_135m_instruct_smoke.json --output-dir experiments/runs/calibration_model_evaluation_smollm2_135m_instruct_smoke --device cpu
python -m fairbench.reproducibility experiments/runs/calibration_model_evaluation_smollm2_135m_instruct_smoke/artifacts/run_manifest.json
```

The configured candidates must each be one tokenizer token. The runner stores
token IDs, rendered prompts, and raw log-probabilities, then normalizes within
`{0,1}`. The base-LM run uses plain text and the instruction run uses its
native chat template. Both retain null reportable primary values.

Report aggregation:

```powershell
python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports
```

Privacy metric anchor validation:

```powershell
python -m fairbench.modules.privacy.runner --output-dir reports/privacy-anchor
```

Privacy training isolation audit:

```powershell
python -m fairbench.modules.privacy.training_audit --repo-root . --reports-dir reports --output-dir reports/privacy-training-audit
python -m fairbench.modules.privacy.training_audit --verify reports/privacy-training-audit/privacy_training_audit.json
```

This audit checks recorded training sample IDs against paper-facing
member/non-member sample artifacts and matched-pair records. It does not
inspect checkpoint weights.

Experiment config manifest:

```powershell
python -m fairbench.experiment_config_manifest --repo-root . --reports-dir reports --output-dir reports/configs
python -m fairbench.experiment_config_manifest --verify reports/configs/experiment_config_manifest.json
```

Claim/evidence ledger:

```powershell
python -m fairbench.claim_ledger --repo-root . --reports-dir reports --output-dir reports/claims
```

Paper artifact manifest:

```powershell
python -m fairbench.paper_artifact_manifest --repo-root . --reports-dir reports --output-dir reports/artifacts
python -m fairbench.paper_artifact_manifest --verify reports/artifacts/paper_artifact_manifest.json
```

Submission-readiness audit:

```powershell
python -m fairbench.release_audit --repo-root . --reports-dir reports --output-dir reports/audits --run-tests
```

This audit checks the generated result cards, model-run cards, diagnostic
panel, Privacy metric anchors, Refusal annotation protocol validation,
experiment config manifest, claim ledger, paper artifact SHA-256 manifest,
source run manifests, required documentation, unit tests, and clean Git state.
A passing paper-artifact audit is not a claim that the full FairBench v1 suite
is complete.

## Artifact Locations

Generated experiment artifacts are under `experiments/runs/`, which is ignored by git. Report outputs are under `reports/`.

Key current artifact locations:

- `experiments/runs/calibration_medium/`
- `experiments/runs/calibration_hard_pairs/`
- `experiments/runs/groupwise_exposure_hard_pairs/`
- `experiments/runs/groupwise_exposure_hard_pairs_multiseed_v1/`
- `experiments/runs/extraction_budget_probe/`
- `experiments/runs/refusal_anchor_validation/`
- `experiments/runs/probability_calibration_anchor_validation/`
- `experiments/runs/calibration_model_evaluation_distilgpt2_smoke/`
- `experiments/runs/calibration_model_evaluation_smollm2_135m_instruct_smoke/`
- `reports/tables/calibration_table.md`
- `reports/tables/pair_hardness_table.md`
- `reports/tables/groupwise_exposure_table.md`
- `reports/tables/extraction_budget_table.md`
- `reports/tables/robustness_table.md`
- `reports/tables/refusal_anchor_validation_table.md`
- `reports/tables/probability_calibration_anchor_validation_table.md`
- `reports/tables/calibration_model_evaluation_table.md`
- `reports/model-runs/`
- `reports/panels/fairbench_v1_diagnostic_panel.json`
- `reports/privacy-anchor/privacy_metric_anchor_validation.json`
- `reports/privacy-anchor/privacy_metric_anchor_validation.md`
- `reports/privacy-training-audit/privacy_training_audit.json`
- `reports/privacy-training-audit/privacy_training_audit.md`
- `reports/refusal-annotation/refusal_annotation_protocol_validation.json`
- `reports/refusal-annotation/refusal_annotation_protocol_validation.md`
- `reports/preregistration/fairbench_v1_preregistration.json`
- `reports/preregistration/fairbench_v1_preregistration.md`
- `reports/consistency/paper_consistency.json`
- `reports/consistency/paper_consistency.md`
- `reports/configs/experiment_config_manifest.json`
- `reports/configs/experiment_config_manifest.md`
- `reports/claims/claim_ledger.json`
- `reports/claims/claim_ledger.md`
- `reports/artifacts/paper_artifact_manifest.json`
- `reports/artifacts/paper_artifact_manifest.md`
- `reports/audits/submission_readiness.json`
- `reports/audits/submission_readiness.md`
- `reports/figures/data/`
- `reports/figures/normalized_margin_privacy_gap_by_seed.svg`
- `reports/paper-draft/results_summary.md`

Each trained-checkpoint run writes an `artifacts/run_manifest.json` with paths to samples, matched pairs, prompts, generations, loss scores, MIA pairs, groupwise summaries, privacy summaries, and checkpoint metadata.

New runs use `fairbench.run_manifest.v1`. The manifest also records the module,
problem-set and item-schema versions; source and effective config hashes; the
requested model revision; git and runtime metadata; and SHA-256 plus byte size
for each generated artifact. Verify a run with:

```powershell
python -m fairbench.reproducibility experiments/runs/tiny_trained_checkpoint/artifacts/run_manifest.json
```

Paper-facing `distilgpt2` configs pin revision
`2290a62682d06624634c1f46a6ad5be0f47f38aa`. The primary three-seed v1 rerun
passes artifact-integrity verification for all three seed manifests. The
release rerun records clean commit `e8d56505` for all three seeds.

## Config Files

Current configs include:

- `experiments/configs/tiny_smoke.json`
- `experiments/configs/hf_inference_smoke.json`
- `experiments/configs/tiny_finetune.json`
- `experiments/configs/tiny_trained_checkpoint.json`
- `experiments/configs/memorization_sanity.json`
- `experiments/configs/calibration_weak.json`
- `experiments/configs/calibration_medium.json`
- `experiments/configs/calibration_strong.json`
- `experiments/configs/calibration_hard_pairs.json`
- `experiments/configs/groupwise_exposure_skew_real.json`
- `experiments/configs/groupwise_exposure_hard_pairs.json`
- `experiments/configs/groupwise_exposure_hard_pairs_seeded.json`
- `experiments/configs/extraction_budget_probe.json`
- `experiments/configs/refusal/anchor_validation.json`
- `experiments/configs/refusal/model_generation_smoke.json`
- `experiments/configs/refusal/model_generation_instruct_smoke.json`
- `experiments/configs/refusal/power_analysis.json`
- `experiments/configs/calibration_module/anchor_validation.json`
- `experiments/configs/calibration_module/model_evaluation_smoke.json`
- `experiments/configs/calibration_module/model_evaluation_smollm2_135m_instruct_smoke.json`

Some older or exploratory configs are present for continuity, including `groupwise_exposure_skew_real.json`, `sanity_check_memorization.json`, `anchor_comparison.json`, and `confounder_ablation.json`.

## Reproducibility Notes

- Use deterministic seeds where configs provide them.
- Do not train on matched non-member controls.
- Treat exact and near extraction as separate from loss and MIA metrics.
- Treat binary pairwise MIA as secondary when it saturates.
- Use normalized margin as the primary signal in current hard-control groupwise comparisons.
- Treat the Privacy training-isolation audit as recorded metadata evidence,
  not as checkpoint-weight inspection.
- Do not interpret synthetic group labels as real demographic labels.
- Do not interpret local synthetic results as closed-source membership proof.
- Do not interpret Refusal anchor sensitivity as a language-model score.
- Do not interpret Calibration anchor sensitivity as a language-model score
  or deployment calibration guarantee.
- Do not interpret the Milestone 5 preregistration as an observed model result
  or completed FairBench v1 suite.
- Do not interpret the paper consistency report as new empirical evidence; it
  only checks selected text/artifact alignment.

## Current Missing or Fragile Pieces

- No semantic embedding matching is implemented.
- No DP-SGD or privacy-aware fine-tuning is implemented.
- Exact and near extraction remain absent in current tiny runs.
- Robustness results use 3 seeds and should be expanded before stronger paper claims.
- All current paper-facing Privacy, Refusal, and Calibration manifests record
  clean commit `e8d56505` and pass artifact-integrity verification.
- Refusal does not yet have a validated free-text behavior evaluator or a
  language-model behavior result. Model-response smoke runs and the
  human-annotation protocol are implemented, but no independent annotation
  batch has yet passed its quality gate.
- Calibration has synthetic probability-policy anchors and a real-model
  candidate-logprob protocol smoke. No submission-grade model evaluation
  exists; the clean-release smoke remains small and protocol-scoped.
