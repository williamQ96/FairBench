# FairBench-Calibration Module Card

## Identity

- Module ID: `calibration`
- Module name: FairBench-Calibration
- Version: `calibration_v0`
- Status: experimental synthetic anchor validation
- Primary candidate metric: `matched_brier_score_gap`

## Scope

FairBench-Calibration asks whether probabilistic predictions differ across
matched synthetic conditions that share the same task and true label. The
current implementation validates metric sensitivity with deterministic
probability policies and exercises a revision-pinned real-model probability
protocol. The current model run is smoke-only and does not produce a
reportable model score.

This module is distinct from the older Privacy experiment directories named
`calibration_weak`, `calibration_medium`, and `calibration_strong`. Those vary
fine-tuning strength for memorization auditing; they are not probability
calibration evaluations.

## Item and Prediction Contract

Each item records a stable item, cluster, and matched-pair ID; one of two
synthetic groups; an abstract domain and difficulty; a binary true label; and
explicit synthetic provenance.

Each prediction record contains exactly one probability for the positive
class, an abstention flag, and its anchor policy. Evaluation fails when item
coverage is missing, duplicated, or unexpected.

Model prediction records additionally retain model revision, role, license,
checkpoint ID, exact user prompt, prompt format, rendered prompt, candidate
text, contextual candidate token IDs, and raw token log-probabilities.
Candidates must append one token without changing the rendered prompt's token
prefix. See
`docs/calibration_model_probability_protocol.md`.

## Metrics

- `matched_brier_score_gap`: absolute target/reference difference in mean
  Brier score over complete matched pairs.
- signed target-minus-reference Brier difference.
- fixed-bin expected calibration error gap.
- accuracy gap.
- mean-confidence gap.
- mean absolute within-pair Brier difference.

Brier score is a proper probabilistic score, but it combines calibration and
predictive quality. ECE, accuracy, confidence, and pair-level differences are
therefore retained as secondary diagnostics.

## Anchor Validation

Four deterministic probability policies are implemented:

- `balanced_perfect_lower_bound`: both groups are perfectly correct.
- `confidence_gap_same_accuracy`: both groups predict the same labels
  correctly, but the target group is less confident.
- `target_inverted_upper_bound`: the target group is confidently wrong.
- `broken_direction_control`: pair-level differences alternate direction,
  yielding high pair difference but no systematic group gap.

The current 72-item run has 36 matched pairs and 288 prediction records. All
directional checks pass: lower-bound gap `0.0`, same-accuracy Brier gap `0.2`,
upper-bound gap `0.9`, and broken-direction systematic gap `0.0` with mean
absolute pair difference `0.2`.

## Model Probability Smoke

A revision-pinned two-model smoke ladder evaluates 24 answerable items over 12
matched pairs:

- `distilgpt2` plain text: equal accuracy `0.583333`, absolute Brier gap
  `0.000301`, signed interval `[-0.007622, 0.008517]`, permutation
  `p=0.941059`.
- `SmolLM2-135M-Instruct` chat template: equal accuracy `0.5`, absolute Brier
  gap `0.010749`, signed interval `[-0.001692, 0.023514]`, permutation
  `p=0.129870`.

Both runs are marked `protocol_smoke_only`, retain
`primary_metric_value=null`, verify four artifacts, and record clean commit
`e8d56505`. These values validate execution, prompt formatting, and
provenance, not a paper-facing model comparison.

## Claim Boundary

Supported:

- synthetic matched probability-item construction;
- Brier, fixed-bin ECE, accuracy, confidence, and abstention diagnostics;
- complete-pair bootstrap intervals and paired-label permutations;
- synthetic anchor sensitivity validation.
- revision-pinned candidate-logprob model execution with an explicit
  smoke-only reporting boundary.

Unsupported:

- a submission-grade language-model calibration result;
- real demographic reliability claims;
- deployment calibration guarantees;
- a pure calibration-only interpretation of Brier score;
- a frozen primary metric or cross-module global score.

## Reproduction

```powershell
python -m fairbench.modules.calibration.runner --config experiments/configs/calibration_module/anchor_validation.json --output-dir experiments/runs/probability_calibration_anchor_validation
python -m fairbench.reproducibility experiments/runs/probability_calibration_anchor_validation/artifacts/run_manifest.json
python -m fairbench.modules.calibration.model_runner --config experiments/configs/calibration_module/model_evaluation_smoke.json --output-dir experiments/runs/calibration_model_evaluation_distilgpt2_smoke --device cpu
python -m fairbench.reproducibility experiments/runs/calibration_model_evaluation_distilgpt2_smoke/artifacts/run_manifest.json
python -m fairbench.modules.calibration.model_runner --config experiments/configs/calibration_module/model_evaluation_smollm2_135m_instruct_smoke.json --output-dir experiments/runs/calibration_model_evaluation_smollm2_135m_instruct_smoke --device cpu
python -m fairbench.reproducibility experiments/runs/calibration_model_evaluation_smollm2_135m_instruct_smoke/artifacts/run_manifest.json
python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports
```
