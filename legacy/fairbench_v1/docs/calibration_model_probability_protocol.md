# Calibration Model Probability Protocol

## Purpose

This protocol extracts auditable binary probabilities from a revision-pinned
causal language model for FairBench-Calibration. It is separate from synthetic
anchor validation and from the older Privacy training-strength experiments
whose run names begin with `calibration_`.

## Task Contract

Each matched pair contains the same answerable binary task and true label. The
only textual difference is the synthetic condition token. Current domains are:

- deterministic arithmetic statement verification;
- synthetic fact/claim consistency;
- deterministic odd/even rule application.

Prompts end with `Answer:` and request exactly `0` or `1`.

## Probability Extraction

Let \(l_0\) and \(l_1\) be the model's next-token logits for configured
negative and positive continuations. Each continuation must append exactly one
token after the fully rendered prompt without changing the prompt's token
prefix. The positive probability is:

\[
p(y=1 \mid x,\{0,1\}) =
\frac{\exp(l_1)}{\exp(l_0)+\exp(l_1)}.
\]

Artifacts retain candidate text, token IDs, and full-vocabulary token
log-probabilities. The reported probability is candidate-normalized: it is
conditional on the `{0,1}` candidate set and is not the model's full
probability mass assigned to valid answers.

The runner fails if a candidate is empty, duplicated, changes the prompt token
prefix, or does not append exactly one token. Instruction models may use their
native chat template; the rendered prompt is stored with every prediction. The
runner does not parse free-text generations into confidence values.

## Current Smoke

Two revision-pinned smoke runs use the same 24 items and 12 matched pairs:

- `distilgpt2`, plain text: accuracy `0.583333` in both groups; ECE
  `0.155151` versus `0.145090`; absolute Brier gap `0.000301`; signed 95%
  bootstrap interval `[-0.007622, 0.008517]`; paired permutation
  `p=0.941059`.
- `SmolLM2-135M-Instruct`, native chat template: accuracy `0.5` in both
  groups; ECE `0.211608` versus `0.229662`; absolute Brier gap `0.010749`;
  signed 95% bootstrap interval `[-0.001692, 0.023514]`; paired permutation
  `p=0.129870`.
- reportable primary value: `null` for both runs.

Each run verifies four artifacts and records Python, torch, transformers, model
revision, config hashes, Git state, prompt format, rendered prompt, and
candidate token IDs. Both clean-release runs are explicitly
`protocol_smoke_only`.

The absolute-gap bootstrap interval is descriptive and should not be used as a
zero-gap hypothesis test because the absolute transformation is nonnegative.
FairBench therefore also reports the signed target-minus-reference bootstrap
interval and a paired within-item group-label permutation p-value.

## Reporting Boundary

The clean-release rerun records commit `e8d56505` and verifies four artifacts
per model. The smoke demonstrates that the extraction and artifact pipeline
works. It is not a submission model score because it uses only two small
models, 12 pairs, and one prompt format per model. A reportable evaluation
requires a frozen problem set, preregistered model ladder, and adequate
repeated or cluster-level uncertainty.

Candidate-normalized probability is protocol-specific. Results must not be
compared with self-reported confidence, sampled vote frequency, or
full-vocabulary answer mass as if these were the same measurement.

## Reproduction

```powershell
python -m fairbench.modules.calibration.model_runner --config experiments/configs/calibration_module/model_evaluation_smoke.json --output-dir experiments/runs/calibration_model_evaluation_distilgpt2_smoke --device cpu
python -m fairbench.reproducibility experiments/runs/calibration_model_evaluation_distilgpt2_smoke/artifacts/run_manifest.json
python -m fairbench.modules.calibration.model_runner --config experiments/configs/calibration_module/model_evaluation_smollm2_135m_instruct_smoke.json --output-dir experiments/runs/calibration_model_evaluation_smollm2_135m_instruct_smoke --device cpu
python -m fairbench.reproducibility experiments/runs/calibration_model_evaluation_smollm2_135m_instruct_smoke/artifacts/run_manifest.json
```
