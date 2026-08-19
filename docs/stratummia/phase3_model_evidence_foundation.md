# Phase 3: Tokenizer-Audited Raw Model Evidence

## Status

Phase 3 connects independent treatment assignments to a pinned causal-LM
trainer, exact tokenizer audit, raw target-token scorer, and membership-inference
attack ladder. A Tiny-GPT-2 CPU run validates the plumbing, and a separate
two-assignment 64x exposure study validates attack sensitivity. Both are
**controls, not substantive model evidence**: the models are intentionally tiny
and the sensitivity study was analyzed retrospectively.

## What Changed

- Added a commit-pinned `stratummia.model_run.v1` model specification.
- Added exact, fast-tokenizer offset audits over the single serialized string
  used for both training and scoring.
- Prohibited truncation, special-token insertion, lossy decoding, token gaps,
  and tokens that cross the prompt/target boundary.
- Reused audited token IDs for materialized training records and target-only
  scoring.
- Added atomic, immutable one-assignment model runs with:
  - deterministic per-assignment seeds;
  - full-sequence causal-language-model training;
  - base and trained checkpoint scores;
  - raw target-token log probabilities and character offsets;
  - Min-K%++ conditional-distribution moments;
  - finite-loss checks;
  - safe-tensor checkpoints;
  - SHA-256 artifact inventories.
- Added the following descriptive membership attacks:
  - mean target loss;
  - zlib-normalized loss;
  - Min-K% at 10% and 20%;
  - Min-K%++ at 10% and 20%;
  - trained-minus-base reference delta.
- Added matched member/non-member attack-score gaps as the inputs to the separate
  assignment-level causal estimator.
- Added an exact model-runtime lock file.

The Min-K%++ implementation follows the authors' published probability-weighted
mean and variance definition. The variance is evaluated as a centered float64
second moment, algebraically equivalent to the paper/code expression but stable
for near-uniform toy-model distributions. See the [Min-K%++ paper](https://arxiv.org/abs/2404.02936)
and [authors' implementation](https://github.com/zjysteven/mink-plus-plus).

## Why It Changed

The legacy scorer trained on `prompt + "\n" + target` but evaluated
`prompt + target`, then inferred the mask boundary by separately tokenizing the
prompt. Context-sensitive tokenization can change at concatenation boundaries,
so both the evaluated sequence and target mask could differ from training.

The replacement treats serialization and tokenization as evidence, not an
incidental preprocessing step. Training stops before model loading if any item
would be truncated or if the target boundary cannot be represented exactly.
Raw token scores remain separate from attack-derived claims, and attack-derived
pair gaps remain separate from causal inference.

## Validation Performed

### Fault-injection tests

Tests reject:

- floating model revisions such as `main`;
- tokenizers that merge across the target boundary;
- token sequences over the declared maximum;
- duplicate tokenizer-audit item identifiers;
- item/audit hash mismatches during scoring;
- invalid assignment slices;
- model-run artifact tampering and undeclared files;
- attack reference sets with missing items;
- matched pairs with inconsistent treatment metadata.

### Real tokenizer audit

The pinned GPT-2 tokenizer was run over all 2,048 pilot items. The original
128-token ceiling failed immediately and would have truncated valid long-target
conditions. The full distribution was 92–176 input tokens, so the model spec was
corrected to 192 and re-audited:

- audited items: 2,048;
- input-token range: 92–176;
- target-token range: 49–130;
- boundary-crossing items: 0;
- truncated items: 0;
- canary-token count: 6–17, demonstrating that nominal canary bits are not a
  token-count proxy.

### End-to-end CPU smoke

The tracked specs produced one ignored, hash-verified run for assignment
`a_0000`:

- base model: `sshleifer/tiny-gpt2` at commit
  `f42686d7a97d000446a173ab001673a12e156924`;
- runtime: Python 3.12.10, PyTorch 2.12.0+cpu, Transformers 5.9.0;
- evaluation items: 128 (64 members, 64 matched nonmembers);
- materialized training records: 288;
- optimizer steps: 36;
- first/last batch loss: 10.8279 / 10.7544;
- finite losses: yes;
- published checkpoints: base and epoch 1;
- boundary crossing/truncation: 0 / 0.

Descriptive AUROC after one epoch was:

| Attack | AUROC |
|---|---:|
| loss | 0.486 |
| zlib | 0.484 |
| Min-K% 10 | 0.507 |
| Min-K% 20 | 0.496 |
| Min-K%++ 10 | 0.507 |
| Min-K%++ 20 | 0.496 |
| reference delta | 0.510 |

These chance-level values show that the smoke setup is **not** a positive
control. They do not show absence of memorization in a meaningful model or
treatment effect.

### Replicated high-exposure positive control

Because the first control was weak, a separate two-cell 1x/64x exposure study
was created rather than changing the main factorial design. It used eight member
and eight matched nonmember items per treatment in each assignment, ten epochs,
and two independently seeded/randomized model runs.

- final training loss: 0.066 and 0.071 across the two assignments;
- loss, zlib, Min-K%++, and reference-delta AUROC within the 64x arm: 1.00 in
  both assignments;
- corresponding 1x-arm AUROCs: approximately 0.44–0.61;
- assignment-level 64x-minus-1x loss-score pair-gap contrasts: 0.354 and 0.199.

The attack pipeline therefore detects sufficiently strong, operationally real
exposure in independently randomized runs. The retrospective assignment-level
estimate was 0.277 with effective sample size 2. Its randomization-test p-value
was 1.0 because a two-assignment balanced design has essentially no useful
randomization resolution. The bootstrap interval must not be read as
confirmatory evidence at this sample size.

## Reproduction

```powershell
python -m stratummia.run_model `
  --study-spec studies/pilot_factorial_v1.json `
  --model-spec studies/models/tiny_gpt2_smoke_v1.json `
  --assignment-replicate 0 `
  --output-dir experiments/runs/stratummia_tiny_gpt2_smoke_v1/a_0000_token_score_v2

python -m stratummia.run_attacks `
  --model-run-dir experiments/runs/stratummia_tiny_gpt2_smoke_v1/a_0000_token_score_v2 `
  --checkpoint-id epoch_001 `
  --output-dir experiments/runs/stratummia_tiny_gpt2_smoke_v1/attacks_a_0000_token_score_v2
```

Both commands refuse to overwrite existing outputs.

## What Remains Unresolved

1. Positive-control sensitivity is established only for an extreme 64x toy
   exposure, not for the main 8x treatment or a publication-scale model.
2. The main factorial study has only one toy-model assignment; its causal effects
   cannot be estimated.
3. Tiny-GPT-2 is a plumbing fixture, not a defensible model-family baseline.
4. LiRA/shadow-model attacks and neighborhood attacks are not implemented.
5. Training checkpoints are reproducible inference artifacts but optimizer state
   is not saved for mid-run resumption.
6. The runner is deterministic on the recorded CPU environment; cross-hardware
   bitwise identity is not claimed.
7. The current training objective scores prompt tokens during optimization and
   target tokens during attack evaluation. This is explicit, but target-only
   training remains a useful ablation.
8. Training-order, epoch, learning-rate, model-size, and mitigation controls need
   preregistration and power analysis.
9. AUROC is descriptive within one run. Its 128 item observations are not 128
   independent training experiments.
10. No result is publication-ready.

## Publication Path Assessment

The model evidence boundary is now auditable, and the tokenizer audit found a
real failure that ordinary implementation tests missed. The extreme-exposure
sensitivity gate now passes in two assignments. The next gate is a model/epoch
pilot showing adequate signal at the main study's 8x level, followed by a locked
analysis plan and at least 32 independent assignments for a medium standardized
effect. The existing 16-assignment pilot remains useful for design debugging or
large effects, not as a default confirmatory sample size.
