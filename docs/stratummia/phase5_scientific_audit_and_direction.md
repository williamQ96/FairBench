# Phase 5: Scientific Audit and Contribution Decision

> Superseded for current decisions by
> `phase6_pilot_results_and_decision.md`. This file preserves the pre-pilot
> audit and gates; it must not be read as the current evidence status.

## Decision status

The current repository is a credible experimental harness, but the existing
evidence does **not** support a publication claim. The highest-value feasible
direction is now:

> Determine whether a training-data mitigation reduces average membership
> signal while leaving treatment-conditioned residual risk, and whether that
> conclusion transfers across attacks.

This is a provisional pilot question, not a frozen confirmatory hypothesis. It
will be retained only if a moderate 8x exposure pilot shows measurable signal
and nontrivial between-run variance on a scientifically relevant small model.

## Evidence labels

This document uses the following labels deliberately:

- **Fact:** directly established by source code, a hash-verified artifact, or a
  cited primary source.
- **Observation:** recomputed from local raw artifacts.
- **Inference:** an interpretation that follows from facts and observations but
  is not itself directly measured.
- **Hypothesis:** a claim to test prospectively.
- **Recommendation:** a design decision contingent on the stated evidence.

## Implementation and artifact audit

| Area | Finding | Label | Severity | Disposition |
|---|---|---|---|---|
| Treatment assignment | Every model run contains all factorial cells once, and a randomized Latin-square rotation maps cells across persistent opaque stratum identifiers. | Fact | None | Preserve. |
| Independent replication | Each analyzed assignment maps to a unique training seed and model-run identifier. Items and training randomness also change by assignment. Checkpoints within one run are correlated and are not independent replications. | Fact | None | Preserve run-level inference. |
| Factorial completeness | The v1 schema rejects incomplete Cartesian products. The main pilot is a complete 2x2x2x2 design. | Fact | Low | Preserve for validation, but do not assume a full factorial is scientifically necessary. |
| Membership isolation | Only member item identifiers occur as training sources; nonmember serialized strings do not occur in the materialized training records. | Fact | None | Preserve. |
| Serialization | Training and scoring use the same `prompt + newline + target` item serialization. Fast-tokenizer offsets define the target boundary; truncation and crossing-boundary tokens fail closed. | Fact | None | Preserve. |
| Training objective | Optimization covers prompt and target tokens, whereas attacks score target tokens only. | Fact | Medium | Keep explicit; add target-only-training ablation only if pilot evidence warrants it. |
| Entropy factor | Changing canary entropy from 32 to 64 bits changes mean target length from 210.6 to 218.0 tokens in the existing tiny tokenizer and changes mean canary length from 12.0 to 20.0 tokens. | Observation | High | The factor is a composite rarity-plus-length intervention, not an identified entropy effect. Require token-matched variants before causal interpretation. |
| Noise factor | The 0.25 replacement condition changes mean target length from 205.5 to 223.1 tokens and final mean log probability from -0.335 to -1.060 in assignment 0. | Observation | High | Treat as a composite corruption/rarity/tokenization intervention. Do not call it isolated noise. |
| Matched pairs | Member and nonmember strings use independently generated identifiers from the same generator. In assignment 0, 61/64 pairs have identical target-token counts and the remaining differences are one token. | Observation | Low | Preserve paired controls, but add an exact token-length match gate for the primary design. |
| Attack ladder | Loss, Min-K, and Min-K++ are computed on target tokens. The zlib score is a monotone transform of the published zlib-entropy/log-perplexity ranking, so its ordering is valid but its scale is nonstandard. | Fact | Medium | Rename/document the transform; do not interpret its magnitude across datasets. |
| Base delta | `reference_delta` is trained-checkpoint log probability minus the same model's base-checkpoint log probability. It is not LiRA, RMIA, or an independently trained reference-model likelihood ratio. | Fact | Critical | Rename it `finetuning_delta`; remove all claims that it is a strong reference-based attack. |
| Low-FPR metrics | A run in the main design has 64 nonmembers, so the smallest nonzero empirical FPR is 1/64 = 1.5625%. The reported TPR@1% therefore permits zero false positives only. The high-exposure control has 16 nonmembers, for 6.25% resolution. | Fact | Critical | Mark unsupported operating points unavailable; estimate low-FPR performance only with a prespecified transferred threshold and enough pooled held-out nonmembers. |
| Threshold evaluation | Thresholds are selected and evaluated on the same run. There is no across-assignment calibration or threshold transfer. | Fact | High | Add leave-one-assignment-out threshold transfer. Keep within-run AUROC descriptive. |
| Extreme control | Within the 64x arm, several attacks achieve AUROC 1.0 in two runs. Across the full 1x/64x run, reference-delta AUROC is 0.805 and 0.812. | Observation | Critical | The written gate requiring overall AUROC >= 0.90 was not met. Correct the status to failed-as-written. |
| Moderate exposure | The only 8x run has overall Min-K++ AUROC about 0.58 and no independent replication. | Observation | Critical | Run a genuine independent sensitivity pilot before choosing an endpoint. |
| Dedup mitigation | The exposure cap reduces records from 520 to 16 and optimizer steps from 650 to 20. Final training loss changes from about 0.07 to about 5.76. | Observation | Critical | The present comparison does not isolate deduplication from training dose or utility. Add both epoch-matched and update/token-matched estimands. |
| Statistical unit | The primary estimator first averages pairs within assignment/stratum and forms one contrast per independently trained run. | Fact | None | Preserve. |
| Bootstrap | A percentile cluster bootstrap achieved 93.2% coverage in 500 normal simulations at nominal 95%. | Observation | Medium | Do not lock it as the sole confirmatory interval. Compare t, studentized/bootstrap-t, and hierarchical intervals under pilot-like distributions. |
| Randomization inference | The test replays the full Latin-square mechanism and tests a Fisher sharp null. It does not provide a confidence interval for an average effect and relies on the declared randomization and no hidden post-assignment changes. | Fact | Medium | Preserve as a secondary exact-design test; do not describe it as a complete inferential solution. |
| Power | The 32-run claim is a normal approximation for a standardized run-level contrast of d=0.5. It means 32 total independently trained runs, not 32 per cell, because every run contains every cell. No observed 8x variance informed it. | Fact | High | Replace after the pilot with simulation-backed precision and power curves. |
| Failures/exclusions | New failures retain a failure manifest, but one earlier numerically unstable run predates that mechanism. The draft plan has no detailed taxonomy for infrastructure versus scientific failures. | Fact | Medium | Freeze failure classification and rerun policy before confirmation. |
| Canonical report | One canonical object generates the report and preserves unsupported claims, but it currently repeats the invalid statement that the positive-control gate passed. | Fact | Critical | Correct the canonical input and regenerate before any further reporting. |

## What the present evidence actually establishes

1. **Fact:** The implementation can create randomized treatment schedules,
   train a causal LM, preserve raw token scores, and reject several classes of
   artifact corruption.
2. **Observation:** Extreme 64x repetition produces a detectable membership
   signal in two toy-model runs.
3. **Observation:** The base checkpoint behaves approximately as a null on mean
   loss, while some low-resolution attack metrics vary substantially by run.
4. **Observation:** Capping every item at one record removes the extreme
   exposure contrast in the toy setup while also reducing training updates by
   32.5x.
5. **Inference:** The current mitigation result is a mechanism check, not an
   estimate of a privacy/utility trade-off.
6. **Fact:** There is no replicated evidence for the 8x condition, treatment
   interactions, heterogeneous mitigation, attack-order disagreement, model
   transfer, or low-FPR operational risk.

## Novelty assessment

The following are already established and cannot be the contribution:

- Duplication strongly increases extractability and detection, and
  deduplication reduces privacy risk: Kandpal, Wallace, and Raffel, ICML 2022,
  <https://proceedings.mlr.press/v162/kandpal22a.html>.
- Exact deduplication can miss fuzzy duplicates that remain memorized: Shilov,
  Meeus, and de Montjoye, 2024, <https://arxiv.org/abs/2405.15523>.
- Apparent LLM membership performance is often caused by member/nonmember
  distribution shift: Duan et al., COLM 2024,
  <https://arxiv.org/abs/2402.07841>.
- Strong reference attacks can remain weak in practical LLM settings and
  per-sample decisions can be unstable across training randomness: Hayes et
  al., NeurIPS 2025, <https://arxiv.org/abs/2505.18773>.
- Low-cost likelihood-ratio attacks such as RMIA improve low-FPR power using
  reference models and population samples: Zarifzadeh, Liu, and Shokri, ICML
  2024, <https://proceedings.mlr.press/v235/zarifzadeh24a.html>.

The differentiated opening is narrower: estimate **run-level causal
heterogeneity in mitigation effects**, with matched token controls and
assignment-aware uncertainty, and test whether attack choice changes the
substantive conclusion. This remains a hypothesis of novelty until a more
complete literature audit and empirical pilot are complete.

## Candidate contribution decision

| Candidate | Novelty | Identifiability | Compute feasibility | Decision |
|---|---:|---:|---:|---|
| Duplication main effect | Low | High | High | Reject as primary. |
| Exact deduplication main effect | Low | Medium under current training-dose confound | High | Control only. |
| Heterogeneous mitigation by rarity/corruption | Medium-high | Medium after token and training-dose controls | Medium | **Primary pilot path.** |
| Attack disagreement at stratum level | Medium | High if thresholds transfer across runs | High | Key secondary/possible methodological primary. |
| Cross-tokenizer stability | Medium | High | Medium | External-validity stage after sensitivity gate. |
| Assignment-aware versus record-level inference | Medium | High by simulation | High | Methods ablation, not sole contribution unless conclusions materially reverse. |

## Pilot gate

The project will not freeze a confirmatory hypothesis until all of the following
are observed on independent 8x runs:

1. at least one attack shows a non-saturated, directionally stable exposure
   contrast;
2. the run-level variance is finite and large enough to estimate a realistic
   run requirement;
3. token-length-matched nulls do not reproduce the contrast;
4. a transferred threshold can be evaluated with sufficient nonmember support,
   or low-FPR claims are explicitly dropped;
5. an epoch-matched and an update/token-matched mitigation comparison separate
   mitigation from training-dose effects;
6. the selected small modern open model fits the measured accelerator budget;
7. no endpoint is chosen using confirmatory data.

## Compute inventory at audit time

- CPU: AMD Ryzen 9 9950X3D, 16 cores / 32 threads.
- Accelerators: NVIDIA RTX 5090 (32 GB) and RTX 4070 Ti (12 GB).
- Existing Python environment: PyTorch 2.12.0 CPU build; CUDA was therefore not
  used by prior runs even though accelerators are present.
- Cached candidate: SmolLM2-135M-Instruct. It is useful for a feasibility probe,
  but an instruction-tuned model is not automatically the best scientific base.
- Recommended first modern research model: commit-pinned Pythia-14M or its
  deduplicated variant, whose Apache-2.0 model card documents the architecture,
  tokenizer, and checkpoint history:
  <https://huggingface.co/EleutherAI/pythia-14m-deduped>.

The accelerator environment must be isolated and locked before timing the
pilot. Estimated run counts will be based on measured wall time and peak memory,
not parameter count alone.

## Phase decision

**Publication path remains plausible but unvalidated.** The next work is not a
confirmatory study. It is a blocker-removal and sensitivity phase: correct the
attack names and operating-point semantics, add checkpoint and threshold-transfer
support, implement training-dose-controlled mitigation, select and benchmark a
modern small model, and then run independent 8x pilots.
