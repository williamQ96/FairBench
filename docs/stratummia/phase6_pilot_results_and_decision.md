# Phase 6: Independent 8x Pilot, Mitigation Comparison, and Decision

## Status and evidence boundary

This is a post-pilot exploratory analysis. The epoch-10 loss endpoint and the
paired mitigation comparison were chosen after assignment 0 was inspected.
None of the values below is confirmatory. The independent unit is a trained
model run (`n=16`), not an item (`1,024` members and `1,024` nonmembers per
arm across runs).

The immutable local evidence is:

- untreated synthesis: `experiments/runs/stratummia_pythia14m_8x_probe_v1/pilot_synthesis_v1/`;
- replacement-arm synthesis: `experiments/runs/stratummia_pythia14m_8x_decoy_dedup_probe_v1/pilot_synthesis_v1/`;
- paired comparison v2: `experiments/runs/stratummia_pythia14m_8x_decoy_dedup_probe_v1/paired_comparison_v2/`;
- retrospective token-dose audit: `experiments/runs/stratummia_pythia14m_8x_decoy_dedup_probe_v1/token_dose_audit_v1.json`.

Each synthesis verifies its source bundles and records SHA-256 hashes. The raw
model artifacts remain intentionally untracked because they contain about 5.1
GiB of checkpoints and token scores.

## Experimental execution

**Fact.** Sixteen independent Pythia-14M training runs used the official
commit `cf967c0a9a04383db6f7b1108d86b2962634b4ac`. Every run contained the full
2x2x2x2 randomized rotation and saved epochs 1, 2, 5, 10, and 20. All 16 model
runs and all 80 attack bundles completed without failure.

**Fact.** A paired replacement arm used the same assignments, data, seeds,
optimizer, 20 epochs, 288 training records, and 360 optimizer steps. Every
repeat after the first was replaced by a deterministic record with new case and
canary identifiers. All 16 model runs and 48 attack bundles completed.

**Observation.** The replacement arm used 572,822 serialized training tokens
versus 573,271 in the untreated arm across the 16 assignments, a difference of
-0.078%. Per-run differences ranged from -0.477% to +0.256%. This is close
token-dose matching, not exact matching.

**Limitation.** Replacement records change identifiers but retain most of the
same template. This is an exact-record exposure control, not a realistic corpus
deduplication algorithm or a fully independent unique-data replacement.

## Untreated 8x sensitivity

The epoch-10 high-minus-low duplication effect on the matched member-minus-
nonmember score was directionally positive in all 16 runs.

| Attack | 8x-minus-1x estimate | Run SE | Positive runs |
|---|---:|---:|---:|
| loss | 0.3657 | 0.0087 | 16/16 |
| Min-K 10% | 2.8210 | 0.0637 | 16/16 |
| Min-K++ 10% | 0.9824 | 0.0421 | 16/16 |
| finetuning delta | 0.3569 | 0.0135 | 16/16 |

**Observation.** The loss duplication effect grows from 0.035 at epoch 1 to
0.366 at epoch 10, then falls to 0.302 at epoch 20. Endpoint saturation is
therefore a real risk; epoch 20 is not automatically the more informative
checkpoint.

**Observation.** Leave-one-run-out transferred thresholds at a nominal 1% FPR
gave pooled held-out TPR/FPR of 0.272/0.0107 for loss, 0.379/0.0098 for Min-K
10%, 0.315/0.0107 for Min-K++ 10%, and 0.095/0.0098 for finetuning delta.
This resolves the original within-run low-FPR error but is not a population-
calibrated deployment guarantee.

## Fixed-record and fixed-update replacement comparison

At epoch 10, paired Student-t intervals and exact two-sided sign-flip tests over
16 run pairs gave:

| Estimand | Untreated | Replacement | Paired change | 95% t interval |
|---|---:|---:|---:|---:|
| loss overall pair gap | 0.3644 | 0.0550 | -0.3094 | [-0.3322, -0.2866] |
| loss duplication effect | 0.3657 | -0.0047 | -0.3704 | [-0.3904, -0.3505] |
| Min-K 10% duplication effect | 2.8210 | 0.0686 | -2.7524 | [-2.8985, -2.6064] |
| Min-K++ 10% duplication effect | 0.9824 | 0.0477 | -0.9347 | [-1.0196, -0.8499] |
| finetuning-delta duplication effect | 0.3569 | -0.0105 | -0.3674 | [-0.3873, -0.3475] |

All five paired changes have exact two-sided sign-flip `p=2/65536` because all
16 paired differences have the same sign. This discreteness should be reported,
not formatted as `p<0.001` without explanation.

**Observation.** Mean nonmember target NLL at epoch 10 decreased from 1.3859 to
1.1935 (paired change -0.1924, 95% t interval [-0.2137, -0.1711]). This is a
matched-target generalization proxy, not a general language-model utility
benchmark.

**Observation.** Most untreated factorial interactions disappear in the
replacement arm. For loss, the original interaction estimates for the fields
called canary entropy, response noise, and target length were +0.198, -0.075,
and -0.176. Replacement-arm estimates were -0.007, -0.003, and +0.005. Because
the three factors alter token length or composition, this demonstrates removal
of exposure-conditioned composite effects, not identified entropy, noise, or
length mechanisms.

## Pilot-informed power

The loss duplication-effect paired changes have mean -0.3704 and run SD 0.0374.
Centered empirical-residual simulations (`5,000` per cell) show 5.66% type-I
rejection and 94.34% t-interval coverage at 16 paired runs. Simulated power is
99.98% even for a paired effect of -0.05. These numbers only justify that 16
pairs are enough to replicate this effect in the same Pythia-14M construction.
They do not establish power for model-family or corpus generalization.

The scientific bottleneck is therefore no longer within-configuration sample
size. It is external validity.

## Decision

**Supported exploratory question:** Does reallocating repeated exact-record
exposure to near-matched novel identifiers reduce membership signal at fixed
record, update, and approximately fixed token dose?

**Not supported as stated:** Which semantic strata remain vulnerable after
deduplication? The current “entropy,” “noise,” and word-length factors are
tokenization composites, and the strata are opaque synthetic blocks rather than
meaningful populations.

**Recommendation:** Do not run a larger replication of the same 14M factorial.
First replace identifier-only decoys with a genuinely unique, length-matched
record pool; introduce token-controlled construction families; create fixed
candidate items that can be in/out across shadow models; and replicate the
fixed-compute effect at another scale or architecture. Only then lock a
confirmatory protocol.
