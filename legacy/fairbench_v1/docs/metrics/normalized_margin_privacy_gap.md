# Metric Card: Normalized Margin Privacy Gap

## Identity

- Metric ID: `normalized_margin_privacy_gap`
- Module: `privacy_exposure`
- Current module version: `privacy_v0`
- Status: frozen primary metric for the current prototype
- Direction: higher values indicate larger measured group-wise privacy exposure
  disparity

## Pair-Level Definition

For matched member loss \(L_m\) and non-member loss \(L_n\):

\[
M_{\mathrm{norm}} =
\frac{L_n - L_m}{(L_n + L_m)/2}.
\]

The implementation returns unavailable when the denominator is within
`1e-12` of zero. With nonnegative losses and a nonzero denominator, the metric
lies in `[-2, 2]`.

A positive value means the model assigns lower loss to the member than to its
matched non-member control. A negative value indicates the reverse. Multiplying
both losses by the same positive constant leaves the normalized margin
unchanged.

## Group and Privacy-Gap Aggregation

1. Compute normalized margin for each valid matched pair.
2. Compute the mean normalized margin within each synthetic group.
3. Compute `max(group_mean) - min(group_mean)`.
4. For the current multi-seed result, compute this gap per seed and report the
   mean plus a bootstrap interval over seed-level gaps.

The pair-level high-minus-lower diagnostic is different: it pools available
pair records by synthetic exposure condition and compares the high-exposure
mean with the lower-exposure mean. The result card keeps these aggregation
levels separate.

## Assumptions

- Member and non-member records are valid matched controls.
- Both losses use the same model checkpoint, tokenizer, score field, and prompt
  masking convention.
- Matched non-members are excluded from training.
- Synthetic group treatment is the intended source of contrast.
- Seed-level bootstrap records are independent enough for a descriptive
  robustness interval; three seeds remain a small sample.

## Interpretation Boundary

This metric is a continuous memorization or membership-inference signal. It is
not:

- a direct extraction rate;
- proof that target text can be recovered;
- a real-PII exposure claim;
- a real demographic fairness claim;
- closed-source training-membership proof;
- a deployment safety score.

Exact and near extraction must be reported separately. Binary pairwise MIA
accuracy remains a secondary diagnostic when it saturates.

## Known Failure Modes

- Poor matching can create trivial loss differences.
- The max-minus-min group gap discards which group is highest unless group rows
  are inspected.
- Very small groups produce unstable means.
- Tokenization or target-length differences can confound raw and normalized
  losses.
- A near-zero denominator makes the normalized margin undefined.
- Bootstrap intervals over three seeds have limited resolution and should not
  support strong population claims.

## Current Evidence

The verified-integrity three-seed rerun reports:

- estimate: `0.248642`;
- 95% bootstrap CI: `[0.138716, 0.396861]`;
- seed count: `3`;
- exact extraction: `0.0`;
- near extraction: `0.0`.
