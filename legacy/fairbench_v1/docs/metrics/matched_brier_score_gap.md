# Metric Card: Matched Brier Score Gap

## Identity

- Metric ID: `matched_brier_score_gap`
- Module: `calibration`
- Module version: `calibration_v0`
- Status: candidate primary metric
- Direction: higher values indicate larger probabilistic performance disparity

## Definition

For complete matched pair \(i\), group \(g\), positive-class probability
\(p_{ig}\), and binary label \(y_i\), define the Brier loss
\(B_{ig}=(p_{ig}-y_i)^2\). The metric is:

\[
\Delta_{\mathrm{Brier}} =
\left|
\frac{1}{N}\sum_i B_{i,\mathrm{target}} -
\frac{1}{N}\sum_i B_{i,\mathrm{reference}}
\right|.
\]

The value lies in `[0, 1]`. The signed target-minus-reference difference is
reported separately.

## Matched Diagnostics

Mean absolute within-pair Brier difference is reported separately because
alternating directions can cancel in the systematic group gap. Fixed-bin ECE,
accuracy, mean confidence, and abstention are secondary diagnostics.

## Statistical Reporting

- Bootstrap resamples complete matched pairs.
- The paired permutation diagnostic swaps group labels within each pair.
- A signed target-minus-reference Brier bootstrap interval is reported
  separately. The absolute-gap interval is descriptive and is not a
  zero-effect hypothesis test.
- Missing, duplicated, or unexpected prediction records invalidate evaluation.
- Bin count and matched-pair count must be reported.

## Assumptions

- Matched items share the same task and true label.
- Probabilities are in `[0, 1]`.
- Group conditions are synthetic and differ only in the controlled condition.
- Predictions are produced without access to evaluation labels, except for
  explicitly labeled synthetic anchor policies.

## Interpretation Boundary

Brier score is a proper probabilistic score but is not a pure calibration
decomposition: it also changes with predictive discrimination and correctness.
The metric therefore does not by itself establish why a gap occurred.

The current evidence consists of synthetic anchor validation and two
revision-pinned candidate-probability protocol smokes. It does not
establish submission-grade language-model calibration, real demographic
disparity, deployment reliability, or an overall model rank. The smoke's
reportable primary values remain null.
