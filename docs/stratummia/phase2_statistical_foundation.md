# Phase 2: Assignment-Level Statistical Foundation

## Status

Phase 2 implements the first design-respecting estimand and inference path for
StratumMIA. It is tested only with synthetic endpoints. It does **not** provide
evidence about model memorization, membership inference, or mitigation effects.

## What Changed

- Replaced the fixed cyclic treatment schedule with independently row-, column-,
  and symbol-randomized balanced Latin squares.
- Decoupled opaque stratum identity from the assignment seed. The same units now
  persist when the treatment schedule is rerandomized.
- Added `stratummia.endpoint.v1`, which records the model run, assignment,
  checkpoint, stratum, treatment, metric, observation, and numeric value.
- Added fail-closed checks for:
  - missing assignment/stratum units;
  - endpoint labels that disagree with the recorded randomization;
  - duplicate observation identifiers;
  - non-finite outcomes;
  - reused model-run identifiers across nominally independent assignments;
  - multiple model runs inside one assignment.
- Added a binary-factor high-minus-low main-effect estimand. It first averages
  item observations within assignment/stratum units, then forms one contrast
  per independently trained assignment.
- Added an assignment-cluster percentile bootstrap. Its effective sample size is
  the number of independent training assignments, never the number of item rows.
- Added a two-sided sharp-null randomization test that resamples the declared
  Latin-square assignment mechanism. It does not permute item pairs as if they
  were exchangeable.

## Why It Changed

The former analysis used item-pair permutations even though treatment was
effectively assigned at a much higher level. That produces an invalid reference
distribution and encourages confidence intervals to reflect item count rather
than independent training variation. The replacement encodes the experimental
unit in both the data schema and the estimator, making pseudo-replication harder
to introduce accidentally.

Persistent unit identity is also necessary for causal rerandomization inference.
If changing an assignment seed creates new stratum identifiers, a test cannot
hold observed potential outcomes fixed while replaying the assignment mechanism.

## Validation Performed

The tests exercise the following claims:

1. Every replicate contains every treatment once.
2. Every persistent stratum receives every treatment once per complete square.
3. Changing only the assignment seed preserves strata but changes treatment
   mappings.
4. A known synthetic factor effect is recovered exactly in a noiseless fixture.
5. Doubling identical within-unit measurements doubles the reported measurement
   count but leaves the estimate, confidence interval, and effective sample size
   unchanged.
6. Incomplete and incorrectly labelled endpoint blocks are rejected.
7. The restricted randomization test detects a strong injected effect while
   replaying only valid balanced schedules.
8. In 60 deterministic synthetic experiments with independent unit noise, the
   nominal 95% assignment-cluster bootstrap interval achieved at least 85%
   coverage. This is a regression guard, not a definitive calibration study.

A larger post-implementation audit used 500 independent normal-noise simulations
with 16 assignment contrasts and 1,000 cluster-bootstrap draws. Coverage was
466/500 (93.2%) for a nominal 95% interval. A separate 100-simulation sharp-null
audit with 199 restricted randomizations rejected 4/100 times at alpha 0.05.
These results are consistent with usable calibration for exploratory work, while
also showing mild percentile-bootstrap undercoverage that must be revisited for
a locked confirmatory plan.

Run:

```powershell
python -m unittest tests.test_stratummia_design
python -m unittest discover -s tests
```

## Evidence Produced

Tracked implementation and tests:

- `src/stratummia/analysis.py`;
- `src/stratummia/builder.py`;
- `tests/test_stratummia_design.py`.

The synthetic coverage test is deterministic from recorded seeds. No model
output was involved.

## What Remains Unresolved

1. The endpoint schema has not yet been populated from raw model-token outputs.
2. The pilot's 16 assignments are a design choice, not a demonstrated power or
   precision requirement.
3. Percentile bootstrap coverage needs a larger simulation grid covering
   heteroskedasticity, heavy tails, interactions, missing checkpoints, and model-
   run dependence.
4. Confirmatory analysis needs predeclared primary endpoints, multiplicity
   handling, checkpoint policy, missing-run rules, and sensitivity analyses.
5. The current main-effect estimator intentionally rejects factors with more
   than two levels. Multi-level contrasts need explicit estimands rather than an
   implicit linearity assumption.
6. Checkpoints from one training run are correlated and must not be counted as
   additional independent assignments.
7. Randomization inference tests a sharp null. Confidence intervals and average
   causal-effect interpretation require additional assumptions and simulations.
8. No attack calibration, power analysis, positive control, or model-family
   replication has been completed.

## Publication Path Assessment

This phase removes the known pair-level pseudo-replication failure and makes the
randomization auditable. It does not make the project publication-ready. The
next scientific blocker is a reproducible training and scoring layer that emits
raw, tokenizer-audited endpoints without silently changing the serialized target
boundary. Only after that layer exists can power, calibration, attack validity,
and substantive model claims be evaluated.
