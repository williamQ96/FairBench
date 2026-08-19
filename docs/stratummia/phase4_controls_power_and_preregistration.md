# Phase 4: Controls, Power, and Preregistration Gates

## Status

Phase 4 establishes a replicated extreme-exposure positive control, executable
power calculations, a 32-assignment confirmatory design draft, and an immutable
analysis bundle that refuses incomplete run sets. The main factorial experiment
has not been run and the confirmatory plan remains **draft**, not preregistered.

## Positive-Control Result

The dedicated `stratummia_positive_control_high_exposure_v1` study changes only
duplication (1x versus 64x), uses two persistent strata and two randomized
assignments, and trains a commit-pinned 112k-parameter random GPT-2 for ten
epochs. It is deliberately easier than the proposed main study.

Both 64x arms achieved AUROC 1.00 for loss, zlib, Min-K%++, and reference-delta
attacks. The 1x arms remained much weaker. This establishes the causal mechanism
needed from a positive control: physical repetition changes training exposure,
and the scoring/attack path can recover the exposed members.

This does not establish that 8x exposure is detectable, that a realistic model
behaves similarly, or that the size of the observed positive-control effect is a
useful planning estimate.

## Null and Mitigation Checks

The untrained base checkpoint was evaluated under the same member labels. Loss
AUROC was 0.496 and 0.480 across the two assignments; base-minus-base reference
delta was identically tied and therefore AUROC 0.500. This is the expected null
behavior for the toy fixture.

A training-time exposure cap retained every member item but kept only repeat
index zero. The effective record count fell from 520 to 16 per assignment. The
retrospective 64x-minus-1x loss-pair-gap estimate changed from 0.277 without the
cap to -0.000014 with it. Effective N remained two and both randomization tests
returned p=1.0, so this validates the mitigation mechanism but not a general
privacy benefit.

## Power Audit

The power unit is an independently trained assignment/checkpoint. Under a
two-sided normal approximation at alpha 0.05:

| Assignments | d=0.25 | d=0.50 | d=0.80 | 95% half-width (SD units) |
|---:|---:|---:|---:|---:|
| 16 | 0.170 | 0.516 | 0.893 | 0.490 |
| 32 | 0.293 | 0.807 | 0.995 | 0.346 |
| 48 | 0.410 | 0.934 | 1.000 | 0.283 |
| 64 | 0.516 | 0.979 | 1.000 | 0.245 |

Because assignment counts must contain complete 16-cell Latin squares, the first
designs reaching 80% approximate power are:

- standardized effect 0.25: 128 assignments;
- standardized effect 0.50: 32 assignments;
- standardized effect 0.80: 16 assignments.

These are planning approximations, not guarantees. Before locking a plan they
must be replaced or stress-tested with simulations using variance and dependence
estimates from an 8x pilot on the selected model family.

## Preregistration Boundary

The draft plan declares:

- primary endpoint: reference-delta matched-pair attack-score gap;
- primary factor: duplication count;
- estimand: assignment-mean high-minus-low pair gap;
- minimum independent assignments: 32;
- one primary test at alpha 0.05;
- secondary attacks and factors descriptive;
- missing primary run: fail the primary analysis;
- 10,000 assignment-cluster bootstrap draws;
- 9,999 restricted randomization draws;
- positive-control gate: two randomized 64x runs each reach reference-delta
  AUROC at least 0.90.

The positive-control gate was **not met as written**. The two within-64x-arm
AUROCs were 1.00, but the gate did not specify an arm-restricted metric: the
overall reference-delta AUROCs were approximately 0.805 and 0.812, below 0.90.
The plan remains draft and the gate is superseded pending the 8x sensitivity
pilot. The quantity formerly called reference delta is also only a
trained-minus-base checkpoint delta, not a reference-model likelihood-ratio
attack.

## Analysis Failure States

The new analysis runner:

1. verifies every source attack bundle hash;
2. requires exactly the study's declared number of independent model runs;
3. rejects reused model-run identifiers;
4. rejects missing assignment/stratum endpoint blocks;
5. recomputes the declared assignment-level estimand;
6. replays the actual Latin-square randomization mechanism;
7. labels unlocked-plan outputs exploratory;
8. writes an atomic, immutable, hash-verified analysis bundle.

The retrospective positive-control analysis has effective sample size 2, estimate
0.277, assignment contrasts 0.354 and 0.199, and randomization p-value 1.0. This
is intentionally reported as a sensitivity/control result, not a statistically
significant causal claim.

## Remaining Publication Gates

1. Select a scientifically relevant, safetensors-distributed base model and
   accelerator environment.
2. Run an epoch/exposure pilot showing that 8x is detectable without floor or
   ceiling saturation.
3. Estimate between-assignment variance and rerun simulation-based power,
   coverage, type-I error, and missing-run stress tests.
4. Decide whether entropy, response noise, and length are scientific questions
   worth the 16-cell cost; delete factors that lack a causal hypothesis.
5. Lock and externally timestamp the analysis plan before confirmatory training.
6. Add at least one model-family replication and one mitigation condition.
7. Add a null control where training membership is not exposed.
8. Run all required independent assignments; incomplete sets cannot enter the
   primary analysis.
