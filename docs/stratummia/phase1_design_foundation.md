# Phase 1: Scientifically Valid Design Foundation

## Status

Phase 1 replaces the former fixed-group synthetic generator with a versioned,
randomized factorial design layer. The project is **not publication-ready**.
No new model result is claimed in this phase.

## What Changed

- Added the `stratummia.study.v1` study specification.
- Added a complete 2x2x2x2 factorial pilot over:
  - duplication count: 1 or 8;
  - canary entropy: 32 or 64 bits;
  - response-token replacement noise: 0 or 0.25;
  - target length: 24 or 40 whitespace-delimited words.
- Added deterministic opaque stratum identifiers.
- Added a seeded, randomized balanced Latin square in which every persistent
  stratum receives every treatment cell exactly once over 16 assignment
  replicates. Unit identities remain fixed under rerandomization.
- Added member/non-member pairs whose prompt and target skeletons are identical
  after replacing the synthetic case token and canary.
- Materialized duplication as repeated serialized training records.
- Materialized entropy as the hexadecimal canary payload length.
- Materialized response noise as deterministic token replacements that preserve
  word count.
- Materialized target length directly in serialized target text.
- Fixed training and evaluation serialization to
  `prompt + "\n" + target_response`, with `target_start_char` recorded on every
  item.
- Added fail-closed validation of assignment balance, treatment realization,
  matched controls, non-member isolation, content hashes, repetition indexes,
  and target boundaries.
- Added immutable design bundles that refuse overwrite and verify artifact
  SHA-256 values.

## Why It Changed

The former paper-facing experiment assigned high duplication and nominal high
rarity to one persistent named group. Rarity and noise were not operational
transformations, and pair-level analysis treated observations below the
assignment level as exchangeable. The new design prevents training until the
intended data transformations and assignment structure are explicit and
validated.

## Validation Performed

Run:

```powershell
python -m unittest tests.test_stratummia_design
python -m unittest discover -s tests
python -m stratummia.build_study --spec studies/pilot_factorial_v1.json --output-dir experiments/runs/stratummia_factorial_design_pilot_v1_latin_v2
```

Observed on 2026-07-22:

- 20 new design, inference, simulation, metamorphic, fault-injection, and bundle
  tests passed.
- 241 total repository tests passed.
- The exploratory pilot produced:
  - 256 assignment records;
  - 2,048 member/non-member items;
  - 4,608 materialized training records;
  - 5 hash-verified bundle artifacts.
- Deliberately injected non-member training contamination, target-boundary
  corruption, training-text mutation, and artifact mutation were rejected.

The generated bundle is ignored by git and can be reproduced from the tracked
study specification. Its manifest identifies its stage as
`validated_design_pre_training` and expressly supports no model-level claim.

## Evidence Produced

Tracked evidence:

- `studies/pilot_factorial_v1.json`;
- `src/stratummia/schema.py`;
- `src/stratummia/builder.py`;
- `src/stratummia/validation.py`;
- `src/stratummia/bundle.py`;
- `tests/test_stratummia_design.py`.

Reproducible local evidence:

- `experiments/runs/stratummia_factorial_design_pilot_v1_latin_v2/`.

## What Remains Unresolved

1. The pilot is a design validation, not a powered model experiment.
2. Whitespace word length and canary bit length must also be audited after each
   model tokenizer is selected.
3. A reproducible training/checkpoint runner has not yet been connected to the
   new bundle.
4. Raw token log-probability endpoints and modern membership-inference attacks
   are not yet implemented in the replacement architecture.
5. Hierarchical multi-checkpoint analysis remains to be implemented. The first
   assignment-level factorial estimator, cluster bootstrap, restricted
   randomization test, and simulation coverage checks now exist.
6. Effective sample size and power/precision requirements remain to be set from
   simulations and compute constraints.
7. Null, positive, mitigation, model-family, and attack-ladder configurations
   remain to be added.
8. Legacy modules and reporting machinery are prominently marked as legacy but
   have not yet been archived or deleted.
9. The model-training dependency environment is not yet locked.
10. No novelty or publication claim has been established.

## Publication Path Assessment

The project is on a more credible path because the replacement design now
prevents the known fixed-group, inert-treatment, contamination, and target-
boundary failures before training. Publication remains contingent on powered
experiments, valid assignment-level analysis, modern attack baselines, model
and mitigation comparisons, and differentiated results. A null or inconclusive
outcome remains acceptable and must be reported as such.
