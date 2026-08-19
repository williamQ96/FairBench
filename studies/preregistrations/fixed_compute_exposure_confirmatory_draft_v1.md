# Confirmatory Preregistration Draft v1

**State: NOT FROZEN.** This file is a versioned draft produced after exploratory
pilot results. It is not a preregistration, carries no prospective timestamp,
and must not be used to label any existing or newly generated result as
confirmatory.

## Provisional hypothesis

Genuinely unique replacement of repeated exact-record exposures, at exactly
matched record/update/token dose, reduces the 8x-minus-1x loss-based membership
gap by at least 0.05 log-probability units relative to untreated repetition.

## Provisional unit and allocation

The unit is a paired independently trained model run. The current planning
minimum is 16 pairs per model configuration; pilot-informed simulations show
this is ample within Pythia-14M, but this does not power a model-general claim.
Configuration-level generalization requires at least two scales and a second
architecture/tokenizer or must be removed from the claim.

## Items intentionally unresolved

- final construction families and their validators;
- genuinely unique replacement-pool source;
- fixed candidate membership matrix;
- strong reference-attack implementation;
- model configurations and compute ceiling;
- checkpoint and nonsaturation gate;
- general held-out utility dataset;
- multiplicity family;
- seed list and external timestamp;
- missing-run and numerical-failure policy review.

The draft may be frozen only after every item above is resolved without viewing
confirmatory outcomes. Existing pilot seeds `52001 + assignment replicate` are
retired from future confirmation.
