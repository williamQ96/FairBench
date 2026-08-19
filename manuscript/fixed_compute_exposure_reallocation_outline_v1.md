# Fixed-Compute Exposure Reallocation and Membership Signal in Language Models

Status: manuscript outline based on exploratory Pythia-14M evidence; not a
submission draft and not confirmatory.

## Candidate contribution

Existing work establishes that duplication increases memorization and that
deduplication can reduce privacy risk. The candidate contribution is a causal
decomposition: compare repeated exact-record exposure against deletion,
identifier-only replacement, and genuinely unique replacement while holding
records, updates, and tokens fixed; then test whether the conclusion survives
strong reference attacks, cue control, data-construction changes, and model
scale.

## Proposed paper structure

1. Why deletion-based deduplication conflates exposure with training dose.
2. Fixed candidate universe and balanced in/out shadow design.
3. Exact record/update/token accounting and replacement validity.
4. Attack and cue-controlled memorization evaluation.
5. Exploratory mechanism evidence from Pythia-14M.
6. Prospective cross-scale and construction-family replication.
7. Limits: synthetic data, threat model, MIA calibration, and external validity.

## Current evidence that may appear only as exploratory

- Sixteen untreated runs show an epoch-10 loss duplication effect of 0.3657.
- Sixteen matched identifier-replacement runs reduce that effect to -0.0047.
- The paired change is -0.3704 with a 95% t interval [-0.3904, -0.3505].
- Loss, Min-K, Min-K++, and finetuning-delta conclusions agree.
- Transferred 1% FPR thresholds are empirically resolved across held-out runs.
- Identifier replacement improves a matched nonmember loss proxy, but no
  general utility benchmark has been run.

## Evidence required before submission

- genuinely unique replacement control;
- true RMIA/LiRA-style reference attack;
- cue-resistant extraction endpoint;
- exact token-controlled constructions;
- at least two model scales and a second architecture/tokenizer or a narrowly
  scoped single-family claim;
- externally timestamped preregistration and untouched confirmatory seeds;
- complete run/exclusion ledger, compute statement, and released manifests.

If the unique-replacement or scale gates fail, the paper should be reframed as
an artifact/evaluation methods paper or stopped. The known duplication main
effect alone is not a publishable contribution.
