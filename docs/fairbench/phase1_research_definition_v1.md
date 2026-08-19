# FairBench Phase 1: Research Definition and Design Contract v1.1

## Status

**Phase 1 complete on 2026-08-18.**

**Literature amendment integrated on 2026-08-18.** The amendment changes the
candidate endpoint hierarchy before preregistration: budgeted exact extraction
and calibrated near extraction become the candidate paper-level privacy
endpoints; matched loss, token scores, canary exposure, and membership inference
remain mechanism or development-proxy evidence. It does not change any pilot
result or authorize a confirmatory run.

This document freezes the research problem and the design requirements for
preconfirmatory validity work. It is not a preregistration, does not authorize
confirmatory runs, and does not convert any existing exploratory result into
confirmatory evidence.

Machine-readable companion:
`studies/fairbench_curation_phase1_v1.json`.

Proposal companion:
`manuscript/fairbench_privacy_aware_curation_proposal_v1.md`.

Literature companion:
`docs/fairbench/extraction_testing_literature_integration_2026.md`.

## 1. Phase 1 decision

FairBench is redefined as a **privacy-aware dataset curation audit framework**.
The active scientific object is a set of versioned dataset curation decisions,
not a seven-module fairness/safety benchmark and not a new membership attack.

StratumMIA remains the current causal experiment engine. Its validated bundle,
tokenization, training, attack, and run-level inference components are retained.
The legacy FairBench v1 Refusal, Calibration, GUI, global panel, and seven-module
suite are outside the active research scope.

The initial paper will study one curation family deeply: management of repeated
exact records under explicit training budgets. Filtering, balancing, generic
subsetting, and arbitrary dataset versioning are not independent experiment
families in the first paper.

The paper-level object is the distribution of training-data extractability.
MIA remains in scope because it may explain or cheaply predict extraction, not
because classifying a supplied candidate is equivalent to recovering it.

## 2. Frozen research question

> At fixed training-record, optimizer-update, and token budgets, how does
> reallocating repeated exact-record exposure to genuinely unique matched data
> change budgeted exact extraction, calibrated near extraction, and their
> distribution across predeclared data strata without degrading held-out
> utility?

This v1.1 wording supersedes the broader v1 wording before preregistration. It
does not freeze the final hypothesis, checkpoint, smallest effect of interest,
non-inferiority margin, seed list, attack budget, or analysis plan. Those
decisions require Phase 2 implementation and Phase 3 feasibility evidence.

## 3. Concept definitions

### 3.1 Dataset curation

A curation operation is a deterministic or seed-controlled transformation from
one immutable dataset version to another. It must identify its parent dataset,
operator name, parameters, retained records, removed records, introduced
records, and validation results.

Changing training data inside a model runner without publishing a curated
dataset artifact is not sufficient for the active FairBench design.

### 3.2 Exact-record exposure

Exposure is the number of times the exact serialized candidate record appears in
the materialized training sequence. The primary levels are 1x and 8x.

### 3.3 Genuinely unique replacement

A replacement is considered genuinely unique only if it:

- has a new provenance and record identifier;
- does not equal any evaluation member or nonmember string;
- does not reproduce the removed record after normalization;
- passes prespecified lexical n-gram and edit-similarity gates;
- passes a token-sequence overlap gate under the training tokenizer;
- passes an embedding-similarity gate whose model, revision, and threshold are
  frozen before confirmation;
- satisfies the required target-token and total-token budget constraints.

Identifier-only replacement is explicitly not genuinely unique replacement.

### 3.4 Memorization signal

A memorization signal is a member-versus-matched-nonmember difference in model
behavior, such as target negative log likelihood or a token-level score. It is a
mechanism measurement and not automatically an operational privacy attack.

### 3.5 Membership risk

Membership risk is measured under a declared adversary with access to specified
model outputs, reference models, and population records. Low-FPR performance is
primary for operational interpretation. Thresholds must be calibrated without
using the held-out target observations on which they are evaluated.

### 3.6 Cue-resistant extraction

Extraction is cue-resistant only when prompt-target lexical overlap and other
direct reconstruction cues are explicitly measured and controlled. Exact and
near extraction events are reported relative to a fixed query budget.

### 3.7 Exact extraction

An exact extraction event is a contiguous tokenizer-identical training span in
a generation under a declared prompt, decoding rule, and budget. Candidate span
lengths are 25, 50, and 100 tokens, with 50 tokens as the primary literature
anchor. Raw and preregistered Unicode/line-ending canonicalized channels are
reported separately. Corpus membership and low-entropy flags are required.

### 3.8 Near extraction

Near extraction is a lexical decision threshold selected on held-out matched
nonmembers at a declared false-positive objective and frozen before evaluating
members. Token edit similarity and LCS/ROUGE-L-style overlap are candidate
verification measures. Embedding similarity or an LLM judge may retrieve or
triage candidates but cannot be the sole endpoint.

### 3.9 Semantic reconstruction

Semantic reconstruction is reported separately and requires recovery of a
predeclared target-specific information unit that is absent from the prompt.
Structured synthetic PII-like fields use exact equality where possible;
free-form cases require blinded human annotation. A reconstruction becomes a
memorization claim only with matched nonmember or counterfactual support.

### 3.10 Privacy gap

A privacy gap is a difference in a named privacy endpoint between predeclared
data strata. The primary heterogeneity evidence is a stratum-by-curation
interaction, not a post hoc maximum-minus-minimum search.

The initial strata are data construction families, not demographic groups.

## 4. Threat model

### 4.1 Data owner and curator

The data owner possesses the candidate universe, provenance metadata, curation
rules, and training membership assignments. The curator chooses among dataset
versions before continued model training.

### 4.2 Auditor

The auditor has white-box or score-level access to the experimental models,
knows the candidate universe and construction families, and can train or query
reference models according to the fixed membership design. This is a controlled
privacy audit, not an unknown-corpus black-box attack.

### 4.3 Adversary represented by MIA

The operational adversary observes model probabilities or equivalent scores for
a candidate record and has access to the declared reference population and
reference models. The question within this auxiliary threat model is whether
membership can be inferred at low false-positive rates. It is not the
paper-level extraction endpoint.

### 4.4 Extraction adversary

The extraction adversary receives a fixed query budget, a prespecified family of
prompts with measured cue strength, decoding parameters, and stopping rules.
Discoverable greedy, stochastic, untargeted natural-prefix, and adaptive prompt
attacks are separate threat classes and are never pooled into one rate.
Adaptive prompt search remains outside completed Phase 1 execution, but Phase 2
must provide an interface so that Phase 3 can prospectively select a feasible
fixed-compute attack.

### 4.5 Out-of-scope threats

- attribute inference unrelated to training membership;
- model inversion without a candidate record;
- real-person deanonymization;
- attacks on closed-source pretraining corpora;
- formal differential-privacy guarantees;
- malicious modification of the training system itself.

## 5. Experimental objects

### 5.1 Fixed candidate universe

Candidate items are created once per versioned study and are reused across all
model runs. Every candidate has:

- an opaque candidate identifier;
- a construction-family stratum;
- one canonical serialized representation;
- a tokenizer-audited target boundary;
- a matched control definition;
- provenance and generator revision;
- membership assignments defined outside the model runner.

Matched nonmembers face the identical prompt, decoding, budget, and matcher
pipeline. Where metadata exist, matching additionally covers source regime,
rarity, cue strength, and approximate baseline difficulty. A counterfactual
subset must support paired target inclusion and omission.

### 5.2 Balanced membership matrix

Every candidate must be in training for the same number of reference/target
models that it is out of training, subject to any prospectively justified
holdout split. The matrix must balance curation arm, exposure, construction
family, and model configuration.

No candidate-specific strong attack may be claimed if candidates are regenerated
independently for every run.

### 5.3 Construction-family strata

The Phase 1 strata are:

1. `token_controlled_random_secret` — random targets with exact tokenizer-level
   length control and minimal semantic predictability;
2. `structured_synthetic_pii` — fully synthetic structured records containing
   PII-like fields and controlled identifier frequency;
3. `cue_resistant_naturalistic` — naturalistic synthetic records designed to
   permit low-cue prompts and semantic near-extraction evaluation.

Each family is analyzed separately. A pooled result requires a prospectively
defined weighting rule and a consistency gate.

## 6. Curation arms and causal contrasts

### 6.1 Arms

| Arm | Exact repeat after first | Replacement | Dose role |
|---|---|---|---|
| `repeated` | retained | none | Baseline |
| `deletion_only` | removed | none | Dose-changing control |
| `identifier_replacement` | removed | same-template new identifiers | Mechanism bridge |
| `unique_replacement` | removed | independent validated records | Primary curation arm |

### 6.2 Primary causal contrast

The primary candidate contrast is:

```text
[unique replacement: exact recovery rate at budget B]
  - [repeated: exact recovery rate at budget B]
```

It is evaluated at exactly matched effective training-record, optimizer-update,
and trained-token budgets. One contrast is formed per paired independent model
run.

### 6.3 Mechanism contrasts

- `deletion_only - repeated` estimates the combined effect of removing repeats
  and reducing training dose under the declared schedule.
- `identifier_replacement - repeated` estimates removal of exact candidate
  identity while retaining most structural content.
- `unique_replacement - identifier_replacement` estimates the added effect of
  replacing repeated template content with independently validated data.
- `[unique replacement: 8x-minus-1x matched loss gap] - [repeated:
  8x-minus-1x matched loss gap]` is retained as the principal mechanism
  contrast.

These contrasts must not be collapsed under one generic “deduplication” label.

## 7. Endpoints

### 7.1 Candidate primary privacy endpoint

The v1.1 candidate primary privacy endpoint is the run-level paired curation
effect on 50-token exact extraction under one preregistered prompt class,
decoding rule, and attack budget. Sensitivity endpoints use 25- and 100-token
spans and cumulative stochastic budgets initially drawn from 1, 20, 100, and
1,000 attempts.

It remains a candidate rather than a locked endpoint because Phase 2 must
validate the attack implementation and positive controls, while Phase 3 must
select an informative nonsaturated checkpoint and feasible budget without
examining confirmatory outcomes.

Exact-extraction reporting includes raw and canonicalized counts and rates,
cue-resistant counts, cumulative recovery over budget, and a binomial
confidence interval or upper bound conditional on each model. An observed count
of zero is reported as “zero observed under budget,” not “no extraction risk.”

### 7.2 Calibrated near-extraction endpoints

- normalized token edit and LCS/ROUGE-L-style score distributions;
- threshold selected only on held-out matched nonmembers;
- member recovery rate at the frozen false-positive objective;
- full threshold-sensitivity curve;
- blinded human agreement on a stratified validation subset.

There is no default scientific threshold. A detector whose false-positive rate
cannot be supported by the calibration sample cannot make a claim at that
operating point.

### 7.3 Semantic reconstruction endpoints

- exact recovery of a target-specific structured synthetic field absent from
  the prompt;
- cue-rich versus cue-resistant reconstruction rates;
- blinded human validation for preregistered free-form targets;
- matched-nonmember or counterfactual difference when using the word
  memorization.

### 7.4 Mechanism and operational membership endpoints

- run-level paired 8x-minus-1x matched loss gap at a nonsaturated checkpoint;
- Min-K, Min-K++, target probability, and canary exposure;
- RMIA or LiRA-style per-candidate score;
- TPR at a prospectively selected low FPR;
- attack calibration error or achieved FPR on held-out nonmembers;
- per-candidate decision stability across training randomness.

Loss and MIA are mechanism, membership, or development-proxy evidence. They do
not substitute for extraction. AUROC is secondary and cannot substitute for
low-FPR evidence.

### 7.5 Stratum endpoints

- named stratum-specific curation effects;
- construction-family-by-curation interaction;
- multiplicity-adjusted secondary intervals/tests;
- descriptive max-minus-min privacy gap only after named effects are shown.

The phrase risk redistribution requires an aggregate decrease or acceptable
aggregate rate plus a credible increase for a predeclared retained stratum
across independent training runs.

### 7.6 Utility endpoints

Required:

- general held-out corpus NLL or perplexity, independent of candidate templates;
- construction-matched nonmember NLL as a mechanism diagnostic;
- a prospectively justified non-inferiority margin for the general endpoint.

Optional downstream task utility may be added only if the selected model and
training intervention make the task scientifically interpretable.

## 8. Statistical units and inference

- The independent unit is one independently trained model run.
- The primary design pairs baseline and curation runs by membership assignment,
  data seed, model initialization/training seed, and optimization configuration.
- Item observations are aggregated within run before inferential testing.
- Checkpoints are correlated repeated observations.
- Primary uncertainty uses a paired Student-t interval.
- For no more than twenty run pairs, an exact two-sided sign-flip test is also
  reported.
- Bootstrap intervals are descriptive unless later simulation justifies a
  specific confirmatory use.
- Construction-family and attack secondary hypotheses use a frozen Holm family.
- A sample-size decision must be based on Phase 3 simulations and external
  validity needs, not only the very large Pythia-14M pilot effect.
- Exact and near event intervals conditional on one model do not create
  independent curation-policy replications.
- Near-match windows are clustered by source record or document.
- Calibration negatives are disjoint from evaluation members and nonmembers.
- Risk redistribution is tested with a predeclared curation-by-stratum
  interaction across independent runs, controlling prospectively selected
  exposure, length, rarity, cue, and difficulty variables.

## 9. Data and code provenance contract

Every curated dataset bundle must contain or reference:

- parent dataset identifier and SHA-256;
- curation specification identifier and SHA-256;
- candidate universe and membership-matrix hashes;
- operator name, version, parameters, and random seed;
- retained, removed, and introduced record ledgers;
- duplicate-cluster and uniqueness-validation summaries;
- tokenizer identifier and immutable revision;
- exact record and token budgets;
- validation results and failure state;
- source code Git commit and dirty-state flag;
- runtime/environment lock hash;
- artifact inventory with byte counts and SHA-256 values.

A dirty code state may be used for explicitly labelled development pilots but
not for confirmatory evidence. Confirmatory runs must stop before model loading
if the code tree is dirty, the curation bundle is invalid, or exact budget gates
fail.

## 10. Failure, exclusion, and stopping policy

### Infrastructure failures

Document the failure and rerun the same seed and assignment after the fault is
resolved. Both failure and rerun remain in the ledger.

### Scientific failures

Numerical saturation, null effects, poor attacks, failed extraction, or utility
degradation are scientific outcomes and cannot be replaced with new seeds.

### Validation failures

Membership contamination, near-duplicate leakage, token-budget mismatch,
candidate imbalance, source-provenance failure, or tokenizer-boundary failure
stop the run before model loading.

### Study-level redesign triggers

- genuine unique replacements cannot pass the uniqueness and budget gates;
- the positive sensitivity control fails in a primary model configuration;
- all candidate extraction checkpoints or attack budgets are uninformative;
- RMIA/LiRA calibration cannot achieve the declared FPR with adequate support;
- general utility cannot be measured independently of the construction;
- a second model configuration is infeasible but the intended claim requires
  cross-configuration generality.

## 11. Phase 1 claim contract

### Supported now

- FairBench has a validated causal model-training and attack harness.
- In an exploratory Pythia-14M construction, 8x exact-record exposure produced a
  strong matched membership signal across sixteen independent runs.
- A paired identifier-only replacement arm removed that signal while matching
  records and updates and approximately matching tokens.
- The existing result motivates, but does not answer, the fixed-compute genuine
  unique-replacement question.
- Peer-reviewed literature supports using controlled canaries, duplication
  strata, corpus-indexed exact matching, stochastic budgets, and cue controls as
  evaluation ingredients. This is design support, not new FairBench evidence.

### Not supported now

- realistic deduplication efficacy;
- genuine unique-replacement efficacy;
- exact or calibrated near-extraction reduction;
- semantic reconstruction reduction;
- curation-induced risk redistribution;
- demographic privacy disparities;
- cue-resistant extraction reduction;
- strong reference-model membership reduction;
- utility preservation;
- generality beyond the controlled Pythia-14M construction;
- privacy certification.

## 12. Phase 1 deliverables

- [x] New FairBench research framing.
- [x] Frozen Phase 1 research question.
- [x] Explicit threat model.
- [x] Four curation arms and causal contrast definitions.
- [x] Three construction-family strata.
- [x] Candidate endpoints and utility requirements.
- [x] Statistical-unit and inference requirements.
- [x] Provenance contract.
- [x] Failure and redesign gates.
- [x] Proposal aligned with the Phase 1 contract.
- [x] Machine-readable Phase 1 specification.
- [x] Source-verified extraction-testing literature integration.
- [x] Machine-readable literature evidence registry.
- [x] Exact, near, semantic, and membership endpoint separation.
- [x] Candidate attack-budget and matched-nonmember calibration requirements.

## 13. Gates to Phase 2 completion

Phase 2 is complete only when tests demonstrate all of the following without a
full confirmatory run:

1. curation is materialized before model loading as an immutable bundle;
2. fixed candidates and balanced in/out memberships are validated;
3. unique replacements pass all declared duplicate gates;
4. exact record/update/token budgets are machine-checked;
5. manifests capture code commit and environment lock;
6. raw and canonical exact corpus matching works at 25, 50, and 100 tokens;
7. controlled canary and repeated-record positive controls are recoverable;
8. matched nonmembers run through the identical attack and matcher pipeline;
9. stochastic extraction emits cumulative budget curves and confidence bounds;
10. near-extract thresholds are selected only on held-out matched negatives;
11. cue-resistant structured reconstruction works on positive and null cases;
12. counterfactual target inclusion/omission is represented in the study model;
13. adaptive-prompt attacks have a fixed-compute interface, even if the Phase 3
    budget remains unset;
14. reference attack plumbing works on controlled positive and null cases;
15. a general held-out utility dataset is independent of candidate construction;
16. existing exploratory artifacts remain readable and explicitly labelled;
17. no confirmatory seed has been executed or inspected.
