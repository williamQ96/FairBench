# FairBench: Auditing the Privacy Consequences of Dataset Curation at Fixed Compute

## Research proposal v1

**Target:** ExtremeDataCuration 2026, co-located with IEEE BigData 2026
**Status:** Phase 1 research proposal; not a preregistration or a report of
confirmatory results
**Date:** 2026-08-18

## Abstract

Dataset curation decisions are usually evaluated through data quality,
efficiency, and downstream model utility. They also change how often and in
what form training records are presented to a model, and can therefore change
memorization and membership-inference risk. Existing work establishes that
duplication increases extractability and that deduplication can reduce privacy
risk, but deletion-based comparisons often alter the number of training
records, optimizer updates, and trained tokens at the same time. They therefore
do not isolate whether the benefit comes from removing repeated exposure,
reducing training dose, or reallocating compute to new data.

FairBench is a curation-aware privacy audit framework for resolving this
ambiguity. It treats curation as a versioned intervention applied before model
training, records the lineage and exact token budget of each resulting dataset
version, and evaluates privacy consequences across predeclared data strata. The
central experiment compares repeated exact-record exposure with deletion-only,
identifier-only replacement, and genuinely unique matched replacement while
holding record, optimizer-update, and token budgets fixed where the estimand
requires it. Privacy evidence is measured at multiple levels: matched loss and
token scores, strong reference-model membership inference, cue-resistant
extraction, and stratum-conditioned exposure gaps. General held-out language
modeling utility is evaluated separately from construction-matched controls.

An exploratory Pythia-14M pilot provides mechanism evidence. Across sixteen
independent runs, the epoch-10 8x-minus-1x loss membership gap was 0.3657 and
positive in all runs. In sixteen paired identifier-replacement runs, the gap was
-0.0047; the paired change was -0.3704 with a 95% t interval of
[-0.3904, -0.3505]. This intervention preserved records and updates and matched
aggregate trained tokens within 0.078%, but it changed only synthetic
identifiers and retained most template content. It is not evidence for realistic
deduplication or genuinely unique replacement. FairBench will use this pilot to
build, validate, and prospectively test a stronger fixed-compute curation
design.

## 1. Motivation

Large AI datasets are not static collections. They are filtered, deduplicated,
balanced, sampled, subsetted, versioned, and combined throughout their
lifecycle. These operations affect provenance, quality, governance, reuse, and
model behavior. Privacy is also part of this lifecycle: changing the frequency
or representation of a record changes the opportunity a model has to memorize
it.

Duplication is a concrete example. Kandpal, Wallace, and Raffel found a
superlinear relationship between duplicate count and training-sequence
regeneration and showed that deduplication can substantially reduce extraction
risk [1]. This establishes the importance of duplication, but leaves an
operational question for data curators. When duplicates are deleted, the model
may receive fewer records, tokens, and optimization steps. A lower privacy
signal can therefore reflect less training rather than a better allocation of a
fixed training budget.

This distinction matters in real pipelines. A curator choosing between two
dataset versions usually cannot evaluate privacy independently of compute and
utility. Removing records may save compute, keep the number of epochs fixed,
increase the number of epochs over the remaining data, or make room for new
records. These are different interventions and should not be assigned the same
causal interpretation.

Privacy effects may also be uneven. Aggregate model-level measurements can hide
subsets whose records remain unusually exposed. Prior work has documented
disparate membership vulnerability and minority-specific privacy failures,
including elevated leakage after LLM unlearning [2]. Recent multilingual work
also reports that privacy measurements vary with corpus structure and language
[3]. FairBench therefore treats stratum-conditioned risk as an explicit outcome
rather than assuming that an average reduction protects every data subset.

## 2. Research problem

The central research question is:

> At fixed training-record, optimizer-update, and token budgets, how does
> reallocating repeated exact-record exposure to genuinely unique matched data
> change average memorization, low-FPR membership risk, cue-resistant
> extraction, and privacy gaps across predeclared data strata without degrading
> held-out utility?

The project addresses four research questions.

### RQ1 — Causal effect of exposure reallocation

Does genuinely unique replacement reduce the 8x-minus-1x membership signal
relative to untreated repetition when records, updates, and trained tokens are
exactly matched?

### RQ2 — Mechanism decomposition

How do deletion-only, identifier-only replacement, and genuinely unique
replacement differ? This comparison separates lower training dose, removal of
exact identity, and allocation of compute to independent data.

### RQ3 — Stratum-conditioned privacy consequences

Does curation reduce risk uniformly, or do some construction families retain a
larger membership or extraction signal after the average effect is reduced?

### RQ4 — Privacy and utility

Can a curated version reduce privacy exposure while remaining non-inferior on a
predeclared general held-out utility measure?

## 3. Scope and claim boundary

The initial study concerns controlled synthetic exact-record exposure during
continued language-model training. It does not claim:

- demographic fairness;
- privacy certification or differential-privacy guarantees;
- recovery of real personally identifiable information;
- membership inference on unknown closed-source pretraining corpora;
- model-family generality unless a second tokenizer/architecture passes the
  prospective replication gate;
- effectiveness of production-scale fuzzy deduplication.

The word *privacy* refers to empirically measured training-data exposure under
an explicit auditor/adversary model. A membership score is a risk indicator,
not proof that a particular individual has been harmed.

## 4. Framework

FairBench introduces a first-class curation layer before model loading:

```text
Fixed candidate universe and strata
    -> versioned curation operator
    -> immutable curated dataset bundle and lineage ledger
    -> paired independent model runs
    -> multi-level memorization and membership audit
    -> stratum effects, privacy gaps, and utility
    -> one canonical curation audit report
```

Each curated dataset bundle records its parent dataset hash, curation operator,
operator parameters, retained and introduced record identifiers, duplicate
clusters, tokenizer revision, record/update/token budget, validation results,
and artifact hashes. The curation result can therefore be inspected before any
model is trained.

## 5. Experimental design

### 5.1 Fixed candidate universe

Candidate evaluation records are generated once and reused across model runs.
A balanced membership matrix assigns each candidate in and out of training an
equal number of times across shadow and target models. This makes per-candidate
reference distributions possible and prevents each run from silently testing a
different membership problem.

Member/nonmember controls are matched on construction family, target-token
length, template, and declared metadata. Nonmembers never enter training.
Training and scoring use one immutable serialized representation and a verified
token boundary.

### 5.2 Curation arms

The primary mechanism study uses four arms:

1. **Repeated exposure:** candidate records occur at 1x or 8x exposure.
2. **Deletion-only:** repeats after the first are removed and not replaced.
3. **Identifier-only replacement:** repeats are replaced with records that use
   new identifiers but retain the original structural template.
4. **Genuinely unique replacement:** repeats are replaced with independent,
   length-matched records that pass lexical, token, and embedding near-duplicate
   gates.

The fixed-compute primary comparison is repeated exposure versus genuinely
unique replacement. Deletion-only intentionally changes dose and is a mechanism
control rather than a fixed-compute arm. Identifier-only replacement links the
new study to the existing exploratory pilot and tests whether changing identity
alone is sufficient.

### 5.3 Data strata

The initial data strata are construction families with different memorization
and cue profiles:

- token-controlled random secrets;
- structured synthetic PII-like records;
- cue-resistant naturalistic synthetic records.

These are curation-relevant data classes, not demographic groups. Results are
reported separately before any pooled estimate. A pooled claim is permitted
only if direction and scale are sufficiently coherent and the pooling rule was
fixed prospectively.

### 5.4 Model configurations

Pythia-14M is retained as a low-cost validity and sensitivity configuration. A
larger Pythia checkpoint is required to test scale within the family. A second
tokenizer/architecture is required only for a cross-family claim; otherwise the
paper will explicitly remain a Pythia-family controlled study.

All model and tokenizer revisions, runtime dependencies, optimization settings,
checkpoint schedules, seeds, and code commits are pinned. Confirmatory seeds
must not overlap the exploratory pilot.

## 6. Measurements

### 6.1 Matched memorization signal

The primary candidate endpoint is the run-level change in the 8x-minus-1x
matched member-minus-nonmember loss score caused by genuinely unique
replacement. One value is formed per independently trained run pair at one
prospectively selected nonsaturated checkpoint.

Loss is a controlled mechanistic endpoint, not by itself an operational privacy
claim. Min-K and Min-K++ provide secondary token-level checks.

### 6.2 Strong membership inference

FairBench will implement RMIA/LiRA-style reference-model attacks using the fixed
candidate membership matrix. Performance will be reported at low FPR using
held-out calibration or leave-one-run-out transfer, with sufficient nonmember
support. This is necessary because member/nonmember distribution shift can
create spurious MIA performance [4], and even strong attacks can have unstable
per-sample decisions across training randomness [5].

### 6.3 Cue-resistant extraction

Exact and near extraction are evaluated under a fixed generation budget and
predeclared prompt families. Prefix overlap and other lexical cues are measured
and controlled. This follows evidence that apparent PII reconstruction can be
driven by prompt cues rather than memorization [6]. A zero-hit result will be
reported with a binomial upper confidence bound, not as proof that extraction is
impossible.

### 6.4 Privacy gaps

For each stratum, FairBench estimates the curation effect on memorization and
membership risk. The primary heterogeneity analysis is the
construction-family-by-curation interaction. Max-minus-min gaps may be shown
descriptively but will not replace named, directional stratum contrasts.

### 6.5 Utility

Utility is evaluated with general held-out corpus loss or perplexity that is
independent of the synthetic candidate templates. Construction-matched
nonmember loss is retained as a mechanism diagnostic. A non-inferiority margin
must be justified and frozen before confirmation; failure to reject a utility
difference is not evidence of equivalence.

## 7. Statistical design

The independent unit is a trained model run, not an item or checkpoint. The
primary comparison uses paired independent runs with matched data assignment,
training seed, and optimization configuration. The primary report includes a
95% Student-t interval over paired run effects and, when the number of pairs is
at most twenty, an exact two-sided sign-flip test. Checkpoints are repeated
measurements, not replications.

Secondary construction-family and attack hypotheses use a prespecified Holm
familywise correction. Missing runs, infrastructure failures, scientific
failures, and numerical failures follow a frozen taxonomy. Scientific failures
remain outcomes; seeds are never replaced because their result is inconvenient.

## 8. Preliminary evidence

The current exploratory evidence consists of sixteen untreated and sixteen
paired identifier-replacement Pythia-14M runs. At epoch 10:

- untreated loss 8x-minus-1x effect: 0.3657, positive in 16/16 runs;
- identifier-replacement effect: -0.0047;
- paired change: -0.3704;
- paired 95% t interval: [-0.3904, -0.3505];
- all sixteen paired changes had the same sign;
- aggregate serialized token dose differed by -0.078%; records and optimizer
  updates were exactly matched.

Loss, Min-K, Min-K++, and finetuning-delta conclusions were directionally
consistent. Leave-one-run-out transferred 1% FPR thresholds were empirically
resolved. The intervention also improved construction-matched nonmember loss,
but this is not a general utility result.

These values were selected and analyzed after assignment 0 was inspected. They
are exploratory and will not be presented as confirmation. The intervention
retains most template content, so it supports an exact-identity mechanism check,
not a realistic curation efficacy claim.

## 9. Expected contributions

FairBench is designed to make four contributions:

1. **A causal decomposition of duplicate curation.** It separates deletion,
   identity replacement, and genuinely unique exposure reallocation rather than
   treating all as equivalent deduplication.
2. **A curation provenance contract.** Curated dataset versions become
   immutable, independently validated research artifacts with explicit lineage
   and exact compute budgets.
3. **Stratum-resolved privacy evaluation.** It measures whether average privacy
   improvements conceal residual exposure in curation-relevant data classes.
4. **A multi-level evidence standard.** It combines mechanistic scores,
   reference-model MIA, cue-resistant extraction, and utility without treating
   any single metric as a privacy certificate.

The novelty is not the known observation that duplicates can be memorized. It
is the fixed-compute causal and lifecycle analysis of what a curator replaces
them with, who benefits, and what evidence is required to call the resulting
dataset version preferable.

## 10. Work plan and decision gates

### Phase 1 — Research definition

Freeze the research question, threat model, curation arms, strata, candidate
endpoints, utility definition, claim boundaries, and preregistration gates. This
proposal and the companion Phase 1 design contract complete that phase.

### Phase 2 — Validity implementation

Implement first-class curation bundles, fixed candidates, exact token matching,
unique-replacement validators, source-code provenance, strong reference attacks,
cue-resistant extraction, and general utility evaluation.

### Phase 3 — Feasibility pilot

Run only enough Pythia-14M and larger-model pairs to validate the implementation,
nonsaturation, compute budget, extraction protocol, and reference attacks. No
confirmatory endpoint may be selected from confirmatory outcomes.

### Phase 4 — Preregistration and confirmation

Freeze an externally timestamped analysis plan, retire exploratory seeds, and
run the planned paired models. Confirmation proceeds only if unique replacement,
exact token accounting, fixed-candidate attacks, utility, and larger-model gates
all pass.

### Decision rules

- If genuine unique replacement does not reproduce the identifier-replacement
  direction, stop the curation-efficacy claim and report the mechanism boundary.
- If reference attacks remain uninformative, describe loss-based results as
  memorization signal rather than operational privacy risk.
- If the larger or second-family configuration reverses the effect, report
  heterogeneity and narrow the claim rather than pooling.
- If utility cannot be measured independently, remove the privacy-utility claim.
- If Phase 2 is incomplete by the submission decision date, submit an
  artifact/evaluation-method paper or defer rather than overstating the pilot.

## 11. Intended paper claim

The strongest defensible target claim is:

> Under exactly matched record, update, and token budgets, reallocating repeated
> exact-record exposure to genuinely unique matched data reduces prospectively
> measured membership signal, with quantified variation across predeclared data
> strata and without exceeding a prespecified held-out utility degradation
> margin in the tested model configurations.

Every clause requires direct evidence. If cross-architecture evidence is not
obtained, “tested model configurations” must be replaced with a Pythia-specific
scope. No current artifact supports this final claim yet.

## References

1. N. Kandpal, E. Wallace, and C. Raffel. “Deduplicating Training Data
   Mitigates Privacy Risks in Language Models.” ICML 2022.
   <https://proceedings.mlr.press/v162/kandpal22a.html>
2. R. Wei et al. “Underestimated Privacy Risks for Minority Populations in
   Large Language Model Unlearning.” ICML 2025.
   <https://proceedings.mlr.press/v267/wei25d.html>
3. A. K. Mishra, A. Boutet, and L. Magnana. “The Model's Language Matters: A
   Comparative Privacy Analysis of LLMs.” Findings of EACL 2026.
   <https://aclanthology.org/2026.findings-eacl.54/>
4. M. Duan et al. “Do Membership Inference Attacks Work on Large Language
   Models?” COLM 2024. <https://arxiv.org/abs/2402.07841>
5. J. Hayes et al. “Exploring the Limits of Strong Membership Inference Attacks
   on Large Language Models.” NeurIPS 2025.
   <https://arxiv.org/abs/2505.18773>
6. X. Luo et al. “Do LLMs Really Memorize Personally Identifiable Information?
   Revisiting PII Leakage with a Cue-Controlled Memorization Framework.” ACL
   2026. <https://aclanthology.org/2026.acl-long.1560/>
7. S. Zarifzadeh, P. Liu, and R. Shokri. “Low-Cost High-Power Membership
   Inference Attacks.” ICML 2024.
   <https://proceedings.mlr.press/v235/zarifzadeh24a.html>
