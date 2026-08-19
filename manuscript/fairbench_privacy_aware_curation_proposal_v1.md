# FairBench: Auditing the Privacy Consequences of Dataset Curation at Fixed Compute

## Research proposal v1.2

**Target:** ExtremeDataCuration 2026, co-located with IEEE BigData 2026
**Status:** Phase 1 research proposal with a frozen Phase 2 development
candidate universe; not a preregistration or a report of empirical extraction
or confirmatory results
**Date:** 2026-08-19

**Literature amendment:** 2026-08-18

Evidence and operational decisions are documented in
`docs/fairbench/extraction_testing_literature_integration_2026.md` and
`studies/literature_evidence_registry_v1.json`.
The current implementation boundary and remaining validity work are recorded in
`docs/fairbench/phase2_validity_implementation.md`.

**Phase 2 candidate-universe update (2026-08-19):** the repository now freezes
72 tokenizer-audited evaluation candidates across 36 matched pairs and three
construction families, 300 held-out calibration nonmembers, balanced four-arm
development assignments, and disjoint utility/replacement reservations under
an immutable Pythia-14M tokenizer revision. No model weights or confirmatory
seed were executed to create this artifact.

## Abstract

Dataset curation decisions are usually evaluated through data quality,
efficiency, and downstream model utility. They also change how often and in
what form training records are presented to a model, and can therefore change
training-data extractability. Existing work establishes that duplication
increases regeneration, that deduplication can reduce important privacy
attacks, and that adding or removing data can expose other retained records.
Deletion-based comparisons, however, often alter the number of training
records, optimizer updates, trained tokens, and effective exposure of surviving
data at the same time. They therefore do not isolate whether a result comes
from removing repeated exposure, reducing training dose, or reallocating
compute to new data.

FairBench is a curation-aware privacy audit framework for resolving this
ambiguity. It treats curation as a versioned intervention applied before model
training, records the lineage and exact token budget of each resulting dataset
version, and evaluates privacy consequences across predeclared data strata. The
central experiment compares repeated exact-record exposure with deletion-only,
identifier-only replacement, and genuinely unique matched replacement while
holding record, optimizer-update, and token budgets fixed where the estimand
requires it. The principal privacy endpoints are budgeted exact extraction and
near extraction calibrated on held-out matched nonmembers. Cue-resistant
semantic reconstruction is reported separately. Matched loss, token scores,
canary exposure, and strong reference-model membership inference are mechanism
or development-proxy endpoints rather than substitutes for recovery. General
held-out language-modeling utility is evaluated independently.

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

Privacy effects may also be uneven. Aggregate measurements can hide retained
records that become more extractable after other data are added or removed.
Borkar et al. directly demonstrate such privacy ripple effects for PII,
including newly exposed records after removal [8]. This means FairBench cannot
claim novelty for the general possibility of redistribution. Its open question
is whether redistribution generalizes systematically across ordinary curation
policies, naturalistic data strata, extraction definitions, budgets, scales,
and seeds. Language and demographic strata remain future extensions rather
than assumed fairness axes because current evidence does not yet identify them
cleanly in this curation intervention [2,3].

## 2. Research problem

The central research question is:

> At fixed training-record, optimizer-update, and token budgets, how does
> reallocating repeated exact-record exposure to genuinely unique matched data
> change budgeted exact extraction, calibrated near extraction, and their
> distribution across predeclared data strata without degrading held-out
> utility?

The project addresses four research questions.

### RQ1 — Fixed-compute extractability

How do the four curation arms change budgeted exact and calibrated near
extraction when records, updates, and trained tokens are matched for the
relevant contrast?

### RQ2 — Risk redistribution

Can aggregate extractability fall while a predeclared retained stratum becomes
more exposed? The primary evidence is a replicated curation-by-stratum
interaction, not a post hoc maximum gap.

### RQ3 — Mechanisms and development proxies

How much of the extraction effect is explained by effective exposure,
duplication, cue strength, target difficulty, and source? Do matched loss,
token scores, canary exposure, or low-FPR MIA predict stronger extraction out
of sample?

### RQ4 — Metric, budget, and utility robustness

Are curation-policy rankings stable across exact versus near extraction,
one-shot versus stochastic budgets, model configurations, and seeds, while
remaining non-inferior on a predeclared general held-out utility measure?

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

The project will not call a lexical near match a training-data extraction event
unless the threshold is frozen on matched nonmembers and corpus provenance is
known. It will not treat semantic similarity, an LLM judge, membership
inference, or low loss alone as evidence of successful recovery.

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
length, template, source regime, rarity, cue strength, and approximate baseline
difficulty where those fields exist. Nonmembers never enter training and face
the same prompts, decoding, budgets, and matchers as members. A counterfactual
target subset is included in one paired model and omitted from another.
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

### 6.1 Budgeted exact extraction

The candidate primary privacy endpoint is the run-level curation effect on
exact recovery under a frozen prompt, decoding, and query budget. A generation
is an exact event when it contains a contiguous tokenizer-identical target span
from a known member. FairBench reports span lengths of 25, 50, and 100 model
tokens, with 50 tokens as the candidate primary anchor following scalable
corpus-matching precedent [10]. Raw and preregistered Unicode/line-ending
canonicalized channels are reported separately.

Discoverable greedy, discoverable stochastic, and untargeted natural-prefix
attacks are not pooled. Stochastic results are reported as cumulative recovery
curves over declared budgets, initially `B in {1, 20, 100, 1000}`, because
one-shot greedy completion can understate recoverability [9]. A zero-hit result
is reported with a binomial upper confidence bound as “zero observed under
budget,” not “no extraction risk.”

### 6.2 Calibrated near extraction

Near extraction is defined procedurally. Exact n-grams or fingerprints retrieve
candidates; normalized token edit similarity and LCS/ROUGE-L-style overlap
verify aligned windows. The decision threshold is selected only on held-out,
source/length/rarity/cue-matched nonmembers at a declared false-positive
objective, then frozen before member evaluation. Full threshold-sensitivity
curves and blinded human validation of a stratified sample accompany the binary
rate.

No fixed edit, ROUGE, embedding, or LLM-judge threshold is treated as a
community standard. Embeddings and model judges may triage candidates but
cannot provide the sole near-extraction endpoint. Exact-output blocking is not
accepted as a privacy guarantee because minimally transformed recovery can
bypass it [11].

### 6.3 Cue-resistant semantic reconstruction

Semantic reconstruction is restricted to preregistered target-specific
information absent from the prompt, such as an exact synthetic PII-like field
or entity-value relation. Cue-rich and cue-resistant prompt conditions are
reported separately. Free-form semantic cases require blinded human
annotation. A semantic recovery becomes a memorization claim only with matched
nonmember or counterfactual evidence [6].

### 6.4 Mechanism and proxy endpoints

The run-level 8x-minus-1x matched member-minus-nonmember loss change remains a
mechanism endpoint. Min-K, Min-K++, target probability, and canary exposure
provide secondary checks. RMIA/LiRA-style attacks use the fixed membership
matrix and report low-FPR performance using held-out calibration or
leave-one-run-out transfer [4,5,7].

These measurements may support a development-time proxy claim only if they
predict budgeted extraction on held-out policies, strata, or runs. They cannot
replace the extraction endpoint merely because they have higher power.

### 6.5 Privacy gaps and redistribution

For each stratum, FairBench estimates the curation effect on exact and near
extraction at each prespecified budget. The primary heterogeneity evidence is a
named curation-by-stratum interaction. The phrase *risk redistribution* is used
only when aggregate recovery falls or remains acceptable while a predeclared
retained stratum shows a credible increase across independent runs. Descriptive
max-minus-min gaps do not establish redistribution.

### 6.6 Utility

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

Exact and near event uncertainty within a model is conditional on that model;
policy inference is performed across independent training runs. Near-match
windows are clustered by source document. Thresholds are selected on separate
calibration negatives, and policy-by-stratum interaction models control
prespecified exposure, length, rarity, cue, and difficulty variables.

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

FairBench is designed to make five contributions:

1. **A causal fixed-compute curation comparison.** It separates deletion,
   identity replacement, and genuinely unique exposure reallocation rather than
   treating all as equivalent deduplication.
2. **A curation provenance contract.** Curated dataset versions become
   immutable, independently validated research artifacts with explicit lineage
   and exact compute budgets.
3. **Calibrated extraction endpoints.** It separates exact, near, semantic, and
   membership outcomes; indexes recovery by attacker budget; and calibrates near
   matches on held-out matched nonmembers.
4. **A direct test of risk redistribution.** It measures whether aggregate
   improvements conceal increased exposure in a predeclared retained stratum.
5. **Proxy-to-attack validation.** It tests whether cheap development measures
   predict stronger extraction rather than assuming that loss or MIA is a
   disclosure endpoint.

The novelty is not the known observation that duplicates can be memorized. It
is also not the first observation that removal can expose other data [8]. It is
the systematic fixed-compute analysis of what a curator replaces duplicates
with, how extractability moves across strata and attack budgets, and what
evidence is required to call the resulting dataset version preferable.

## 10. Work plan and decision gates

### Phase 1 — Research definition

Freeze the research question, threat model, curation arms, strata, candidate
endpoints, utility definition, claim boundaries, and preregistration gates. This
proposal and the companion Phase 1 design contract complete that phase.

### Phase 2 — Validity implementation

The development layer now implements first-class immutable curation bundles,
fixed-candidate and balanced-membership validation, exact token matching,
unique-replacement validators, source-code provenance, stochastic attack
curves, held-out near-match calibration, cue-resistant structured
reconstruction, counterfactual target omission, and a fixed-compute adaptive
prompt interface. Strong reference-attack plumbing is retained from StratumMIA.

The real development candidate universe is now materialized and checked in. It
passes runtime tokenizer round trips and target-boundary checks; balanced
membership; partition isolation; low-entropy and prompt-cue controls; and zero
cross-record exact target-span collisions at 25, 50, and 100 tokenizer IDs.
Phase 2 remains open until all four curation arms are materialized, a production
embedding gate and reviewed independent utility corpus are frozen, and real
trained-model canary/repeated positive controls plus matched nulls pass. The
curation manifest is enforced and hash-linked before model loading.
A scalable whole-corpus exact-match index and blinded free-form annotation also
remain implementation work. No confirmatory run is authorized.

### Phase 3 — Feasibility pilot

Run only enough Pythia-14M and larger-model pairs to validate the implementation,
nonsaturation, compute budget, positive-control sensitivity, near-match false
positives, extraction budget curves, and reference attacks. The feasibility
stage must determine whether a 25,000-prompt untargeted development attack and
budgets up to 1,000 target attempts are informative and affordable. No
confirmatory endpoint may be selected from confirmatory outcomes.

### Phase 4 — Preregistration and confirmation

Freeze an externally timestamped analysis plan, retire exploratory seeds, and
run the planned paired models. Confirmation proceeds only if unique replacement,
exact token accounting, fixed-candidate attacks, utility, and larger-model gates
all pass.

### Decision rules

- If genuine unique replacement does not reproduce the identifier-replacement
  direction, stop the curation-efficacy claim and report the mechanism boundary.
- If the extraction suite cannot recover preregistered positive controls, stop;
  a zero-hit natural-data result is not interpretable.
- If exact and calibrated near extraction remain too rare for the planned
  contrast, narrow the paper to a validated evaluation/proxy study or redesign
  prospectively rather than promoting MIA to a recovery endpoint.
- If reference attacks remain uninformative, describe loss/MIA results as
  mechanism or membership evidence rather than operational extraction risk.
- If the larger or second-family configuration reverses the effect, report
  heterogeneity and narrow the claim rather than pooling.
- If curation rankings reverse across attack budgets, make budget sensitivity a
  primary result rather than choosing the favorable budget.
- If utility cannot be measured independently, remove the privacy-utility claim.
- If Phase 2 is incomplete by the submission decision date, submit an
  artifact/evaluation-method paper or defer rather than overstating the pilot.

## 11. Intended paper claim

The strongest defensible target claim is:

> Under exactly matched record, update, and token budgets, reallocating repeated
> exact-record exposure to genuinely unique matched data changes budgeted exact
> and calibrated near extraction, with a replicated and quantified distribution
> of effects across predeclared data strata and without exceeding a
> prespecified held-out utility degradation margin in the tested model
> configurations.

Every clause requires direct evidence. If cross-architecture evidence is not
obtained, “tested model configurations” must be replaced with a Pythia-specific
scope. If a retained stratum increases while the aggregate decreases, the paper
may add a risk-redistribution claim only with a prospectively defined
curation-by-stratum interaction. If no such interaction is supported, that null
result remains scientifically meaningful. No current artifact supports either
final claim yet.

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
8. J. Borkar et al. “Privacy Ripple Effects from Adding or Removing Personal
   Information in Language Model Training.” Findings of ACL 2025.
   <https://aclanthology.org/2025.findings-acl.959/>
9. J. Hayes et al. “Measuring Memorization in Language Models via
   Probabilistic Extraction.” NAACL 2025.
   <https://aclanthology.org/2025.naacl-long.469/>
10. M. Nasr et al. “Scalable Extraction of Training Data from Aligned,
    Production Language Models.” ICLR 2025.
    <https://proceedings.iclr.cc/paper_files/paper/2025/hash/cce0e917b050208170151f77b497fc71-Abstract-Conference.html>
11. D. Ippolito et al. “Preventing Generation of Verbatim Memorization in
    Language Models Gives a False Sense of Privacy.” INLG 2023.
    <https://aclanthology.org/2023.inlg-main.3/>
12. N. Carlini et al. “The Secret Sharer: Evaluating and Testing Unintended
    Memorization in Neural Networks.” USENIX Security 2019.
    <https://www.usenix.org/conference/usenixsecurity19/presentation/carlini>
13. N. Carlini et al. “Extracting Training Data from Large Language Models.”
    USENIX Security 2021.
    <https://www.usenix.org/conference/usenixsecurity21/presentation/carlini-extracting>
14. J. Huang, D. Yang, and C. Potts. “Demystifying Verbatim Memorization in
    Large Language Models.” EMNLP 2024.
    <https://aclanthology.org/2024.emnlp-main.598/>
15. A. F. Cooper et al. “Extractable Memorization From First Principles.”
    arXiv preprint, 2026. This is not peer-reviewed as of this amendment.
    <https://arxiv.org/abs/2607.12649>
