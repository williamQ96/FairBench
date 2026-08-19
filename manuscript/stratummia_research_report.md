# StratumMIA: A Causal Harness for Training-Data Exposure Audits

> Historical pre-pilot report. The current exploratory evidence and research
> decision are in `docs/stratummia/phase6_pilot_results_and_decision.md` and
> `docs/stratummia/first_principles_reassessment_2026.md`.

## Research report — not publish-ready

### Abstract

Membership-inference measurements for language models are sensitive to training
data definition, tokenization, attack choice, and the unit treated as
independent. We rebuilt an earlier synthetic benchmark as StratumMIA, a causal
experimental harness in which training-data treatments are physically
materialized, assigned to persistent opaque strata through randomized balanced
Latin squares, and analyzed at the independent training-assignment level. The
implementation preserves exact serialized text and tokenizer offsets across
training and scoring, emits raw token log probabilities, evaluates seven attack
scores, and separates descriptive item discrimination from causal inference.

This report presents validation and toy-model control results, not a substantive
main-study result. A base-checkpoint null control produced loss-attack AUROC 0.496
and 0.480 in two assignments. In a deliberately extreme 64x repetition positive
control, loss, zlib, Min-K%++, and reference-delta attacks each achieved AUROC
1.00 within the 64x arm in two independently randomized assignments. Capping
training exposure at one record per item reduced the retrospective 64x-minus-1x
loss-gap estimate from 0.277 to approximately zero. Both causal analyses have
effective sample size two and randomization p-value 1.0; they are mechanism
checks, not inferential claims. Power calculations show that the original
16-assignment design has approximately 52% power for a standardized effect of
0.5, motivating a 32-assignment draft design. No scientifically relevant model
family, 8x main effect, or confirmatory mitigation result has yet been evaluated.
Accordingly, the project is not publish-ready.

## 1. Motivation

Training-data membership is not directly observable from a model output. An
audit must define membership, construct valid controls, specify an adversary,
and separate training randomness from repeated measurements on one model.
LiRA demonstrated that per-example likelihood ratios can require distributions
over independently trained models rather than one global loss threshold
[1]. More recent large-language-model studies report that even strong attacks
can have limited aggregate AUROC and unstable per-sample decisions across
training randomness [2]. These findings make a model-training assignment—not an
item pair—the natural independence unit for causal claims about data treatment.

Duplication is a particularly credible treatment. Prior work found that
deduplicating language-model training data reduces memorization and attack
success [3]. Reference-free Min-K% [4] and Min-K%++ [5] provide stronger token-
level baselines than mean loss alone, while MIMIR demonstrates that attack
conclusions depend on dataset and model choice [6]. StratumMIA does not propose
another attack. It asks whether controlled training-data treatments cause
changes in matched-pair membership signals, with assignment-level uncertainty.

The intended research questions are:

1. Can every declared treatment be verified in the exact serialized training
   data before a model is loaded?
2. Can treatment labels be randomized independently of persistent stratum
   identity?
3. Can an attack ladder distinguish an unexposed null from deliberately extreme
   exposure?
4. Does operational deduplication remove the induced exposure contrast?
5. What assignment replication would be required for a main factorial study?

Questions 1–4 receive engineering or toy-control answers here. Question 5
receives a planning calculation. No main-study effect is reported.

## 2. Experimental Design

### 2.1 Units and assignment

A study specification declares persistent opaque strata, treatment cells,
items per stratum, and independent assignment replicates. Unit identifiers are
derived from the study and data seed; changing the assignment seed leaves units
fixed. Treatment is assigned using a balanced Latin square with independently
randomized row, column, and treatment-symbol permutations. Within a complete
square, every assignment contains every treatment once and every stratum
receives every treatment once.

The planned main design is a 2×2×2×2 factorial crossing duplication count (1x,
8x), hexadecimal canary entropy (32, 64 bits), deterministic target-token
replacement noise (0, 0.25), and target length (24, 40 whitespace words). The
16-run version is exploratory. A 32-run confirmatory design and analysis plan
remain drafts.

The positive control is a separate two-cell study changing only duplication
(1x, 64x). It contains two assignment replicates and eight matched pairs per
treatment. Keeping this control separate prevents its extreme exposure from
silently redefining the main estimand.

### 2.2 Matched membership controls

Every member has one nonmember with the same scenario, label, target skeleton,
noise locations, length, and treatment metadata. The pair differs only in a
synthetic case token and canary. Only member serialized texts are materialized
as training records. Validation rejects any nonmember identifier or text in the
training set. The design therefore tests membership of specific synthetic
records; it does not represent natural-document membership or demographic
privacy.

### 2.3 Tokenization and training

The sole serialized form is `prompt + "\n" + target`. A fast tokenizer returns
offsets over that exact string with special tokens disabled. Validation requires
lossless round-trip decoding, full character coverage, no gaps or overlaps, no
token crossing the recorded target boundary, and sequence length below a hard
ceiling. Truncation is forbidden. An initial 128-token limit failed on real GPT-2
tokenization; the full main-design range was 92–176 tokens and the limit was
corrected to 192 before training.

One model is trained per assignment. The current runner uses deterministic full-
sequence causal-language-model training and target-only scoring. It records base
and trained checkpoints, loss traces, exact environment versions, tokenizer
audits, safe-tensor weights, and SHA-256 inventories. Model outputs include every
target token's identifier, character offsets, log probability, and the
conditional-distribution moments required by Min-K%++.

### 2.4 Attacks and endpoints

The deterministic attack ladder contains mean target log probability, zlib-
normalized log probability, Min-K% at 10% and 20%, Min-K%++ at 10% and 20%, and
trained-minus-base reference delta. AUROC and TPR at 1% and 5% FPR are reported
descriptively. These low-FPR points are essential because aggregate AUROC can
hide operationally poor membership decisions [1,2].

For causal analysis, the endpoint is the member attack score minus its matched
nonmember score. Item pairs are averaged within assignment/stratum units. A
factor contrast is then computed once per independently trained assignment, and
uncertainty is based on those contrasts. Duplicating item measurements cannot
increase effective sample size.

### 2.5 Inference and claim boundary

The current estimator reports a high-minus-low factorial main effect, an
assignment-cluster percentile bootstrap, and a sharp-null randomization test that
replays the declared Latin-square mechanism. Incomplete assignment blocks,
reused model-run identifiers, label mismatches, and missing runs fail closed.
Unlocked plans are labeled exploratory. Passing these checks establishes
internal consistency, not construct validity or privacy certification.

## 3. Validation

The repository contains design-validation, unit, metamorphic, randomization,
fault-injection, simulated-coverage, and end-to-end tests. Injected nonmember
contamination, target-boundary corruption, training-text mutation, floating
model revisions, tokenizer boundary merges, truncation, endpoint label changes,
artifact mutation, and incomplete run sets are rejected. The full test suite
passes 267 tests as of 2026-07-22.

A deterministic regression test covers 60 synthetic trials. A larger audit used
500 independent normal-noise simulations with 16 assignment contrasts and 1,000
cluster-bootstrap draws: the nominal 95% interval covered 466/500 times (93.2%).
A separate sharp-null audit rejected 4/100 times at alpha 0.05 using 199
restricted randomizations per simulation. These results support exploratory use
but show mild percentile-bootstrap undercoverage. Heteroskedastic, heavy-tailed,
multi-checkpoint, and missing-run simulations remain necessary before locking a
confirmatory analysis.

## 4. Results

### 4.1 Plumbing smoke

A two-layer Tiny-GPT-2 fixture trained for one epoch on one main-design
assignment. Training loss decreased from 10.828 to 10.754. Attack AUROCs ranged
from 0.484 to 0.510, showing that this smoke was not a sensitivity control. The
result is retained as an inconclusive experiment rather than presented as a null
main effect.

### 4.2 Base-model null control

Before training, membership labels are arbitrary with respect to model exposure.
Across the two positive-control assignments, loss AUROC was 0.496 and 0.480.
Reference delta, which is identically zero when the reference and evaluated
checkpoints are both the base model, produced AUROC 0.500 in both runs. These
results support absence of label leakage through the attack code in this toy
setting; they do not establish calibrated type-I error.

### 4.3 Extreme-exposure positive control

The 112k-parameter random GPT-2 fixture trained for ten epochs on the 1x/64x
study. Final training losses were 0.066 and 0.071 in the two runs. Within the 64x
arm, loss, zlib, Min-K%++ 10%, and reference-delta AUROC were all 1.00 in both
assignments. Within the 1x arms, corresponding AUROCs varied around chance
(approximately 0.44–0.61). Thus the attack path detects deliberately extreme
exposure and distinguishes it from the low-exposure arm under two randomized
assignments.

The loss-pair-gap 64x-minus-1x contrasts were 0.354 and 0.199. Their mean was
0.277. Effective sample size was two, and the restricted randomization p-value
was 1.0. The result is a replicated sensitivity check, not a statistically
significant treatment estimate.

### 4.4 Deduplication mechanism check

The deduplication condition used the same assignments, model architecture,
training seeds, epochs, and optimizer settings but capped every item at one
effective training record. The cap reduced each assignment from 520 materialized
records to 16 effective records. The two loss-gap contrasts were approximately
equal and opposite; their mean was −0.000014. This is causally consistent with
removing the duplication manipulation and aligns qualitatively with prior
deduplication results [3]. With two runs, it is not an efficacy estimate.

### 4.5 Power and precision

Under a two-sided normal approximation at alpha 0.05, 16 independent assignments
provide power 0.516 for standardized effect 0.5 and 0.893 for effect 0.8. Thirty-
two assignments provide power 0.807 for effect 0.5. Because the main design must
contain complete 16-cell squares, approximate 80% power requires 16, 32, or 128
assignments for standardized effects 0.8, 0.5, or 0.25 respectively. These
calculations motivate the 32-run draft but must be replaced with pilot-informed
simulation before preregistration.

## 5. Research Contribution Assessment

The engineering contribution is currently the strongest: a compact, auditable
path from randomized data treatment through raw token evidence to assignment-
level analysis. The evaluation contribution is preliminary: null, positive, and
deduplication controls demonstrate that failure states and sensitivity can be
measured. The dataset contribution is negligible because all records are
synthetic. The research contribution is unestablished because no realistic
model family, main 8x effect, strong reference-model attack such as LiRA, or
confirmatory replication has been completed.

This distinction matters in light of evidence that weak or aggregate attacks can
be brittle and sample decisions unstable [2]. The current attack ladder is a
credible baseline set, not a substitute for shadow/reference-model experiments.
Likewise, exact hashes and passing tests show provenance and implementation
consistency, not validity of a privacy construct.

## 6. Limitations and Required Evidence

1. All trained models in the retained experiments are tiny plumbing fixtures.
2. The main 8x factorial effect is unknown; one incomplete 8x probe is excluded
   from causal aggregation.
3. The extreme positive control is intentionally saturated and cannot provide a
   realistic effect-size prior.
4. Only two assignment replicates support the control and mitigation checks.
5. LiRA/shadow models [1,2], neighborhood attacks, and newer active-
   reconstruction approaches are absent.
6. The response-noise, entropy, and length factors may not justify a 16-cell
   design unless stronger causal hypotheses are specified.
7. Target-only versus full-sequence training is not yet an ablation.
8. No differential-privacy, clipping, or realistic deduplication pipeline is
   evaluated.
9. No model-family or scale replication exists.
10. No external preregistration timestamp exists; the confirmatory plan is a
    draft.

Publication readiness would require: a relevant safetensors model and compute
environment; an 8x pilot with non-saturated signal; pilot-informed type-I error,
coverage, and power simulations; a locked external preregistration; at least 32
complete independent assignments for a medium-effect design; strong reference-
model attacks; a null, positive, mitigation, and objective ablation; at least one
model-family replication; and a novelty comparison against existing controlled
memorization and MIA work.

## 7. Conclusion

The project now measures what its code claims to measure at the engineering
level: real serialized exposure, randomized persistent units, exact target-token
scores, and assignment-level contrasts. The retained toy experiments show a
clean null at the base checkpoint, perfect detection under extreme repetition,
and removal of the induced contrast under a one-exposure cap. They do not answer
the proposed main research question for realistic language models. The correct
scientific conclusion is therefore not a positive privacy claim but a bounded
one: the harness is ready for a properly powered pilot; the research result is
not ready for publication.

## Evidence and Reproducibility

`studies/report_inputs_v3.json` is the single inclusion/exclusion specification.
`stratummia.reporting` verifies every referenced bundle and generates one
`canonical_results.json`, one report, and two figures. The canonical local report
is `experiments/runs/stratummia_canonical_report_v3/`; raw runs remain ignored by
git because they contain model weights and large token-level artifacts. Each run
and derived bundle has an internal SHA-256 inventory. The exact Python model
runtime is pinned in `requirements/model-runtime.lock.txt`.

## References

[1] N. Carlini et al. “Membership Inference Attacks From First Principles.”
IEEE Symposium on Security and Privacy, 2022. https://arxiv.org/abs/2112.03570

[2] J. Hayes et al. “Exploring the Limits of Strong Membership Inference Attacks
on Large Language Models.” 2025. https://arxiv.org/abs/2505.18773

[3] N. Kandpal, E. Wallace, and C. Raffel. “Deduplicating Training Data Mitigates
Privacy Risks in Language Models.” ICML 2022.
https://proceedings.mlr.press/v162/kandpal22a.html

[4] W. Shi et al. “Detecting Pretraining Data from Large Language Models.” ICLR
2024. https://arxiv.org/abs/2310.16789

[5] J. Zhang et al. “Min-K%++: Improved Baseline for Detecting Pre-Training Data
from Large Language Models.” ICLR 2025. https://arxiv.org/abs/2404.02936

[6] M. Duan et al. “Do Membership Inference Attacks Work on Large Language
Models?” 2024. https://arxiv.org/abs/2402.07841

[7] N. Carlini et al. “Extracting Training Data from Large Language Models.”
USENIX Security 2021. https://arxiv.org/abs/2012.07805

[8] K. Liu et al. “Language Models May Verbatim Complete Text They Were Not
Explicitly Trained On.” ICML 2025.
https://proceedings.mlr.press/v267/liu25h.html
