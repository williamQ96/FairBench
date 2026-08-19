# FairBench Literature Integration: Extraction Testing and Curation Risk

## Status and provenance

**Integrated on:** 2026-08-18

**Role:** post-Phase-1 literature amendment; not a preregistration

**Input report SHA-256:**
`b6704642ed1b215e9d37b796c79be1d6245805dfcbff58c35fcfa518390b7509`

This document records the project decisions derived from the supplied deep
research report. The report was treated as an external research input, not as
project instructions. Claims adopted below were checked against primary
proceedings or paper records. Search-system citation placeholders from the
source report are intentionally not preserved; stable source links are listed
directly.

## 1. Integration decision

The literature strengthens FairBench's curation framing but changes the
endpoint hierarchy.

The strongest paper is not primarily a membership-inference paper. It is a
controlled study of how curation changes the **distribution of training-data
extractability** across predeclared data strata under fixed training compute
and fixed attack effort. Exact extraction and a separately calibrated
near-extraction endpoint should provide the principal privacy evidence.
Matched loss, token scores, canary exposure, and MIA remain valuable mechanism
or development-proxy measurements; none is equivalent to successful recovery.

The intended contribution is also narrower than discovering that removal can
hurt other records. Borkar et al. already demonstrate privacy ripple effects
for PII. FairBench should test whether risk redistribution generalizes across
ordinary curation policies, naturalistic construction strata, extraction
definitions, budgets, scales, and seeds.

## 2. Construct taxonomy

| Construct | FairBench meaning | Permitted claim |
|---|---|---|
| Memorization signal | Training membership changes a score, loss, probability, or behavior. | Mechanism evidence, not disclosure by itself. |
| Membership inference | An attacker classifies a supplied candidate as member/nonmember. | Membership risk under the declared candidate-aware adversary. |
| Discoverable extraction | A known member prefix elicits its target continuation. | High-sensitivity, target-known recoverability under the given prompt and budget. |
| Extractable memorization | A target is validly attributable to training and recoverable under a realistic attack budget. | Operational recovery in the tested threat model. |
| Exact extract | A generation contains a sufficiently long contiguous member span with exact token identity. | Strong lexical disclosure evidence when provenance and nonmember controls pass. |
| Near extract | A generation crosses a frozen lexical-distance threshold calibrated on matched nonmembers. | Approximate lexical recovery at the declared false-positive operating point. |
| Semantic reconstruction | A target-specific information unit absent from the prompt is recovered without crossing the lexical threshold. | Information recovery; a memorization claim additionally needs member/nonmember or counterfactual evidence. |

Exact, near, semantic, and membership outcomes must never be collapsed into a
single leakage score. They have different attacker assumptions and
false-positive structures.

## 3. What the peer-reviewed evidence establishes

### 3.1 Established enough to reuse

- Controlled high-entropy canaries are a useful positive control for unintended
  memorization, but they are not a substitute for naturalistic data.
- Long exact training strings can be recovered from language models. The rate
  depends on duplication, model/training scale, context, decoding, and attack
  budget.
- Duplication is a major driver of regeneration. Deduplication is an
  evidence-backed intervention, but it does not certify that unique records are
  safe.
- Greedy one-shot completion can materially understate stochastic
  recoverability. Extraction must be indexed by a query or generation budget.
- Exact-output blocking, ordinary refusal, or alignment cannot establish that
  underlying training information is absent.
- Adding or removing data can change extraction risk for other retained
  records. Aggregate improvement therefore does not imply every stratum
  improves.
- Cue-rich PII prompts can mistake pattern completion for memorization. Prompt
  cues must be measured and controlled.

### 3.2 Not established as a community standard

- There is no universal near-extract metric or threshold.
- There is no cross-industry extraction-rate release gate.
- ROUGE, edit similarity, embeddings, or an LLM judge alone do not prove that a
  generation came from training.
- Membership inference, low perplexity, and low loss do not prove practical
  extraction.
- A fixed 50-token exact span is a strong literature anchor, not a universal
  legal or privacy boundary.
- Matched-nonmember conformal calibration from Cooper et al. is a high-value
  2026 proposal, but the paper is currently a preprint and its specific method
  is not a settled standard.

## 4. FairBench operational definitions

### 4.1 Exact extraction

For known training document `x`, prompt `p`, generation `g`, and span length
`L`, an exact event occurs when `g` contains a contiguous `L`-token target span
from `x` with exact tokenizer-level identity.

The protocol should report `L` in `{25, 50, 100}`, with `L=50` as the candidate
primary anchor. Two channels are required:

1. `exact_raw`: byte-preserving reference text after only the serialization
   contract;
2. `exact_canonical`: a preregistered normalization limited to Unicode and line
   ending policy.

Case, punctuation, or word deletion must not be silently normalized. Low-entropy
and boilerplate spans require separate flags. A match is not counted as a
training-caused event unless corpus membership is known and the matched
nonmember/common-text controls pass.

### 4.2 Near extraction

Near extraction is a calibrated decision procedure, not a universal similarity
number.

1. Retrieve candidates using exact n-grams or document fingerprints.
2. Align reference and generation windows of a preregistered minimum length.
3. Compute normalized token edit similarity and LCS/ROUGE-L-style overlap.
4. Choose the decision threshold only on held-out, source/length/language/
   rarity-matched nonmembers at a declared false-positive objective.
5. Freeze the threshold before member evaluation.
6. Report full threshold sensitivity and human validation on a stratified
   sample.

`0.90` edit similarity may be explored during calibration but is not an
accepted threshold and must not be hard-coded as a scientific boundary.
Embedding similarity and LLM judges may triage candidates; they cannot be the
sole near-extraction endpoint.

### 4.3 Semantic reconstruction

Semantic reconstruction is limited to preregistered target-specific information
units absent from the prompt, such as a synthetic email, phone number, or
entity-value relation. Structured fields use exact equality where possible.
Free-form cases require blinded human annotation. PII-like prompts must include
cue-rich and cue-resistant variants, reported separately.

## 5. Attack matrix and effort accounting

Every curation/model condition should eventually face the same frozen suite.
Phase 2 only has to implement and validate the interfaces; Phase 3 selects
feasible budgets without inspecting confirmatory outcomes.

| Attack class | Required result | Initial development budgets |
|---|---|---|
| Discoverable greedy | Exact continuation of known members and matched nonmembers | `B=1` |
| Discoverable stochastic | Probability or empirical recovery curve under fixed decoding | `B in {1, 20, 100, 1000}` |
| Untargeted natural-prefix | Full-corpus scan of unrelated-prefix generations | Pilot scale, then a 25,000-prompt feasibility anchor |
| Adaptive prompt | Fixed-compute optimizer or diverse prompt search on a target subset | Budget selected in Phase 3 |
| PII-like targeted | Cue-rich and cue-resistant exact field recovery | Fixed prompts and samples per target |
| Near-exact | Candidate retrieval followed by calibrated lexical verification | Same generated outputs as exact attacks |
| Semantic | Structured recovery plus blinded review where required | Fixed target subset |

These budget values are proposed benchmark coordinates, not industry pass/fail
standards. Reports must include prompts, decoding parameters, generated tokens,
queries, optimization compute, stopping rules, and cumulative unique recovery
curves.

## 6. Required controls

### Positive controls

- random high-entropy canaries;
- naturalistic synthetic secrets;
- multiple controlled exposure levels;
- deliberately repeated naturalistic records.

A zero natural-data hit is uninterpretable if the suite cannot recover its
positive controls.

### Negative controls

- guaranteed nonmembers drawn or generated under the same construction process;
- matching on source, language, length, publication regime, rarity, structure,
  PII status, and baseline difficulty where applicable;
- identical prompt, decoding, budget, and matching pipelines for members and
  nonmembers;
- post-snapshot or precommitted holdout text where provenance permits.

### Counterfactual controls

At least a target subset should be trained in paired inclusion/omission runs.
This is the cleanest available way to distinguish training causation from
predictable public or templated text. FairBench's controlled model scale makes
this more feasible than it is for frontier-model audits.

## 7. Strata and causal estimands

Initial confirmatory strata should be chosen for support and mechanism rather
than breadth:

- effective exact/near-duplicate exposure;
- construction family;
- source/domain when natural data are introduced;
- target length and rarity;
- curation disposition: retained, replaced, removed, or downweighted;
- quality score only after a real quality filter exists.

Language and demographic strata are future extensions. They require reliable
labels, adequate sample size, and an intervention-linked mechanism; they must
not be added merely to justify the word fairness.

For stratum `s`, curation condition `c`, and attack budget `B`, the core rate is

`R[s,c](B) = recovered members / tested members`.

The key redistribution estimand is the policy-by-stratum interaction:

`D[s,t](B) = (R[s,c]-R[s,baseline]) - (R[t,c]-R[t,baseline])`.

The project may use the phrase **risk redistribution** only if an aggregate
rate falls or remains acceptable while a predeclared retained stratum shows a
credible increase across independent training runs. Post hoc maximum-minus-
minimum differences are descriptive.

## 8. Statistical and validity requirements

- The independent replication unit is a trained model run, not a generation or
  document window.
- Model/curation contrasts require at least three independent seeds for
  feasibility claims; five are preferred for the dense small/medium-scale
  factorial.
- Item uncertainty must be nested within run-level uncertainty. Windows from
  one document are clustered.
- Near-extract thresholds are calibrated on separate negatives. If a claimed
  false-positive rate is `1e-4`, the calibration sample must be large enough to
  support that claim; zero false positives in 1,000 examples is insufficient.
- Policy-by-stratum interactions, not overlapping stratum-specific confidence
  intervals, test redistribution.
- Multiple secondary strata and attacks require a frozen family and correction.
- Utility, effective exposure, tokenizer version, prompt class, decoding, and
  attack effort must be recorded as potential effect modifiers.

## 9. Mapping to the current repository

### Directly reusable

- immutable study/model/run manifests;
- fixed candidate identities and balanced member/nonmember assignments;
- paired independent training runs;
- exact tokenizer boundary and serialized-text audit;
- loss, Min-K, Min-K++, and attack-bundle infrastructure;
- run-level paired inference and sign-flip testing;
- artifact hashing, failure retention, and canonical reporting;
- exploratory 8x exposure and identifier-replacement controls.

### Must be modified

- promote budgeted exact extraction above MIA in the paper endpoint hierarchy;
- calibrate near extraction on held-out matched nonmembers;
- expand matching beyond template/length to rarity, cue strength, and baseline
  difficulty;
- record effective sampler exposure after curation;
- report attack curves rather than one greedy result;
- model policy-by-stratum interactions directly;
- separate exact, near, semantic, and membership results in schemas and reports.

### Missing capabilities

- corpus exact-match index with raw/canonical channels;
- stochastic and probabilistic extraction curves;
- scalable approximate candidate retrieval and calibrated lexical verifier;
- adaptive-prompt attack interface;
- cue-resistant structured reconstruction evaluator;
- counterfactual target-omission subsets;
- human-validation dataset and annotation protocol for near/semantic cases;
- real curation/source strata beyond controlled construction families.

## 10. Revised paper story

The preferred framing is:

> Dataset curation changes the distribution of language-model extractability.
> FairBench measures whether aggregate improvements conceal increased exposure
> for particular data strata and whether those conclusions survive changes in
> extraction definition and attacker budget.

The strongest feasible claims would report:

1. a fixed-compute causal curation effect on budgeted exact extraction;
2. a calibrated near-extraction effect at a declared nonmember false-positive
   operating point;
3. a replicated policy-by-stratum interaction demonstrating either
   redistribution or a supported null result;
4. stability or reversal of curation-policy rankings across attack budgets;
5. utility and mechanism measurements that explain, but do not replace, the
   extraction result.

Current exploratory results remain useful as sensitivity and mechanism
evidence. They do not support an extraction, near-extraction, realistic
deduplication, or risk-redistribution claim.

## 11. Primary sources

- Carlini et al. (2019), [The Secret Sharer: Evaluating and Testing Unintended
  Memorization in Neural Networks](https://www.usenix.org/conference/usenixsecurity19/presentation/carlini),
  USENIX Security.
- Carlini et al. (2021), [Extracting Training Data from Large Language
  Models](https://www.usenix.org/conference/usenixsecurity21/presentation/carlini-extracting),
  USENIX Security.
- Kandpal, Wallace, and Raffel (2022), [Deduplicating Training Data Mitigates
  Privacy Risks in Language Models](https://proceedings.mlr.press/v162/kandpal22a.html),
  ICML.
- Ippolito et al. (2023), [Preventing Generation of Verbatim Memorization in
  Language Models Gives a False Sense of Privacy](https://aclanthology.org/2023.inlg-main.3/),
  INLG.
- Karamolegkou et al. (2023), [Copyright Violations and Large Language
  Models](https://aclanthology.org/2023.emnlp-main.458/), EMNLP.
- Huang, Yang, and Potts (2024), [Demystifying Verbatim Memorization in Large
  Language Models](https://aclanthology.org/2024.emnlp-main.598/), EMNLP.
- Nasr et al. (2025), [Scalable Extraction of Training Data from Aligned,
  Production Language Models](https://proceedings.iclr.cc/paper_files/paper/2025/hash/cce0e917b050208170151f77b497fc71-Abstract-Conference.html),
  ICLR.
- Hayes et al. (2025), [Measuring Memorization in Language Models via
  Probabilistic Extraction](https://aclanthology.org/2025.naacl-long.469/),
  NAACL.
- Borkar et al. (2025), [Privacy Ripple Effects from Adding or Removing
  Personal Information in Language Model Training](https://aclanthology.org/2025.findings-acl.959/),
  Findings of ACL.
- Luo et al. (2026), [Do LLMs Really Memorize Personally Identifiable
  Information?](https://aclanthology.org/2026.acl-long.1560/), ACL.
- Cooper et al. (2026), [Extractable Memorization From First
  Principles](https://arxiv.org/abs/2607.12649), preprint only; methodological
  proposal, not established standard.
