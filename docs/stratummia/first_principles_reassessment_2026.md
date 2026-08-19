# StratumMIA First-Principles Reassessment (2026)

> Repository update (2026-08-18): the legacy FairBench v1 package, tests,
> configs, reports, and documentation have now been moved to
> `legacy/fairbench_v1/`. References below to legacy material being co-located
> describe the repository state at the time of this reassessment.

## Executive decision

The active StratumMIA code is an unusually careful experimental harness, but
its original research formulation is too broad for its evidence. The strongest
preservable core is randomized exposure assignment, exact serialization,
independent model-run inference, raw-score provenance, and fail-closed artifact
validation. The weakest core is the scientific meaning assigned to synthetic
“strata” and three tokenization-confounded factors.

The project should become a smaller causal study of **fixed-compute exact-record
exposure and exposure reallocation**, with data-construction families and
cross-model validation. It should not claim fairness, realistic deduplication,
or isolated entropy/noise/length effects yet.

This decision is evidence-driven: a completed 16-pair Pythia-14M pilot found a
large, attack-robust 8x effect and its removal under record/update-matched
identifier replacement. The same pilot showed that the proposed heterogeneity
variables are composites. A confirmatory study is therefore not frozen.

## Phase 1 — Reconstruction

### Actual problem, users, inputs, and outputs

**Fact.** The project trains causal language models on controlled synthetic
records and estimates how an assigned training-data treatment changes a matched
member-versus-nonmember attack-score gap.

The intended users are privacy/memorization researchers, artifact reviewers,
and engineers validating an experimental result—not end users seeking a
privacy certificate.

Inputs are versioned study specifications, model specifications, seeds, a
commit-pinned Hugging Face model/tokenizer, and analysis plans. Outputs are
randomization schedules, generated member/nonmember items, training records,
tokenization audits, checkpoints, token-level scores, attack bundles, causal
contrasts, simulations, manifests, and reports.

### Data and control flow

```mermaid
flowchart LR
  S["Study/model specs"] --> B["Generate assignments and records"]
  B --> V["Fail-closed design and token audit"]
  V --> T["One independent training run per assignment"]
  T --> R["Raw target-token scores by checkpoint"]
  R --> A["Deterministic attack ladder"]
  A --> C["Aggregate within run; causal contrasts across runs"]
  C --> E["Power, provenance, and bounded report"]
```

There are no API-agent calls, prompt chains, retrieval agents, or runtime LLM
orchestration. The language model is the experimental subject. Training and
scoring are stateful; attacks and analysis are deterministic functions of saved
evidence.

### Core abstractions

- `StudySpec` and `TreatmentCell`: fixed 2x2x2x2 factorial declarations.
- `AssignmentRecord`: randomized Latin-square mapping of persistent strata to
  treatment cells.
- `StudyItem` / `TrainingRecord`: matched evaluation items and materialized
  exposure.
- `ModelRunSpec`: commit, tokenizer, optimization, checkpoints, and mitigation.
- `ItemScore` / `AttackScore` / `EndpointRecord`: raw measurement, attack
  transformation, and assignment-level causal endpoint.
- Manifests: immutable artifact inventories and trust transitions.

### Validation, trust boundaries, and failures

Preservable validation includes Cartesian-design checks, randomized-balance
checks, member-only training checks, exact serialization hashes, tokenizer
round trips, no truncation, target-boundary checks, finite scores, complete run
sets, unique model-run IDs, artifact hashing, and retained failure manifests.

Trust boundaries are: human-authored specs; external model/tokenizer code and
weights; GPU/runtime nondeterminism; raw model evidence; deterministic derived
analysis; and analyst choices made after seeing data. Artifact hashes protect
integrity, not construct validity. Commit pins protect version identity, not
model-card correctness. Seeds improve replayability, not statistical
independence if data are reused incorrectly.

Observable failures include invalid design, contamination, token-boundary
failure, training/runtime failure, nonfinite loss, missing/tampered artifact,
incomplete attack bundle, insufficient low-FPR resolution, and nonunique run
identity. Under-observed failures include endpoint selection, semantic decoy
overlap, model-family dependence, and analyst exclusions.

### Complexity classification

**Essential complexity:** independently trained models; explicit membership
construction; token-level auditing; raw evidence preservation; strong attacks;
run-level uncertainty; and reproducible model/tool versions.

**Accidental complexity:** 22 small modules, separate bundle/build/report
layers, duplicated manifest logic, a full factorial before factor validity, and
legacy FairBench material co-located with the active repository.

**Earlier-model/process complexity:** extensive prose gates and rigid staged
documents appear to compensate for unreliable project-level reasoning. They
helped expose errors, but many restate the same claim boundary. The runtime
itself contains little Model Capability Debt because it does not use an LLM as
an orchestrator.

### Historical constraints inferred from the repository

**Inference.** The architecture was optimized to prevent an earlier coding
agent from silently changing schemas, evidence, or claims across stages. That
explains immutable one-way bundles, many narrowly scoped validators, and a
canonical report generator. Those constraints remain valuable at the raw-
evidence boundary but are excessive for every intermediate deterministic file.

## Phase 2 — Assumption audit

| Assumption | Classification | Evidence and consequence |
|---|---|---|
| A full 16-cell factorial is required | Actively harmful | Three factors are composites; the factorial spends runs on uninterpretable interactions. |
| Opaque strata represent meaningful heterogeneity | No longer necessary | They are useful blocking units but have no population meaning. Drop “fairness” or subgroup language. |
| 32/64-bit canaries isolate entropy | Actively harmful | They also change character and token length. |
| Word count isolates target length | Historical workaround | Exact tokenizer length is measurable and should be assigned directly. |
| Replacement rate isolates noise | Actively harmful | It changes rarity, morphology, and tokenization. |
| One trained model per assignment is the independence unit | Still valid | Preserve for treatment-effect inference. |
| Items may change across independent runs | Probably valid for average treatment effects; harmful for LiRA | Strong per-sample reference attacks require a fixed candidate universe with balanced in/out membership. |
| Matched member/nonmember templates remove distribution shift | Probably valid but should be tested | Token lengths nearly match, but lexical identifiers differ and all data are synthetic. Add classifier/two-sample diagnostics. |
| Mean loss plus Min-K variants are an adequate attack suite | Probably valid only as baselines | Add RMIA/LiRA and a cue-controlled extraction endpoint before broad claims. |
| Same-model base delta is a reference attack | No longer necessary | It is only a finetuning-delta diagnostic and has been renamed. |
| Within-run TPR@1% is estimable | Actively harmful | 64 nonmembers give 1.5625% resolution. Use held-out transferred thresholds or withhold. |
| More checkpoints are independent evidence | Actively harmful | Checkpoints share a run. Treat them as a trajectory with multiplicity or choose prospectively. |
| Deduplication can be evaluated by dropping records | Actively harmful | It confounds exposure, updates, tokens, and utility. |
| Identifier-replaced records are unique-data controls | Probably valid but should be tested | Exact strings are new, but most template tokens remain shared. |
| Percentile cluster bootstrap is sufficient | No longer necessary | It undercovered; use run-level t intervals plus exact/design tests and calibration. |
| A normal-approximation d=0.5 power table is adequate | No longer necessary | Pilot residual resampling is now available. |
| Every transformation needs a separate schema/module | Historical workaround | Keep schemas at trust boundaries; merge internal pure transforms. |
| Human intervention is needed between every stage | Historical workaround | Automated verification can safely compose deterministic derivations after raw evidence exists. |
| The research objective is stratum-conditioned MIA | Actively harmful | Current strata lack semantic meaning. Reframe around controlled exposure and construction families. |

## Phase 3 — Adversarial component review

| Component/file group | Decision | Reason |
|---|---|---|
| `schema.py`, `builder.py` | REFACTOR | Keep assignment and membership concepts; replace fixed four-field `TreatmentCell` with typed, token-audited construction factors and a fixed candidate universe. |
| Latin-square assignment | KEEP BUT SIMPLIFY | It gives balanced within-run contrasts. Use it only when a complete rotation answers the question; do not require a 16-cell square globally. |
| `validation.py`, `tokenization.py` | KEEP | These enforce genuine trust boundaries and prevented real errors. Add exact pair-token and decoy-distance gates. |
| `model_spec.py`, `run_model.py` | KEEP BUT SIMPLIFY | One runner is appropriate. Separate data choice, membership mask, model seed, and optimizer seed; record token/update dose natively. |
| `scoring.py` | KEEP | Raw token scores are reusable evidence. Add prompt/target cue partitions and general held-out utility. |
| `attacks.py` | REFACTOR | Keep loss/Min-K/Min-K++; keep finetuning delta as diagnostic; implement true reference/shadow attacks over repeated candidate items. |
| `threshold_transfer.py` | KEEP | It fixes a concrete low-FPR validity problem. Add confidence intervals and calibration drift diagnostics. |
| `analysis.py`, `run_analysis.py` | MERGE | Retain run-level estimands, exact randomization, t intervals, and multiplicity policy in one analysis surface. |
| `pilot_synthesis.py`, `mitigation_analysis.py`, `empirical_power.py` | MERGE AFTER PILOT | They are useful evidence-specific tools now, but a generic run-level estimand table can replace three CLIs. |
| `bundle.py`, repeated manifest helpers | MERGE | One artifact-store/verifier abstraction is enough. |
| `reporting.py` and canonical report inputs | KEEP BUT SIMPLIFY | A generated report is useful; stop embedding outdated scientific conclusions in code. Render from a result registry plus explicit claim ledger. |
| Original 2x2x2x2 design | DELETE from future studies | Retain artifacts historically; do not confirm uninterpretable interactions. |
| Tiny random-model controls | KEEP as CI tests | They validate plumbing, not science. Do not feature them as substantive baselines. |
| Legacy `src/fairbench` | DELETE from active research repository when archival copy exists | Package exclusion is good, but co-location still creates navigation and test debt. |

No redundant agents or LLM calls exist. The redundancy is deterministic module
and validation layering, not multi-agent orchestration.

## Model Capability Debt audit

| Suspected debt | Original limitation | Does it remain? | Simplest replacement | Required experiment |
|---|---|---|---|---|
| Many phase documents restating state | Earlier models lost project context and claim boundaries | Reduced, not eliminated | One machine-readable evidence/claim registry plus one current research decision document | Generate old and new reports; verify identical artifact inclusion and all claim-boundary tests. |
| Narrow one-purpose CLIs | Earlier agents were safer with tiny local tasks | Mostly reduced | One composable pipeline for deterministic post-training derivations | Compare hashes/results and injected-failure observability. |
| Fixed rigid treatment schema | Rigid structures constrained unreliable generation | No longer justified scientifically | Typed factor plug-ins with factor-specific validators | Reproduce v1, then validate token-controlled v2 construction. |
| Manual handoff between run, attack, analysis, report | Guarded against skipped validation | Partly reduced | Automatically advance only after verifier success; retain immutable raw boundary | Fault-inject every transition and compare failure retention. |
| Canonical prose generated in code | Earlier models produced inconsistent reports | Mostly reduced | Generate tables from evidence; keep scientific interpretation in reviewed manuscript text | Cross-check every numeric claim against registry. |
| Full-factorial generality before a focused question | Earlier reasoning favored exhaustive decomposition | No | Targeted orthogonal experiments | Simulate precision/cost and compare identified estimands per GPU-hour. |

The raw artifact manifests, exact serialization, and independent-run inference
are not Model Capability Debt. Removing them would reduce scientific validity.

## Phase 4 — Capability upgrade analysis

| Opportunity | Old approach | New approach | Benefit | Risk | Validation |
|---|---|---|---|---|---|
| Repository reasoning | Staged documents and narrow modules | Maintain one live evidence graph linking claims to files and hashes | Less drift and duplicate prose | Central registry bug | Mutate/exclude fixtures and test every dependent claim invalidates. |
| Context integration | Treat four convenient generator knobs as scientific factors | Jointly inspect generator, tokenizer, attacks, and estimand before naming constructs | Avoids false entropy/noise claims | More up-front analysis | Token, lexical, and classifier balance audits. |
| Strong tool use | Manual per-stage invocation | Verified resumable experiment runner across two GPUs | Lower operator error and latency | Scheduler complexity | Replay one pilot and compare manifests. |
| Scientific self-critique | Positive-control gate was accepted despite failing as written | Executable gates and contradiction checks between plans/results | Prevents narrative override | Over-rigid gates | Seed deliberate plan/result conflicts in tests. |
| Research synthesis | Contribution chosen from familiar older baselines | Continuously compare against current strong attacks and cue-controlled memorization work | Better novelty and construct validity | Literature churn | Timestamp search protocol and reviewer-style related-work audit. |
| Structured generation | Many bespoke JSON conversions | Direct validated dataclasses at trust boundaries, ordinary objects internally | Less schema plumbing | Fewer audit artifacts | Property tests and round-trip old bundles. |

## Phase 5 — First-principles redesign

### Revised research question

> At fixed training-record, update, and token budgets, how does repeated exact-
> record exposure change membership and cue-resistant memorization, and does
> reallocating that budget to genuinely unique matched data remove the risk
> without harming held-out utility across construction families and model
> scales?

This preserves the privacy/memorization objective while dropping unsupported
fairness and generic-stratum claims.

### Minimal architecture

1. **Design generator and auditor.** Build a fixed candidate universe, balanced
   in/out membership masks, treatment assignments, unique replacement pool,
   and exact token-dose ledger. Factor families are explicit and separately
   validated.
2. **Training/scoring runner.** Train one model per independent seed/config;
   save selected checkpoints, raw token scores, general held-out loss, and
   resource telemetry.
3. **Attack evaluator.** Compute deterministic baselines and reference attacks
   using shadow in/out distributions. Calibrate thresholds only on other runs.
4. **Run-level analysis.** Produce prespecified paired effects, t intervals,
   exact/design tests, multiplicity corrections, power, and missing-run
   sensitivity.
5. **Artifact and claim registry.** Hash raw evidence, record exclusions, and
   map each generated table/claim to verified inputs.

### End-to-end flow and boundaries

Generate token-controlled candidates once. Independently randomize treatment,
membership, model initialization, and data-order seeds. Audit exact exposure
before model loading. Train untreated and replacement arms with matched
records/updates/tokens. Score the same candidate universe. Derive attacks
without mutating raw scores. Estimate within-config paired effects over model
runs, then treat model configuration as the unit for generality claims.

Deterministic code owns generation, token accounting, scheduling, metrics,
hashes, and inference. Models own only training and conditional probabilities.
Human/research judgment owns construct definitions, smallest meaningful effects,
exclusion rules, and claim interpretation.

### Validation and evaluation

- Exact equality gates for record count, optimizer steps, and trained tokens.
- Lexical and embedding-distance gates proving replacement records are not
  near-duplicates of evaluation records.
- Exact token-count balance within every member/nonmember pair.
- A classifier two-sample test for residual member/nonmember distribution shift.
- Base null, 8x sensitivity, label-permutation null, unique-replacement control,
  deletion-only ablation, and general held-out utility.
- Loss, Min-K, Min-K++, RMIA/LiRA, transferred low-FPR metrics, and cue-resistant
  extraction. Attack disagreement is a result, not an endpoint-selection tool.
- At least two parameter scales and, if feasible, a second architecture or
  tokenizer before a general claim.

### Failure recovery

Predeclare infrastructure failures, deterministic reruns, scientific numerical
failures, and exclusions. Never replace a scientifically failed run with a new
seed. Resume only from verified immutable checkpoints. Publish a CONSORT-like
run ledger. If an attack cannot resolve its operating point, report it as
unavailable. If token or decoy gates fail, stop before training.

## Phase 6 — Current versus proposed

| Dimension | Current | Proposed |
|---|---|---|
| Active Python components | 22 modules, about 4,700 lines | 5 cohesive components after migration |
| Model calls | One base load plus training/scoring per assignment; no LLM APIs | Same scientific model work; fewer saved checkpoints and no extra semantic LLM calls |
| Factor cells | Mandatory 16-cell factorial | Targeted 2–8-cell experiments with validated constructs |
| Context fragmentation | Item identities change across runs; many bundle transforms | Fixed candidate universe and one result registry |
| Latency/cost | Pilot used ~20 GPU-min and 5.1 GiB for 32 models | Similar per configuration; budget directed to scales/controls instead of redundant cells |
| Reliability | Strong integrity validation; weak construct validity | Preserve integrity and add token/decoy/distribution gates |
| Low-FPR | Now transferred across runs; no strong reference attack | Transferred thresholds plus shadow/reference distributions |
| Maintainability | Multiple one-off synthesis CLIs | Generic estimand table and one verifier |
| Debuggability | Excellent raw provenance; conclusions spread across docs | Keep provenance and centralize evidence-to-claim mapping |
| Generalizability | One 14M architecture, synthetic template | Construction families and model configurations are explicit generality units |
| Research value | Engineering harness plus known duplication effect | Fixed-compute causal mechanism and conditions of validity |
| Technical debt | Legacy tree, stale report, rigid factors | Smaller active tree; archived v1 reader only |

The current system is better at forensic artifact reconstruction than a minimal
research script and should remain better in that respect. Its Latin-square
rotation is also superior when the same complete block genuinely answers a
question. The redesign is not permission to discard those strengths.

## Phase 7 — Skeptical research review

The original question is not publishable as a fairness or broad heterogeneity
claim. Stronger models have not implicitly solved the empirical question, but
newer 2026 work makes cue control and realistic MIA validity a higher baseline.
The raw duplication result is established by prior work. The current novel
possibility is the causal fixed-compute decomposition and its interaction with
validated data construction—not “deduplication helps.”

The pilot measures exact-record membership signal in a synthetic fine-tuning
regime. It may partly measure artificial identifiers, templated cue structure,
and very small-model overfitting. Confounders include token length, semantic
template overlap, item regeneration across runs, one model family, one
optimizer regime, post-pilot endpoint selection, and limited general utility.

Required ablations/controls are: exact deletion versus unique replacement;
identifier-only versus genuinely unique replacement; fixed-token rarity;
cue-rich versus cue-resistant targets; target-only versus full-sequence loss;
1x/2x/4x/8x dose response; model scale; tokenizer; and shadow-attack strength.
Negative controls include permuted membership, base checkpoints, zero-exposure
candidates, and token-matched meaningless factors. An upper bound is white-box
trained-minus-base access; a lower bound is label-permuted chance performance.

Contribution assessment:

- **Engineering:** strong and preservable, but insufficient alone for a top
  research paper.
- **Research:** promising only as a fixed-compute exposure mechanism across
  constructions/scales.
- **Evaluation:** potentially strong after reference attacks and cue controls.
- **Dataset:** currently negligible; could become useful if the fixed candidate
  and replacement pools are released with construction audits.
- **Infrastructure:** strong for a reproducibility/artifact contribution, but
  should be simplified before external use.

## Phase 8 — Prioritized migration

### Tier 0 — Verify before changing

| Change/experiment | Why and expected benefit | Risk/effort | Success measure | Reversible |
|---|---|---|---|---|
| Genuine unique-replacement control | Tests whether the pilot is identifier replacement or data reallocation | Medium; 16 paired runs/config | Record/update/token equality; low near-duplicate rate; effect direction retained | Yes |
| Fixed candidate shadow pilot | Enables LiRA/RMIA and per-item stability | Medium-high | Balanced in/out counts and stronger calibrated low-FPR evaluation | Yes |
| Token-controlled factor generator | Removes entropy/length/noise confounds | Medium | Exact token balance and failed null factors near zero | Yes |
| 70M feasibility pair | Tests scale before committing | Low-medium | Fits memory; measured time/storage; sensitivity without saturation | Yes |
| Current versus simplified pipeline replay | Tests Model Capability Debt deletion | Medium | Identical raw/derived hashes or explained schema-only differences | Yes |

### Tier 1 — High value / low risk

| Change | Causal benefit | Risk/effort | Success measure | Reversible |
|---|---|---|---|---|
| Make t intervals primary and exact/design tests secondary | Removes known percentile-bootstrap undercoverage as sole interval | Low | Pilot-like coverage 93–97%; type I near 5% | Yes |
| Record token/update/record dose in every manifest | Makes mitigation confounds observable before analysis | Low | Exact automated gate in all new runs | Yes |
| Rename all residual `entropy` claims to payload-length composites | Prevents construct overclaim | Low | No causal entropy wording for v1 artifacts | Yes |
| Add run/exclusion ledger and failure taxonomy | Prevents silent replacement/exclusion | Low | Every planned seed has one terminal status | Yes |
| Archive legacy FairBench outside active package/tests | Reduces navigation and CI debt | Low-medium | StratumMIA tests/package pass independently | Yes via archive tag |

### Tier 2 — Architectural improvements

| Change | Expected benefit | Risk/effort | Success measure | Reversible |
|---|---|---|---|---|
| Replace fixed `TreatmentCell` with validated factor plug-ins | Supports focused scientifically meaningful designs | High | Reproduces v1 and passes token-controlled v2 properties | Adapter preserves old reader |
| Separate candidate, membership, model, and order seeds | Enables shadow attacks and clear variance decomposition | Medium | Seed-change metamorphic tests | Yes |
| Merge deterministic post-training modules | Fewer transforms and simpler debugging | Medium | Fault coverage retained; results identical | Yes |
| Add generic estimand registry | Replaces one-off synthesis scripts and stale prose | Medium | Every table traceable to raw hashes | Yes |

### Tier 3 — Experimental redesigns

| Experiment | Upside | Risk/effort | Success measure | Reversible |
|---|---|---|---|---|
| Construction-family x exposure x replacement | Main publishable heterogeneity result | High | Replicated mitigation effect and prespecified interaction across >=2 configs | Yes |
| Cue-resistant extraction alongside MIA | Connects score leakage to privacy-relevant disclosure | High | Predeclared extraction metric with calibrated null | Yes |
| Architecture/tokenizer replication | Establishes external validity | High | Same qualitative conclusion with config-level uncertainty | Yes |
| Real-corpus fuzzy deduplication bridge | Improves ecological relevance | Very high; licensing/privacy risk | Synthetic mechanism predicts held-out real-corpus direction | Yes; separate study |

## Final recommendation

Keep the project active, but narrow it. The pilot justifies a research program,
not a confirmatory claim. The next dollar and GPU-hour should go to unique-
replacement validity, shadow-attack compatibility, and cross-scale replication,
not to 32 more runs of the original 16-cell design.

## Selected primary literature checked for this decision

- Kandpal, Wallace, and Raffel, “Deduplicating Training Data Mitigates Privacy
  Risks in Language Models,” ICML 2022:
  <https://proceedings.mlr.press/v162/kandpal22a.html>.
- Lee et al., “Deduplicating Training Data Makes Language Models Better,” 2021:
  <https://arxiv.org/abs/2107.06499>.
- Hernandez et al., “Scaling Laws and Interpretability of Learning from
  Repeated Data,” 2022: <https://arxiv.org/abs/2205.10487>.
- Duan et al., “Do Membership Inference Attacks Work on Large Language
  Models?,” COLM 2024: <https://arxiv.org/abs/2402.07841>.
- Zarifzadeh, Liu, and Shokri, “Low-Cost High-Power Membership Inference
  Attacks,” ICML 2024: <https://proceedings.mlr.press/v235/zarifzadeh24a.html>.
- Hayes et al., “Exploring the Limits of Strong Membership Inference Attacks on
  Large Language Models,” NeurIPS 2025: <https://arxiv.org/abs/2505.18773>.
- Luo et al., “Do LLMs Really Memorize Personally Identifiable Information? A
  Cue-Controlled Memorization Framework,” ACL 2026:
  <https://aclanthology.org/2026.acl-long.1560/>.
