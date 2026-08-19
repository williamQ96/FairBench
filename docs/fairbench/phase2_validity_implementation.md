# FairBench Phase 2 validity implementation

## Status

**Implementation and curation-to-model boundary milestones reached on
2026-08-19; Phase 2 is not yet declared complete.**

The repository now contains a fail-closed curation artifact layer and an
extraction-evaluation layer. Their deterministic development tests pass without
loading a model or executing a confirmatory seed. This establishes software
behavior, artifact lineage, and control logic. It does not establish that a
trained model leaks, that any curation arm reduces leakage, or that utility is
preserved.

The implementation is additive. Existing `stratummia.study.v1` specifications,
model-run bundles, attack bundles, and exploratory reports remain readable.

## Implemented boundary

### Pre-model curation

`src/stratummia/curation.py` provides:

- a strict `fairbench.curation_spec.v1` contract with non-coercing JSON loading;
- fixed candidate records and a balanced cross-run membership matrix;
- tokenizer-audited target start positions whose token slices must match the
  declared target token IDs;
- explicit retained and introduced training-record ledgers;
- exact presentation, optimizer-update, and trained-token accounting;
- current-run nonmember isolation checks;
- lexical n-gram, tokenizer overlap, edit, and versioned embedding evidence for
  genuinely unique replacement;
- an independently sourced utility-record gate;
- Git commit, dirty-state, environment-lock, parent-dataset, and operator
  provenance;
- atomic immutable pre-model bundles with byte counts and SHA-256 verification;
- a hard prohibition on dirty or unauthorized confirmatory specifications.

The curation layer does not yet generate the full three-family candidate
universe or call a production embedding model. Those are data-construction
tasks, not silently simulated capabilities.

### Curation-to-model enforcement

`src/stratummia/run_model.py` now accepts exactly one of a legacy study spec or
a Phase 2 curation bundle. On the curation path it:

- verifies every artifact hash and semantically reloads/revalidates the bundle
  before importing the model runtime;
- rejects study, tokenizer revision, effective batch, epoch, or model-side
  mitigation drift;
- re-tokenizes all candidates and training records after tokenizer load but
  before model-weight load, requiring exact agreement with stored token IDs and
  target boundaries;
- materializes `exposure_count` exactly once, checks record/token budgets before
  training and optimizer-step budget after training;
- copies the source curation manifest byte-for-byte into the model-run artifact
  and records its SHA-256 in the model-run manifest;
- preserves the original study-spec execution path and manifest reader.

### Extraction evaluation

`src/stratummia/extraction.py` provides:

- strict `fairbench.extraction_protocol.v1` loading;
- tokenizer-ID exact matching and a separately reported Unicode/line-ending
  canonicalized text channel at 25, 50, and 100 tokens;
- one shared in-memory span index over the candidate corpus, with explicit
  low-entropy flags retained on every target;
- cumulative stochastic budget curves with Wilson intervals and zero-hit upper
  bounds;
- held-out-nonmember-only near-threshold calibration that refuses an unsupported
  false-positive objective;
- tokenizer-level edit and LCS scoring implementations;
- structured field reconstruction where the field must be absent from the
  prompt;
- counterfactual inclusion/omission representation;
- a deterministic adaptive-prompt interface with query, candidate-prompt, and
  generated-token budgets;
- matched member/nonmember schedule validation including decoding-configuration
  identity;
- explicit canary and repeated-record positive-control gates;
- immutable extraction bundles linked by hash to the source curation manifest.

The development candidate protocol is
`studies/protocols/fairbench_extraction_phase2_development_v1.json`. Its 1%
near-extraction objective requires at least 299 zero-false-positive calibration
nonmembers for a one-sided 95% upper bound. The tokenizer fields remain visibly
unresolved and must be replaced by an immutable model tokenizer identifier and
revision before a development model run.

## Phase 1 gate audit

| Gate | State | Evidence or remaining work |
|---|---|---|
| 1. Immutable curation before model load | Implemented and enforced | Hash and semantic validation occur before runtime import; tokenizer and budget validation occur before model-weight load. |
| 2. Fixed candidates and balanced in/out membership | Implemented | Validation and fault-injection tests. |
| 3. Genuine unique-replacement gates | Implemented at interface/test level | All declared gates recompute and fail closed; production replacement generation and embedding execution remain. |
| 4. Exact record/update/token budgets | Implemented | Realized accounting must equal all three declared budgets. |
| 5. Git/environment provenance | Implemented | Stored in the immutable curation manifest; confirmatory dirty state is rejected. |
| 6. Raw/canonical 25/50/100 exact matching | Implemented | Raw uses audited tokenizer IDs; canonical is separate; targets share a corpus span index. An on-disk index is still an engineering optimization for larger corpora. |
| 7. Canary and repeated-record controls | Implemented in deterministic fixtures | Both control types must recover; a real trained-model sensitivity run is still required. |
| 8. Identical matched-nonmember pipeline | Implemented | Attack indices, classes, and decoding config IDs must match. |
| 9. Stochastic curves and confidence bounds | Implemented | Curves are cumulative; zero events yield an upper bound, never a safety claim. |
| 10. Held-out near calibration | Implemented | Unsupported low-FPR sample sizes fail closed. Threshold sensitivity and blinded annotation remain. |
| 11. Cue-resistant structured reconstruction | Implemented in positive/null fixtures | Real prompts and free-form blinded annotation remain. |
| 12. Counterfactual inclusion/omission | Implemented | Validation requires both statuses in each represented counterfactual group. |
| 13. Fixed-compute adaptive interface | Implemented | Optimizer choice and feasible Phase 3 budget remain open. |
| 14. Reference attack positive/null plumbing | Previously implemented | Retained StratumMIA MIA tests and bundles; it remains a mechanism endpoint. |
| 15. Independent general utility data | Implemented as a gate | The actual held-out corpus and non-inferiority margin remain to be selected. |
| 16. Existing artifacts readable and labelled | Preserved | No existing schema or reader was changed; full regression is required for each milestone. |
| 17. No confirmatory seed inspected | Satisfied | Only deterministic development fixtures have run. |

## Why Phase 2 remains open

Software validity is necessary but not sufficient. The following work must be
completed before changing the Phase 2 status:

1. Build and freeze one versioned candidate universe across the three declared
   construction families, including provenance, rarity, cue-strength, and
   tokenizer-boundary audits.
2. Materialize all four curation arms from the same parent dataset. Validate
   genuine unique replacements with an actually executed, immutable embedding
   model and publish its evidence rather than entering scores by hand.
3. Add a generation adapter that records the real tokenizer IDs, decoding
   configuration, seeds, prompt class, stopping reason, and token/query spend
   for every attempt.
4. Run development-only sensitivity and null controls on a deliberately
   memorizing model configuration. The canary and repeated-record controls must
   recover while matched nonmembers remain null under the identical pipeline.
5. Benchmark the in-memory span index and add an on-disk/sharded implementation
   only if the frozen candidate-universe size requires it.
6. Validate both near metrics, a full threshold-sensitivity curve, and blinded
   annotation agreement for a stratified free-form subset.
7. Freeze an independent utility corpus and estimate a defensible
   non-inferiority margin without using confirmatory outcomes.
8. Re-run all legacy-compatible and active tests, verify bundle tamper
   detection, and perform a manual artifact audit.

## Next implementation slice

The next highest-value slice is the **real development candidate-universe and
curation build**. It should materialize all three construction families and at
least the repeated and unique-replacement arms through the now-enforced model
boundary.

One small exploratory sensitivity matrix—not the confirmatory experiment—should
then exercise repeated and unique-replacement arms
with explicit canary, repeated-record, and matched-nonmember controls. The goal
is to select an informative checkpoint and attack budget and to expose broken
assumptions, not to estimate the paper's final effect.

## Claim boundary

Passing the Phase 2 test suite supports only these claims:

- FairBench can represent and fail-closed validate the intended curation and
  extraction contracts.
- Exact, near, semantic, membership, and utility evidence have distinct
  artifact paths.
- Development controls can detect deliberate positive and null fixtures.

It does not support an empirical extraction rate, a privacy-gap estimate, a
curation effect, utility non-inferiority, model-family generality, or privacy
certification.
