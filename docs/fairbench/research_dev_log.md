# FairBench structured research and development log

## Log contract

**Schema:** `fairbench.research_dev_log.v1`

**Mode:** append-only chronological research record

**Current research status:** exploratory development; no confirmatory runs
authorized

This log records decisions that change the scientific interpretation,
implementation boundary, evidence state, or next authorized work. Routine
formatting changes do not require entries. Existing entries are not silently
rewritten when conclusions change; add a correction entry that names the entry
it supersedes.

Every entry uses these fields:

- `Entry ID` — stable date and sequence identifier;
- `Stage` — research phase or engineering boundary;
- `Type` — decision, implementation, evidence, failure, correction, or gate;
- `Question` — issue being resolved;
- `Decision / action` — what changed;
- `Evidence` — code, documents, artifacts, or tests supporting the entry;
- `Result` — observed outcome, including null or failure;
- `Claim impact` — what may and may not now be said;
- `Open risks` — unresolved validity or engineering concerns;
- `Next authorized work` — scoped action permitted by this entry;
- `Git context` — branch/baseline or commit associated with the work.

## Entries

### RDL-2026-08-18-01 — Active-project and legacy separation

- **Stage:** Phase 1 / repository migration
- **Type:** decision + implementation
- **Question:** Which parts of the previous FairBench repository remain on the
  active scientific path?
- **Decision / action:** Reframed active FairBench as a privacy-aware
  dataset-curation audit using StratumMIA as its causal engine. Moved the prior
  seven-module framework, GUI, parallel reporting system, and associated tests
  under `legacy/fairbench_v1`.
- **Evidence:** Active/legacy README files; package discovery configuration;
  legacy-separation regression test.
- **Result:** Legacy code remains auditable but is excluded from the active
  installation, tests, and paper claim.
- **Claim impact:** The project no longer presents refusal, calibration, GUI,
  and unrelated modules as part of the new curation paper.
- **Open risks:** Older documents can still be misread if cited without the
  legacy qualifier.
- **Next authorized work:** Complete the new research definition and migration
  plan without deleting historical artifacts.
- **Git context:** branch `codex/fairbench-curation-separation`; commit
  `7993e4e`.

### RDL-2026-08-18-02 — Extraction endpoints promoted over proxy outcomes

- **Stage:** Phase 1 literature amendment
- **Type:** evidence + decision
- **Question:** Should matched loss or membership inference remain the primary
  privacy outcome?
- **Decision / action:** Integrated the peer-reviewed extraction-testing review
  into the proposal and Phase 1 contract. Made budgeted exact extraction and
  held-out-negative-calibrated near extraction the candidate paper endpoints.
  Retained loss, token scores, canary exposure, and MIA as mechanism or
  development-proxy evidence.
- **Evidence:** `docs/fairbench/extraction_testing_literature_integration_2026.md`,
  `studies/literature_evidence_registry_v1.json`, and proposal v1.1.
- **Result:** The endpoint hierarchy and matched-control requirements are
  explicit before new model experiments.
- **Claim impact:** Existing Pythia-14M results motivate the study but do not
  establish extraction reduction or privacy certification.
- **Open risks:** Attack budget, checkpoint, near operating point, and
  free-form semantic annotation remain unfrozen.
- **Next authorized work:** Implement and validate the extraction and curation
  contracts without running confirmation.
- **Git context:** commit `2b6a54b`.

### RDL-2026-08-18-03 — Phase 2 validity foundation

- **Stage:** Phase 2 / artifact and endpoint validity
- **Type:** implementation + gate
- **Question:** Can FairBench fail closed on curation identity, fixed-compute
  budgets, exact/near extraction, matched controls, and artifact integrity?
- **Decision / action:** Added strict curation and extraction schemas, immutable
  bundles, uniqueness and contamination validators, tokenizer-ID exact matching,
  held-out near calibration, structured reconstruction, counterfactual targets,
  adaptive prompt budgets, and deterministic bundle recomputation.
- **Evidence:** `src/stratummia/curation.py`,
  `src/stratummia/extraction.py`,
  `studies/protocols/fairbench_extraction_phase2_development_v1.json`, and
  Phase 2 unit/fault-injection tests.
- **Result:** Development fixtures recover explicit canary and repeated-record
  positives, preserve matched nulls, reject unsupported FPR calibration, and
  detect bundle tampering. The active suite passed 77 tests at the milestone.
- **Claim impact:** FairBench can represent and test the intended contracts. No
  empirical model extraction or curation-effect claim is supported.
- **Open risks:** No real three-family candidate universe, production embedding
  evidence, general utility corpus, generation adapter, or real-model control
  result exists.
- **Next authorized work:** Enforce a verified curated dataset at the model
  execution boundary.
- **Git context:** based on `2b6a54b`; included in the Phase 2 milestone commit
  that also records the next entry.

### RDL-2026-08-19-01 — Verified curation-to-model boundary

- **Stage:** Phase 2 / model execution boundary
- **Type:** implementation + gate
- **Question:** Does the model runner actually consume the validated curated
  sequence, or merely record a curation manifest while rebuilding old data?
- **Decision / action:** Added a strict semantic curation-bundle reader and a
  curation execution adapter. `run_model` now accepts exactly one of a legacy
  study spec or a curation bundle. It verifies the bundle before runtime import,
  verifies tokenizer IDs and target boundaries before model-weight loading,
  forbids model-side data rewrites, materializes exposure once, checks all three
  training budgets, and hash-links the source manifest in the model-run output.
- **Evidence:** `src/stratummia/run_model.py`, semantic bundle loading in
  `src/stratummia/curation.py`, manifest-link tests, tokenizer/budget drift tests,
  and the Phase 2 implementation audit.
- **Result:** Invalid/tampered curation stops before runtime or model loading;
  tokenizer revision, extra epoch, effective-batch drift, and repeat-cap
  mitigation fail closed. The legacy execution path remains readable. The full
  active suite passed 80 tests. No real model or seed was run.
- **Claim impact:** The fixed-compute intervention now has an enforceable
  execution boundary. This is implementation evidence, not evidence that unique
  replacement changes extraction or preserves utility.
- **Open risks:** Candidate construction is still synthetic fixture-only;
  tokenizer/model selection, production embeddings, all four real arms,
  generation evidence, and real sensitivity/null controls remain.
- **Next authorized work:** Build and freeze the real development candidate
  universe, membership/calibration matrix, and pinned tokenizer/model contract.
- **Git context:** branch `codex/fairbench-curation-separation`; baseline
  `2b6a54b`; finalized in the repository commit containing this log entry.
