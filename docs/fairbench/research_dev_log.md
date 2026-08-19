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
- **Git context:** implementation milestone commit `869e028` (based on
  `2b6a54b`).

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
- **Git context:** branch `codex/fairbench-curation-separation`; implementation,
  roadmap, and initial log commit `869e028`.

### RDL-2026-08-19-02 — Frozen development candidate universe

- **Stage:** Phase 2 / real development data contracts
- **Type:** implementation + failure correction + gate
- **Question:** Can FairBench freeze a concrete three-family candidate,
  membership, calibration, utility, and replacement universe before any model
  is trained, with enough negative support and without target leakage caused by
  its own templates?
- **Decision / action:** Pinned the Pythia-14M tokenizer and development model
  contract to revision `cf967c0a9a04383db6f7b1108d86b2962634b4ac`.
  Added a deterministic tokenizer-aware builder, strict semantic bundle reader,
  immutable writer, balanced four-arm membership matrix, 300 held-out
  calibration nonmembers, independent utility/replacement reservations, and
  canary, repeated-record, and counterfactual reservations. Initial audit found
  that repeated `context` padding created low-entropy shared target spans; the
  artifact was discarded and rebuilt with record-specific deterministic filler
  plus explicit low-entropy, prompt-target cue-overlap, sequence-length, and
  cross-record 25/50/100-token collision gates.
- **Evidence:** `src/stratummia/candidate_universe.py`;
  `studies/candidate_universe/fairbench_phase2_development_v1.json`;
  `studies/candidate_universes/fairbench_phase2_development_v1/`;
  `docs/fairbench/candidate_universe_development_v1.md`; candidate-universe
  unit and fault-injection tests; strict reload using the pinned real tokenizer.
- **Result:** The immutable development bundle contains 72 evaluation
  candidates in 36 matched pairs, 1,152 membership assignments, 300 calibration
  nonmembers, 96 utility reservations, and 384 replacement-pool records. All
  ten semantic gates pass, including zero shared exact target spans at 25, 50,
  and 100 tokenizer IDs. The full active suite passes 88 tests. Construction
  loaded a tokenizer only; no model weights or model seed were executed.
- **Claim impact:** FairBench now has a concrete, balanced, tokenizer-audited
  development universe suitable as the immutable parent of Phase 2.5 curation
  arms. It remains synthetic exploratory infrastructure and supports no claim
  about memorization, extraction, privacy gaps, curation effects, or utility.
- **Open risks:** The checked artifact records `source_dirty=true`; replacement
  pools have not passed a production embedding gate; utility records are
  reservations without a non-inferiority margin; no curation arm has been
  trained; real positive/null recovery and generation accounting remain absent.
- **Next authorized work:** Materialize all four development curation arms from
  this exact universe, starting with the repeated versus unique-replacement
  end-to-end path; execute and pin real embedding evidence; freeze retained,
  removed, introduced, duplicate-cluster, and budget ledgers. Do not run
  confirmation.
- **Git context:** branch `codex/fairbench-curation-separation`; implementation,
  bundle, proposal, and roadmap milestone commit
  `5462a21b440af149e6c2fdcbb51e635daee3e72a`.
