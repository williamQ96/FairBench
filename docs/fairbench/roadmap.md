# FairBench research and engineering roadmap

## Status

**Roadmap revision:** 2026-08-19

**Active phase:** Phase 2 validity implementation

**Current milestone:** real development candidate universe complete; four-arm
curation materialization and production uniqueness evidence are next

**Confirmatory runs authorized:** no

This roadmap is a decision and dependency document, not a promise that every
listed experiment will be run. Work advances only when the exit gates for the
preceding milestone pass. Scientific failures are retained as results rather
than repaired by selecting new seeds or favorable endpoints.

## Research objective

FairBench asks:

> At fixed training-record, optimizer-update, and token budgets, how does
> reallocating repeated exact-record exposure to genuinely unique matched data
> change budgeted exact extraction, calibrated near extraction, and their
> distribution across predeclared data strata without degrading held-out
> utility?

The intended first paper is a causal curation study, not a general privacy
certification framework. Exact and calibrated near extraction are candidate
paper-level privacy endpoints. Loss, token scores, canary exposure, and MIA are
mechanism or development-proxy evidence.

## Status legend

| State | Meaning |
|---|---|
| `complete` | Deliverable exists, tests pass, and its claim boundary is documented. |
| `active` | Authorized development work currently has the highest priority. |
| `blocked` | A named prerequisite is absent; this is not permission to bypass it. |
| `planned` | Scoped work whose inputs and exit gate are known. |
| `conditional` | Run only if an earlier feasibility or scientific decision gate passes. |
| `retired` | Preserved for auditability but outside the active research path. |

## Phase map

| Phase | State | Purpose | Exit condition |
|---|---|---|---|
| Phase 1 — research definition | `complete` | Freeze the problem, threat model, curation arms, strata, endpoint hierarchy, provenance, and claim limits. | Phase 1 contract and machine-readable specification remain internally consistent and confirmation remains unauthorized. |
| Phase 2 — validity implementation | `active` | Make every causal intervention and extraction endpoint fail-closed and auditable before a real study. | All Phase 1 Section 13 gates pass on real development artifacts and positive/null controls, without inspecting a confirmatory seed. |
| Phase 3 — feasibility | `blocked` | Select an informative checkpoint, attack budget, calibration size, model scope, and approximate compute requirement. | Positive controls are sensitive, nulls are interpretable, endpoints are nonsaturated, and a prospective confirmatory design is affordable. |
| Phase 4 — preregistration and confirmation | `blocked` | Freeze and execute the final paired independent-run design. | Externally timestamped plan, clean code/data provenance, complete planned run set, and canonical analysis/report artifacts. |
| Phase 5 — paper and release audit | `conditional` | Produce the paper claim, limitations, reproducibility package, and artifact audit. | Every sentence-level claim maps to verified evidence and unsupported claims remain explicitly excluded. |

## Phase 2 milestone plan

### P2.1 — Research contracts and endpoint separation

**State:** `complete`

**Evidence:** Phase 1 contract, proposal v1.1, literature integration, and
machine-readable Phase 1 specification.

Completed outcomes:

- FairBench is a privacy-aware dataset-curation audit, not the legacy
  seven-module benchmark.
- Four curation arms and three construction-family strata are distinguished.
- Exact, near, semantic, membership, mechanism, heterogeneity, and utility
  outcomes have separate meanings.
- No current loss or MIA result is labelled extraction evidence.

### P2.2 — Curation and extraction validity foundation

**State:** `complete`

**Evidence:** `src/stratummia/curation.py`,
`src/stratummia/extraction.py`, and `tests/test_fairbench_phase2.py`.

Completed outcomes:

- strict curation and extraction protocol loaders;
- immutable pre-model curation and extraction bundles;
- fixed candidates, balanced membership, nonmember isolation, and exact
  record/update/token budget gates;
- unique-replacement lexical, token, edit, and versioned embedding evidence;
- shared exact-match span index with raw tokenizer-ID and separate canonical
  channels at 25/50/100 tokens;
- stochastic recovery curves, confidence intervals, and zero-hit upper bounds;
- held-out-negative near calibration, structured reconstruction,
  counterfactual representation, and fixed-compute adaptive prompting;
- canary/repeated-record positive and matched-null fixtures;
- deterministic recomputation before evidence bundles can be published.

### P2.3 — Curation-to-model enforcement

**State:** `complete`

**Evidence:** `src/stratummia/run_model.py` and Phase 2 fault-injection tests.

Completed outcomes:

- `run_model` accepts exactly one of a legacy study spec or a verified curation
  bundle;
- bundle hashes and semantics are checked before runtime import;
- tokenizer IDs, target boundaries, and training token IDs are checked before
  model-weight loading;
- model-side epochs, batch configuration, or mitigation cannot silently change
  a curated intervention;
- realized training records, trained tokens, and optimizer steps are checked;
- each model-run manifest hash-links a byte-identical source curation manifest;
- the existing `stratummia.study.v1` execution path remains supported.

### P2.4 — Real development candidate universe

**State:** `complete`

**Evidence:** `src/stratummia/candidate_universe.py`, the pinned specification
under `studies/candidate_universe/`, and the immutable bundle under
`studies/candidate_universes/fairbench_phase2_development_v1/`.

Deliverables:

1. Freeze a tokenizer and immutable revision for the first development model.
2. Build one versioned candidate universe containing:
   - `token_controlled_random_secret`;
   - `structured_synthetic_pii`;
   - `cue_resistant_naturalistic`.
3. Give every candidate opaque IDs, provenance, serialized text, audited target
   boundaries, source regime, rarity bin, cue strength, and matched-group ID.
4. Prebuild balanced in/out assignments across the planned development runs.
5. Reserve disjoint calibration nonmembers and counterfactual inclusion/omission
   pairs.
6. Include explicit canary and repeated-record sensitivity controls without
   using real-person PII.

Exit gates:

- all candidates round-trip under the frozen tokenizer;
- every target is a non-initial tokenizer-aligned causal suffix;
- candidates are fixed across model runs;
- each candidate is equally often in and out within the declared matrix;
- calibration, evaluation, utility, and replacement-generation sources are
  disjoint where required;
- no model is loaded during candidate construction.

Observed development artifact:

- Pythia-14M tokenizer pinned to immutable revision
  `cf967c0a9a04383db6f7b1108d86b2962634b4ac`;
- 72 evaluation candidates in 36 matched pairs across the three families;
- 300 held-out calibration nonmembers, sufficient to test the candidate 1%
  zero-false-positive calibration objective;
- 1,152 balanced membership rows across four arms and four paired run indices;
- 96 disjoint utility reservations and 384 disjoint replacement-pool records;
- zero cross-record exact target-span collisions at 25, 50, or 100 tokenizer
  IDs, plus prompt-target cue-overlap, low-entropy, sequence-length, boundary,
  round-trip, and tamper gates;
- tokenizer loaded, model weights not loaded, and no model seed executed.

The checked-in bundle is explicitly exploratory and records a dirty source
tree because it was constructed as part of this implementation milestone. It
is a development input, not confirmatory evidence.

### P2.5 — Four curation arms and real uniqueness evidence

**State:** `active`

Deliverables:

- materialize `repeated`, `deletion_only`, `identifier_replacement`, and
  `unique_replacement` from the same immutable parent dataset;
- execute a pinned embedding model for replacement validation rather than
  entering similarity values manually;
- publish retained, removed, and introduced ledgers plus duplicate clusters;
- freeze an independent general utility corpus;
- demonstrate exact record/update/token matching for every causal contrast that
  claims fixed compute.

Exit gates:

- every bundle passes the curation validator and tamper check;
- unique replacements pass every prospective threshold;
- failure to find enough valid replacements triggers redesign, not threshold
  relaxation after seeing model outcomes;
- general utility data do not reuse candidate templates or provenance.

### P2.6 — Real generation and extraction adapter

**State:** `blocked` by P2.5 and a verified development model run

Deliverables:

- record prompts, attack class, decoding configuration ID, sampling seed,
  stopping reason, generated text, generated token IDs, and exact query/token
  spend;
- run the identical adapter for members and matched nonmembers;
- support discoverable greedy, discoverable stochastic, structured targeted,
  untargeted natural-prefix, and bounded adaptive interfaces without pooling
  their rates;
- emit immutable extraction bundles linked to the source model and curation
  manifests;
- validate both token-edit and LCS near metrics and produce a threshold
  sensitivity artifact;
- define blinded annotation material for the free-form semantic subset.

Exit gates:

- deterministic replays reproduce greedy results and seeded stochastic
  schedules;
- generated-token accounting agrees with the frozen tokenizer;
- matched pipelines fail closed on prompt-class, schedule, or decoder drift;
- positive controls recover and matched null controls remain interpretable;
- zero observed extraction is reported with a bound, never as zero risk.

### P2.7 — Development sensitivity matrix and Phase 2 audit

**State:** `blocked` by P2.5 and P2.6

Authorized scope:

- exploratory/development runs only;
- smallest matrix sufficient to validate sensitivity, nonsaturation, artifact
  flow, and rough compute;
- no final endpoint, seed set, or checkpoint selected using confirmatory data.

Required decisions:

- informative checkpoint range;
- feasible target-attempt budgets from the candidate set `{1, 20, 100, 1000}`;
- feasibility of the proposed untargeted prompt budget;
- near-calibration sample size and supportable FPR;
- whether one larger or second-family model is required for the intended claim;
- whether general utility supports a defensible non-inferiority margin.

Phase 2 exits only after a manual gate audit records pass/fail evidence for all
seventeen Phase 1 completion gates.

## Phase 3 feasibility plan

**State:** `blocked`; do not execute until Phase 2 exits.

The feasibility study is not a small confirmatory study. It exists to expose
broken assumptions and choose a prospective design. Its minimum outputs are:

- per-control recovery and null behavior by checkpoint and attack budget;
- exact/near event prevalence without pooling independent and item units;
- calibration support and false-positive resolution;
- runtime, storage, and generation-query cost;
- run-level variance for paired curation contrasts;
- utility variance on the independent corpus;
- a written go, narrow, redesign, or stop decision.

No feasibility result may be promoted to confirmatory evidence. If all
extraction endpoints are uninformative, the project narrows to a validated
evaluation/proxy paper or redesigns prospectively rather than substituting MIA
for recovery.

## Phase 4 preregistration and confirmation

**State:** `blocked` by a successful Phase 3 decision.

Before any confirmatory model loads, freeze:

- primary curation contrast, attack class, span length, checkpoint, and budget;
- smallest effect of interest and utility non-inferiority margin;
- model configurations and independent paired run count;
- candidate, membership, calibration, and utility dataset hashes;
- curation and extraction protocol hashes;
- all seeds or a verifiable seed-generation rule;
- inclusion/exclusion and infrastructure-rerun policy;
- run-level paired analysis, sign-flip sensitivity, interaction model, and Holm
  family;
- canonical report inputs and unsupported-claims register.

Confirmation stops before model loading if the repository is dirty, a source
bundle fails verification, or any budget/tokenizer/provenance gate fails.

## Immediate execution queue

| Priority | State | Work item | Output | Depends on |
|---|---|---|---|---|
| 1 | `complete` | Candidate-universe schema completion and deterministic builder | Versioned development candidate bundle | P2.3 |
| 2 | `complete` | Frozen development tokenizer/model specification | Pinned model spec and environment lock | Compute/runtime availability |
| 3 | `complete` | Balanced membership and calibration split generator | Audited assignment matrix | Candidate universe |
| 4 | `active` | Repeated and unique-replacement bundle builders | Two verified development curation bundles | Candidate universe, embedding validator |
| 5 | `planned` | General utility corpus freeze | Independent utility bundle and proposed margin workflow | Source/provenance review |
| 6 | `blocked` | Generation adapter | Immutable attempt and extraction bundles | Development model run |
| 7 | `blocked` | Small sensitivity/null matrix | Phase 2 exit evidence | All preceding Phase 2 artifacts |

Deletion-only and identifier-replacement arms must exist before Phase 2 exits,
but repeated versus unique replacement is the first end-to-end development path
because it exercises the intended primary contrast.

## Project controls

- Record each material decision, implementation milestone, scientific failure,
  and gate transition in `docs/fairbench/research_dev_log.md`.
- Append corrections; do not silently rewrite prior decisions.
- Keep raw model/generation artifacts under ignored `experiments/runs/` paths;
  publish their hashes and manifests through the evidence registry.
- Update this roadmap only when dependencies, scope, or exit gates change.
- Update the proposal only when the intended research claim changes.
- Do not mark a phase complete merely because its code paths exist; real
  development artifacts and controls must satisfy the phase exit criteria.
