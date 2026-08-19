# FairBench

FairBench is a privacy-aware dataset curation audit framework. Its research
target is to measure how controlled training-data treatments affect budgeted
exact and calibrated near extraction across data strata. The current executable
engine, StratumMIA, already provides causal data construction, independent model
runs, token-score evidence, membership attacks, and run-level inference. Phase 2
now has development implementations for immutable curation bundles, exact and
near extraction, matched-negative calibration, structured reconstruction, and
fixed-compute adaptive prompting. It is not complete until these paths are
wired to real curated model runs and their positive/null controls pass.
Existing loss and MIA results remain mechanism evidence, not completed
extraction evidence.

Status: **exploratory 8x pilot complete; not publish-ready**. Sixteen independent
Pythia-14M runs establish a strong 8x exposure signal, and a 16-run paired
record/update-matched replacement arm removes it. The result is post-pilot,
synthetic, and single-model-family evidence; it does not establish realistic
deduplication, cross-model generalization, privacy certification, or fairness.

The active research direction now uses StratumMIA as the causal experiment
engine for **FairBench**, a privacy-aware dataset curation audit framework. The
[research proposal](manuscript/fairbench_privacy_aware_curation_proposal_v1.md)
and [Phase 1 design contract](docs/fairbench/phase1_research_definition_v1.md)
freeze the new question and validity requirements without authorizing
confirmatory runs. The
[extraction-testing literature integration](docs/fairbench/extraction_testing_literature_integration_2026.md)
records the source-verified endpoint hierarchy and missing capabilities.
The [Phase 2 implementation audit](docs/fairbench/phase2_validity_implementation.md)
separates completed software gates from remaining real-model validity work.
The [research and engineering roadmap](docs/fairbench/roadmap.md) defines phase
dependencies and exit gates; the
[structured research/dev log](docs/fairbench/research_dev_log.md) preserves
material decisions and evidence transitions chronologically.

## Architecture

The active system has one evidence path:

1. versioned study and model specifications;
2. randomized factorial data construction;
3. fail-closed pre-training validation;
4. tokenizer-audited independent model runs;
5. immutable raw token-score bundles;
6. deterministic membership-attack bundles;
7. assignment-level causal analysis;
8. one canonical results object and generated report.

The Phase 2 implementation extends this path with tokenizer-audited exact
matching, stochastic attack curves, held-out near-match calibration,
cue-resistant reconstruction, and adaptive-prompt interfaces. Verified curation
bundles are now enforced before runtime/model loading. A pinned, immutable
development candidate universe is checked in; an on-disk corpus index remains
optional engineering work if later universes outgrow the in-memory index.

Persistent stratum identities are opaque and fixed across rerandomization.
Treatments are assigned with randomized balanced Latin squares. Member and
matched nonmember records share structural templates, while only members enter
training. Training and scoring reuse the exact serialized string and audited
token boundary. Effective sample size is the number of independent model runs,
not the number of item observations.

## Quick start

Install the deterministic core:

```powershell
python -m pip install -e .
```

Install the exact CPU model runtime used for retained controls:

```powershell
python -m pip install -r requirements/model-runtime.lock.txt
```

Verify or reproduce the Phase 2 development candidate universe (the builder
refuses to overwrite an existing immutable output):

```powershell
python -m stratummia.candidate_universe `
  --spec studies/candidate_universe/fairbench_phase2_development_v1.json `
  --output-dir experiments/runs/fairbench_phase2/candidate_universe_rebuild
```

This step loads only the pinned Pythia-14M tokenizer. It does not load model
weights or execute a training seed.

Build and verify the exploratory factorial design:

```powershell
python -m stratummia.build_study `
  --spec studies/pilot_factorial_v1.json `
  --output-dir experiments/runs/stratummia_factorial_design_pilot_v1
```

Run one immutable model assignment and derive attacks:

```powershell
python -m stratummia.run_model `
  --study-spec studies/pilot_factorial_v1.json `
  --model-spec studies/models/tiny_gpt2_smoke_v1.json `
  --assignment-replicate 0 `
  --output-dir experiments/runs/stratummia_tiny_gpt2_smoke_v1/a_0000

python -m stratummia.run_attacks `
  --model-run-dir experiments/runs/stratummia_tiny_gpt2_smoke_v1/a_0000 `
  --checkpoint-id epoch_001 `
  --output-dir experiments/runs/stratummia_tiny_gpt2_smoke_v1/attacks_a_0000
```

The Phase 2 curation path replaces `--study-spec` with a verified immutable
bundle. The bundle is semantically revalidated before runtime import, and all
stored token IDs are checked again before model weights load:

```powershell
python -m stratummia.run_model `
  --curation-bundle experiments/runs/fairbench_phase2/curation/dev_run_0 `
  --model-spec studies/models/fairbench_phase2_development_model.json `
  --assignment-replicate 0 `
  --output-dir experiments/runs/fairbench_phase2/models/dev_run_0
```

The candidate universe and matching development model specification are checked
in. Four verified curation bundles derived from that universe are the next
data-build deliverables; none has yet been trained.

Analysis requires the exact number of verified attack bundles declared by the
study. The canonical local report is generated from one inclusion/exclusion
file:

```powershell
python -m stratummia.reporting `
  --inputs studies/report_inputs_v3.json `
  --workspace-root . `
  --output-dir experiments/runs/stratummia_canonical_report_v3
```

All run, attack, analysis, and report outputs are immutable. Failed runs publish
non-claim failure manifests rather than disappearing.

## Validation

```powershell
python -m unittest discover -s tests
```

The suite includes design validation, metamorphic treatment checks, fault
injection, randomized-assignment checks, simulated interval coverage, attack
metrics, artifact tampering, failed-run retention, and end-to-end model/tool
boundaries.

The recorded statistical calibration can be reproduced with:

```powershell
python -m stratummia.calibration --study-spec studies/pilot_factorial_v1.json
```

## Evidence and claim boundaries

- [FairBench privacy-aware curation proposal](manuscript/fairbench_privacy_aware_curation_proposal_v1.md)
- [FairBench Phase 1 research definition](docs/fairbench/phase1_research_definition_v1.md)
- [Machine-readable FairBench Phase 1 specification](studies/fairbench_curation_phase1_v1.json)
- [FairBench Phase 2 validity implementation audit](docs/fairbench/phase2_validity_implementation.md)
- [FairBench research and engineering roadmap](docs/fairbench/roadmap.md)
- [FairBench structured research/development log](docs/fairbench/research_dev_log.md)
- [Phase 2 development candidate-universe data card](docs/fairbench/candidate_universe_development_v1.md)
- [Immutable Phase 2 development candidate universe](studies/candidate_universes/fairbench_phase2_development_v1/candidate_universe_manifest.json)
- [Phase 2 development extraction protocol](studies/protocols/fairbench_extraction_phase2_development_v1.json)
- [Extraction-testing literature integration](docs/fairbench/extraction_testing_literature_integration_2026.md)
- [Machine-readable literature evidence registry](studies/literature_evidence_registry_v1.json)
- [Phase 1 design](docs/stratummia/phase1_design_foundation.md)
- [Phase 2 inference](docs/stratummia/phase2_statistical_foundation.md)
- [Phase 3 raw model evidence](docs/stratummia/phase3_model_evidence_foundation.md)
- [Phase 4 controls and power](docs/stratummia/phase4_controls_power_and_preregistration.md)
- [First-principles reassessment](docs/stratummia/first_principles_reassessment_2026.md)
- [Independent pilot results and decision](docs/stratummia/phase6_pilot_results_and_decision.md)
- [Next protocol draft](studies/protocols/fixed_compute_exposure_replication_draft_v1.md)
- [Pilot evidence registry](studies/evidence_registry_v4.json)
- [Compute and storage budget](studies/compute_budgets/fixed_compute_replication_v1.md)
- [Frozen pre-confirmatory research question](studies/research_questions/fixed_compute_exposure_v1.json)
- [Unsupported claims](docs/stratummia/unsupported_claims_register_v4.md)
- [Academic research report](manuscript/stratummia_research_report.md)
- [Canonical report inputs](studies/report_inputs_v3.json)

Raw model weights and token artifacts live under ignored `experiments/runs/`
directories. Their manifests and the canonical results object contain SHA-256
provenance. Passing validation proves implementation consistency and artifact
integrity; it does not prove construct validity or privacy safety.

## Legacy archive

FairBench v1's seven-module suite, GUI, synthetic anchors, and parallel reporting
machinery are isolated under [`legacy/fairbench_v1`](legacy/fairbench_v1/README.md)
for historical auditability. Legacy packages, tests, configs, reports, and local
raw runs are outside the active installation and test path. New research work
must not be added to the legacy tree.
