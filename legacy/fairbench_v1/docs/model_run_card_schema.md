# FairBench Model Run Card Schema

Model-run cards expose one executed model run without turning it into a
cross-module score. The implemented schema is `fairbench.model_run_card.v1`.

Required surfaces include:

- run, module, module-version, problem-set, and item-schema identity;
- explicit run type (`model_evaluation`, `model_evaluation_smoke`,
  `synthetic_anchor_validation`, or
  `model_response_generation_pending_annotation`);
- model name, pinned revision, backend, checkpoint, and device;
- dataset/training seeds, runtime environment, Git commit, and code state;
- artifact-integrity status and checked-artifact count;
- run-local metrics and group summaries;
- module claim boundaries, unsupported claims, and warnings;
- source `fairbench.run_manifest.v1` path.

The report aggregator writes JSON and Markdown cards under
`reports/model-runs/`. A card may have verified artifact integrity while also
reporting `code_state=dirty`; these are separate facts.

Synthetic anchor runs may share this execution-card format for provenance, but
their `run_type` prevents them from being interpreted as model evaluations.
Likewise, response-generation cards expose real model execution and structural
diagnostics while keeping behavior metrics null until annotation passes.
