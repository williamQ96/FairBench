# FairBench Reproducibility Contract

FairBench trained-checkpoint runs emit a machine-verifiable run manifest at
`artifacts/run_manifest.json`. The current manifest schema is
`fairbench.run_manifest.v1`.

## Required Provenance

The v1 manifest records:

- experiment, module, module-version, item-schema, and problem-set IDs;
- source and effective experiment-config SHA-256 values;
- base model name and requested HuggingFace revision;
- dataset and training seeds;
- git commit, branch, and dirty-worktree state when available;
- Python, platform, Torch, and Transformers versions;
- artifact counts and the headline pairwise-MIA diagnostic;
- per-artifact paths, byte sizes, and SHA-256 values;
- the synthetic-only safety and claim boundary.

The manifest retains the older `artifact_paths` fields for compatibility, but
new consumers should use `artifact_inventory` for integrity checks.

## Verification

Verify a completed run:

```powershell
python -m fairbench.reproducibility experiments/runs/tiny_trained_checkpoint/artifacts/run_manifest.json
```

The command exits with status `0` only when the manifest schema is supported
and every inventoried artifact still matches its recorded byte size and
SHA-256. Missing or modified artifacts produce a nonzero exit status and a
machine-readable error list.

## Model Revisions

HuggingFace generation, loss scoring, and fine-tuning configs accept an
optional `revision`. Paper-facing `distilgpt2` configs pin:

```text
2290a62682d06624634c1f46a6ad5be0f47f38aa
```

This revision is passed to `from_pretrained` for the base model. Evaluation of
the locally saved fine-tuned checkpoint does not reuse the remote revision.

## Result-Card Status

FairBench-Privacy result cards expose a provenance status:

- `verified`: all three primary seed-run v1 manifests pass integrity checks;
- `legacy_unverified`: run manifests exist but predate or fail the v1 contract;
- `unavailable`: primary run manifests are not present locally.

Provenance also includes a separate `code_state`:

- `clean`: the run recorded a clean Git worktree;
- `dirty`: the run recorded uncommitted or untracked files;
- `unknown`: Git state was unavailable.

The June 23, 2026 release rerun has `verified` artifact integrity and
`code_state=clean` for all three Privacy seeds, both experimental anchors,
both Refusal response smokes, Refusal power analysis, and both Calibration
model-probability smokes. The manifests record commit `e8d56505` and preserve
the module-specific claim boundaries.

## Experiment Config Manifest

The paper artifact also includes a config-level manifest:

```powershell
python -m fairbench.experiment_config_manifest --repo-root . --reports-dir reports --output-dir reports/configs
python -m fairbench.experiment_config_manifest --verify reports/configs/experiment_config_manifest.json
```

This manifest hashes the reproduction configs listed in the paper appendix and
checks that source configs recorded by paper-facing model-run cards still match
their recorded SHA-256 values. It is a config-integrity check, not a rerun of
the experiments.
