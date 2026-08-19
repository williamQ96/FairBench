# Experiment Config Manifest

FairBench keeps paper-facing experiment configs auditable separately from run
outputs. The experiment config manifest records SHA-256 hashes and key metadata
for every config referenced by the current reproduction path, and it links
paper-facing model-run cards back to the exact source config hash recorded in
their run manifests.

Run:

```powershell
python -m fairbench.experiment_config_manifest --repo-root . --reports-dir reports --output-dir reports/configs
```

Verify:

```powershell
python -m fairbench.experiment_config_manifest --verify reports/configs/experiment_config_manifest.json
```

The command writes:

- `reports/configs/experiment_config_manifest.json`;
- `reports/configs/experiment_config_manifest.md`.

The manifest is a config-integrity check, not a rerun of the experiments. A
passing verification means the listed config files still match their recorded
hashes and the source configs recorded in paper-facing model-run cards still
match current files. It does not prove that new model outputs were regenerated.

## Claim Boundary

- Config hashes and source-run config links are auditable.
- Synthetic-only module and claim boundaries still apply.
- Experiment outputs are verified by run manifests and paper artifact
  manifests, not by this config manifest alone.
