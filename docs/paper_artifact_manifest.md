# Paper Artifact Manifest

The paper artifact manifest records SHA-256 hashes and byte sizes for the
paper-facing FairBench documentation and report bundle. It covers docs,
generated tables, figures, result cards, model-run cards, diagnostic panels,
experiment-config manifests, and the claim evidence ledger.

Run:

```powershell
python -m fairbench.paper_artifact_manifest --repo-root . --reports-dir reports --output-dir reports/artifacts
```

Verify:

```powershell
python -m fairbench.paper_artifact_manifest --verify reports/artifacts/paper_artifact_manifest.json
```

The command writes:

- `reports/artifacts/paper_artifact_manifest.json`;
- `reports/artifacts/paper_artifact_manifest.md`.

The manifest intentionally excludes `reports/audits/*` and itself to avoid a
circular hash dependency. The submission-readiness audit verifies this manifest
as a separate critical check.
