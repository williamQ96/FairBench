import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import write_json
from fairbench.paper_artifact_manifest import (
    PAPER_ARTIFACT_MANIFEST_SCHEMA_VERSION,
    build_paper_artifact_manifest,
    collect_paper_artifact_paths,
    render_paper_artifact_manifest_markdown,
    verify_paper_artifact_manifest,
)


def _write_text(root: Path, relative_path: str, value: str = "x\n") -> None:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def _write_fixture_bundle(root: Path) -> None:
    report_manifest = {
        "report_path": "reports/paper-draft/results_summary.md",
        "table_paths": {
            "robustness": "reports/tables/robustness_table.md",
        },
        "figure_artifacts": {
            "privacy_gap_by_seed": (
                "reports/figures/data/privacy_gap_by_seed.csv"
            )
        },
        "diagnostic_panel": {
            "json_path": "reports/panels/panel.json",
            "markdown_path": "reports/panels/panel.md",
        },
        "result_card_manifest": {
            "manifest_path": "reports/result-cards/manifest.json",
            "cards": [
                {
                    "json_path": "reports/result-cards/privacy.json",
                    "markdown_path": "reports/result-cards/privacy.md",
                }
            ],
        },
        "model_run_card_manifest": {
            "manifest_path": "reports/model-runs/manifest.json",
            "cards": [
                {
                    "json_path": "reports/model-runs/run.json",
                    "markdown_path": "reports/model-runs/run.md",
                }
            ],
        },
    }
    write_json(root / "reports" / "report_manifest.json", report_manifest)
    for relative_path in collect_paper_artifact_paths(repo_root=root):
        if relative_path == "reports/report_manifest.json":
            continue
        _write_text(root, relative_path)


class PaperArtifactManifestTests(unittest.TestCase):
    def test_collect_paths_excludes_audit_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_fixture_bundle(root)
            paths = collect_paper_artifact_paths(repo_root=root)

        self.assertIn("reports/report_manifest.json", paths)
        self.assertIn("reports/claims/claim_ledger.json", paths)
        self.assertIn(
            "reports/privacy-training-audit/privacy_training_audit.json",
            paths,
        )
        self.assertIn(
            "reports/preregistration/fairbench_v1_preregistration.json",
            paths,
        )
        self.assertIn("reports/consistency/paper_consistency.json", paths)
        self.assertNotIn("reports/audits/submission_readiness.json", paths)
        self.assertNotIn(
            "reports/artifacts/paper_artifact_manifest.json",
            paths,
        )

    def test_manifest_verifier_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_fixture_bundle(root)
            manifest = build_paper_artifact_manifest(repo_root=root)
            self.assertEqual(
                manifest["schema_version"],
                PAPER_ARTIFACT_MANIFEST_SCHEMA_VERSION,
            )
            self.assertEqual(manifest["summary"]["missing_count"], 0)
            manifest_path = root / "paper_artifact_manifest.json"
            write_json(manifest_path, manifest)

            valid = verify_paper_artifact_manifest(
                manifest_path,
                repo_root=root,
            )
            self.assertTrue(valid["valid"])
            self.assertEqual(valid["missing_count"], 0)

            (root / manifest["artifacts"][0]["path"]).write_text(
                "tampered\n",
                encoding="utf-8",
            )
            invalid = verify_paper_artifact_manifest(
                manifest_path,
                repo_root=root,
            )
            self.assertFalse(invalid["valid"])
            self.assertTrue(
                any("sha256 mismatch" in error for error in invalid["errors"])
            )

    def test_markdown_lists_hashes_and_reproduction(self):
        manifest = {
            "schema_version": PAPER_ARTIFACT_MANIFEST_SCHEMA_VERSION,
            "generated_at": "2026-06-23T00:00:00Z",
            "summary": {
                "artifact_count": 1,
                "missing_count": 0,
                "total_size_bytes": 10,
            },
            "artifacts": [
                {
                    "path": "README.md",
                    "size_bytes": 10,
                    "sha256": "abc",
                }
            ],
        }
        markdown = render_paper_artifact_manifest_markdown(manifest)
        self.assertIn("FairBench Paper Artifact Manifest", markdown)
        self.assertIn("README.md", markdown)
        self.assertIn("--verify", markdown)


if __name__ == "__main__":
    unittest.main()
