import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import write_json
from fairbench.experiment_config_manifest import (
    EXPERIMENT_CONFIG_MANIFEST_SCHEMA_VERSION,
    PAPER_EXPERIMENT_CONFIGS,
    build_experiment_config_manifest,
    render_experiment_config_manifest_markdown,
    verify_experiment_config_manifest,
)
from fairbench.reproducibility import sha256_file


def _write_config(root: Path, relative_path: str, experiment_id: str) -> None:
    write_json(
        root / relative_path,
        {
            "schema_version": "fairbench.experiment.v1",
            "experiment_id": experiment_id,
            "module_id": "privacy_exposure",
            "module_version": "privacy_v0",
            "problem_set_id": f"{experiment_id}_items_v1",
        },
    )


def _write_fixture(root: Path) -> None:
    for index, config in enumerate(PAPER_EXPERIMENT_CONFIGS):
        _write_config(root, config["path"], f"paper_config_{index}")
    source_path = PAPER_EXPERIMENT_CONFIGS[0]["path"]
    source_hash = sha256_file(root / source_path)
    run_card_path = root / "reports" / "model-runs" / "run_card.json"
    write_json(
        run_card_path,
        {
            "run_id": "fixture_run",
            "module_id": "privacy_exposure",
            "run_type": "model_evaluation",
            "source_manifest": (
                "experiments/runs/fixture/artifacts/run_manifest.json"
            ),
            "problem_set": {
                "source_config_path": source_path,
                "source_config_sha256": source_hash,
                "effective_config_sha256": "effective",
                "problem_set_id": "fixture_items",
            },
        },
    )
    write_json(
        root / "reports" / "model-runs" / "model_run_card_manifest.json",
        {"cards": [{"json_path": str(run_card_path.relative_to(root))}]},
    )


class ExperimentConfigManifestTests(unittest.TestCase):
    def test_build_manifest_links_configs_to_source_runs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_fixture(root)
            manifest = build_experiment_config_manifest(repo_root=root)

        self.assertEqual(
            manifest["schema_version"],
            EXPERIMENT_CONFIG_MANIFEST_SCHEMA_VERSION,
        )
        self.assertEqual(
            manifest["summary"]["paper_config_count"],
            len(PAPER_EXPERIMENT_CONFIGS),
        )
        self.assertEqual(manifest["summary"]["paper_config_missing_count"], 0)
        self.assertEqual(manifest["summary"]["source_run_count"], 1)
        self.assertEqual(
            manifest["summary"]["source_config_mismatch_count"],
            0,
        )

    def test_verify_manifest_detects_config_tampering(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_fixture(root)
            manifest = build_experiment_config_manifest(repo_root=root)
            manifest_path = root / "reports" / "configs" / "manifest.json"
            write_json(manifest_path, manifest)

            valid = verify_experiment_config_manifest(
                manifest_path,
                repo_root=root,
            )
            self.assertTrue(valid["valid"])

            (root / PAPER_EXPERIMENT_CONFIGS[0]["path"]).write_text(
                '{"tampered": true}\n',
                encoding="utf-8",
            )
            invalid = verify_experiment_config_manifest(
                manifest_path,
                repo_root=root,
            )
            self.assertFalse(invalid["valid"])
            self.assertTrue(
                any("sha256 mismatch" in error for error in invalid["errors"])
            )

    def test_markdown_keeps_boundary_and_verify_command_visible(self):
        manifest = {
            "schema_version": EXPERIMENT_CONFIG_MANIFEST_SCHEMA_VERSION,
            "generated_at": "2026-06-23T00:00:00Z",
            "summary": {
                "paper_config_count": 1,
                "paper_config_missing_count": 0,
                "source_run_count": 1,
                "source_config_mismatch_count": 0,
            },
            "paper_configs": [
                {
                    "path": "experiments/configs/example.json",
                    "role": "example",
                    "experiment_id": "example",
                    "module_id": "privacy_exposure",
                    "sha256": "abc",
                }
            ],
            "source_run_configs": [],
            "claim_boundary": ["config manifest only; does not rerun experiments"],
        }
        markdown = render_experiment_config_manifest_markdown(manifest)
        self.assertIn("FairBench Experiment Config Manifest", markdown)
        self.assertIn("--verify", markdown)
        self.assertIn("does not rerun experiments", markdown)


if __name__ == "__main__":
    unittest.main()
