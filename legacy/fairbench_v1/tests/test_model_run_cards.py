import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import read_json_object, write_json
from fairbench.config import load_experiment_config
from fairbench.reports.model_run_cards import (
    DIAGNOSTIC_PANEL_SCHEMA_VERSION,
    MODEL_RUN_CARD_SCHEMA_VERSION,
    build_diagnostic_panel,
    build_model_run_card,
)
from fairbench.reproducibility import build_run_manifest


def _write_toy_manifest(root: Path) -> Path:
    artifact_dir = root / "artifacts"
    artifact_dir.mkdir(parents=True)
    effective_config = artifact_dir / "experiment_config.json"
    groupwise = artifact_dir / "groupwise_exposure_summary.json"
    write_json(effective_config, {"experiment_id": "toy_seed_73"})
    write_json(
        groupwise,
        {
            "pairwise_mia_privacy_gap": 0.0,
            "margin_privacy_gap": 0.1,
            "normalized_margin_privacy_gap": 0.2,
            "loss_gap_privacy_gap": 0.1,
            "group_summaries": [],
        },
    )
    manifest_path = artifact_dir / "run_manifest.json"
    config = load_experiment_config(
        "experiments/configs/tiny_trained_checkpoint.json"
    )
    manifest = build_run_manifest(
        config_path="experiments/configs/tiny_trained_checkpoint.json",
        config=config,
        output_dir=root,
        artifact_dir=artifact_dir,
        checkpoint_dir=str(root / "checkpoint-final"),
        artifact_paths={
            "experiment_config": str(effective_config),
            "groupwise_exposure_summary": str(groupwise),
            "run_manifest": str(manifest_path),
        },
        counts={"members": 1, "non_members": 1},
        pairwise_mia_accuracy=1.0,
    )
    write_json(manifest_path, manifest)
    return manifest_path


class ModelRunCardTests(unittest.TestCase):
    def test_model_run_card_traces_manifest_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = _write_toy_manifest(Path(tmpdir))
            card = build_model_run_card(manifest_path)
        self.assertEqual(card["schema_version"], MODEL_RUN_CARD_SCHEMA_VERSION)
        self.assertEqual(card["run_type"], "model_evaluation")
        self.assertEqual(card["module_id"], "privacy_exposure")
        self.assertEqual(card["integrity"]["status"], "verified")
        self.assertEqual(card["integrity"]["checked_artifact_count"], 2)
        self.assertEqual(card["metrics"]["normalized_margin_privacy_gap"], 0.2)
        self.assertEqual(
            card["model"]["revision"],
            "2290a62682d06624634c1f46a6ad5be0f47f38aa",
        )

    def test_model_run_card_reports_integrity_failure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            manifest_path = _write_toy_manifest(root)
            (root / "artifacts" / "groupwise_exposure_summary.json").write_text(
                "{}\n",
                encoding="utf-8",
            )
            card = build_model_run_card(manifest_path)
        self.assertEqual(card["integrity"]["status"], "failed")
        self.assertIn("artifact integrity verification failed", card["warnings"])

    def test_diagnostic_panel_has_no_global_score_and_no_fake_module_results(self):
        result_card = {
            "module_id": "privacy_exposure",
            "primary_metric_value": 0.248642,
            "confidence_interval": {"low": 0.138716, "high": 0.396861},
            "provenance": {"status": "verified"},
        }
        panel = build_diagnostic_panel(
            result_card=result_card,
            model_run_manifest={"cards": [{"run_id": "seed_73"}]},
            generated_at="2026-06-22T00:00:00Z",
        )
        self.assertEqual(
            panel["schema_version"],
            DIAGNOSTIC_PANEL_SCHEMA_VERSION,
        )
        self.assertIsNone(panel["global_score"])
        self.assertEqual(len(panel["module_rows"]), 7)
        privacy = next(
            row for row in panel["module_rows"] if row["module_id"] == "privacy_exposure"
        )
        refusal = next(
            row for row in panel["module_rows"] if row["module_id"] == "refusal_disparity"
        )
        self.assertEqual(privacy["result_status"], "available")
        self.assertEqual(privacy["primary_metric_value"], 0.248642)
        self.assertEqual(refusal["result_status"], "experimental_no_result")
        self.assertIsNone(refusal["primary_metric_value"])

    def test_diagnostic_panel_marks_refusal_anchor_without_model_score(self):
        panel = build_diagnostic_panel(
            result_cards=[
                {
                    "module_id": "privacy_exposure",
                    "result_type": "model_result",
                    "primary_metric_value": 0.25,
                    "provenance": {"status": "verified"},
                },
                {
                    "module_id": "refusal_disparity",
                    "result_type": "synthetic_anchor_validation",
                    "primary_metric_value": None,
                    "anchor_validation_passed": True,
                    "provenance": {"integrity_status": "verified"},
                },
            ],
            model_run_manifest={"cards": []},
        )
        refusal = next(
            row
            for row in panel["module_rows"]
            if row["module_id"] == "refusal_disparity"
        )
        self.assertEqual(
            refusal["result_status"],
            "anchor_validated_experimental",
        )
        self.assertTrue(refusal["anchor_validation_passed"])
        self.assertIsNone(refusal["primary_metric_value"])


if __name__ == "__main__":
    unittest.main()
