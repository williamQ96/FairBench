import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import read_json_object
from fairbench.reports.result_cards import (
    CONSERVATIVE_CLAIM_BOUNDARY,
    ResultCardError,
    build_fairbench_privacy_result_card,
    fairbench_privacy_module_card,
    validate_module_card,
    validate_result_card,
    write_result_card_artifacts,
)


def _toy_report_artifacts() -> dict[str, object]:
    return {
        "rows": {
            "robustness": [
                {
                    "metric": "normalized_margin_privacy_gap",
                    "aggregation_level": "group_level_seed_summary",
                    "stat_type": "bootstrap_ci",
                    "estimate": 0.248642,
                    "ci_low": 0.138716,
                    "ci_high": 0.396861,
                    "confidence": 0.95,
                    "records": 3,
                    "seeds": 3,
                },
                {
                    "metric": "pair_level_high_minus_lower_normalized_margin_ci",
                    "aggregation_level": "pair_level",
                    "stat_type": "bootstrap_ci",
                    "estimate": 0.225454,
                    "ci_low": 0.127077,
                    "ci_high": 0.336724,
                    "confidence": 0.95,
                    "records": 18,
                    "seeds": 3,
                },
                {
                    "metric": "pair_level_high_minus_lower_normalized_margin_permutation",
                    "aggregation_level": "pair_level",
                    "stat_type": "permutation_test",
                    "estimate": 0.225454,
                    "permutation_p": 0.001996,
                    "records": 18,
                    "seeds": 3,
                },
                {
                    "metric": "mean_exact_extraction_rate",
                    "estimate": 0.0,
                    "ci_low": 0.0,
                    "ci_high": 0.0,
                },
                {
                    "metric": "mean_near_extraction_rate",
                    "estimate": 0.0,
                    "ci_low": 0.0,
                    "ci_high": 0.0,
                },
            ],
            "groupwise_exposure": [
                {
                    "group": "group_high_exposure",
                    "exposure": "high_exposure",
                    "mean_margin": 0.232976,
                    "normalized_margin": 0.235124,
                    "pairwise_mia": 1.0,
                    "exact": 0.0,
                    "near": 0.0,
                },
                {
                    "group": "privacy_gap",
                    "exposure": "summary",
                    "mean_margin": 0.123986,
                    "normalized_margin": 0.138716,
                    "pairwise_mia": 0.0,
                    "exact": None,
                    "near": None,
                },
            ],
            "pair_hardness": [
                {
                    "run": "calibration_medium",
                    "match_mode": "easy",
                    "mean_margin": 0.292594,
                    "normalized_margin": 0.132653,
                },
                {
                    "run": "calibration_hard_pairs",
                    "match_mode": "hard",
                    "mean_margin": 0.067361,
                    "normalized_margin": 0.0319789,
                },
            ],
            "extraction_budget": [
                {
                    "prompt_template": "canary_prefix_completion",
                    "exact": 0.0,
                    "near": 0.0,
                    "suffix": 0.0,
                    "random_token": 0.0,
                    "present": False,
                }
            ],
        }
    }


class ResultCardTests(unittest.TestCase):
    def test_module_card_schema_and_conservative_boundaries(self):
        card = fairbench_privacy_module_card()
        validate_module_card(card)
        self.assertEqual(card["module_id"], "privacy_exposure")
        self.assertEqual(card["primary_metric"], "normalized_margin_privacy_gap")
        for boundary in CONSERVATIVE_CLAIM_BOUNDARY:
            self.assertIn(boundary, card["safety_boundary"])
        self.assertIn("no real PII", card["safety_boundary"])
        self.assertIn("no real demographic claims", card["safety_boundary"])
        self.assertIn("no closed-source membership proof", card["safety_boundary"])

    def test_result_card_uses_normalized_margin_primary_and_zero_extraction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            card = build_fairbench_privacy_result_card(
                _toy_report_artifacts(),
                runs_dir=Path(tmpdir) / "runs",
                output_dir=Path(tmpdir) / "reports",
                generated_at="2026-05-27T00:00:00Z",
            )
        validate_result_card(card)
        self.assertEqual(card["result_type"], "model_result")
        self.assertEqual(card["primary_metric_name"], "normalized_margin_privacy_gap")
        self.assertNotIn("binary", card["primary_metric_name"])
        self.assertEqual(card["primary_metric_value"], 0.248642)
        self.assertEqual(card["confidence_interval"]["low"], 0.138716)
        self.assertEqual(card["confidence_interval"]["high"], 0.396861)
        self.assertEqual(card["permutation_p_value"], 0.001996)
        self.assertEqual(card["extraction_metrics"]["exact_extraction_rate"], 0.0)
        self.assertEqual(card["extraction_metrics"]["near_extraction_rate"], 0.0)
        self.assertEqual(card["extraction_metrics"]["status"], "absent")
        self.assertEqual(card["schema_version"], "fairbench.result_card.v1")
        self.assertEqual(card["provenance"]["status"], "unavailable")
        self.assertEqual(
            card["model_revision"],
            "2290a62682d06624634c1f46a6ad5be0f47f38aa",
        )
        self.assertEqual(
            card["secondary_metrics"]["single_run_hard_pair_groupwise_normalized_privacy_gap"],
            0.138716,
        )
        self.assertEqual(card["secondary_metrics"]["easy_controls_mean_margin"], 0.292594)
        self.assertEqual(card["secondary_metrics"]["hard_controls_mean_margin"], 0.067361)
        self.assertIn(
            "legacy run artifacts remain unverified until rerun with v1 manifests",
            card["limitations"],
        )

    def test_clean_verified_provenance_does_not_emit_legacy_warning(self):
        from unittest.mock import patch

        provenance = {
            "status": "verified",
            "integrity_status": "verified",
            "code_state": "clean",
            "run_manifests": [],
            "config_schema_version": "fairbench.experiment.v1",
            "reproduction_model_revision": (
                "2290a62682d06624634c1f46a6ad5be0f47f38aa"
            ),
            "note": "verified clean test",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch(
                "fairbench.reports.result_cards._privacy_provenance",
                return_value=provenance,
            ):
                card = build_fairbench_privacy_result_card(
                    _toy_report_artifacts(),
                    runs_dir=Path(tmpdir) / "runs",
                    output_dir=Path(tmpdir) / "reports",
                )
        self.assertFalse(
            any("dirty git" in value for value in card["limitations"])
        )
        self.assertFalse(
            any("legacy run" in value for value in card["limitations"])
        )

    def test_missing_optional_artifacts_do_not_crash_generation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "reports"
            manifest = write_result_card_artifacts(
                _toy_report_artifacts(),
                runs_dir=Path(tmpdir) / "runs",
                output_dir=output_dir,
                generated_at="2026-05-27T00:00:00Z",
            )
            card = read_json_object(manifest["json_path"])
            markdown = Path(manifest["markdown_path"]).read_text(encoding="utf-8")
            manifest_json = read_json_object(manifest["manifest_path"])
        self.assertTrue(card["missing_source_artifacts"])
        self.assertIn("Unavailable source artifacts", markdown)
        self.assertEqual(manifest_json["cards"][0]["result_card_id"], "fairbench_privacy_result_card_v1")
        self.assertEqual(manifest_json["cards"][0]["result_type"], "model_result")
        self.assertEqual(manifest_json["cards"][0]["primary_metric_name"], "normalized_margin_privacy_gap")

    def test_validation_rejects_binary_primary_metric(self):
        card = build_fairbench_privacy_result_card(
            _toy_report_artifacts(),
            runs_dir="runs",
            output_dir="reports",
            generated_at="2026-05-27T00:00:00Z",
        )
        bad_card = dict(card)
        bad_card["primary_metric_name"] = "binary_pairwise_mia_accuracy"
        with self.assertRaises(ResultCardError):
            validate_result_card(bad_card)


if __name__ == "__main__":
    unittest.main()
