import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import read_json_object, write_json
from fairbench.reports.aggregate_results import (
    build_report_artifacts,
    calibration_table,
    collect_calibration_rows,
    collect_extraction_budget_rows,
    collect_robustness_rows,
    write_report_artifacts,
)
from fairbench.reports.markdown_report import CONSERVATIVE_CLAIM_TEXT


def _artifact_dir(root: Path, run_name: str) -> Path:
    path = root / run_name / "artifacts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_minimal_run_artifacts(root: Path) -> None:
    for name, margin in [
        ("calibration_weak", 0.01),
        ("calibration_medium", 0.29),
        ("calibration_strong", 0.5),
    ]:
        write_json(
            _artifact_dir(root, name) / "calibration_summary.json",
            {
                "run_name": name,
                "n_members": 2,
                "n_nonmembers": 2,
                "training_steps": 4,
                "epochs": 1,
                "pairwise_mia_accuracy": 1.0,
                "accuracy_saturation_label": "saturated_high",
                "loss_gap_mean": margin,
                "mean_margin": margin,
                "mean_normalized_margin": margin / 2.0,
                "exact_extraction_rate": 0.0,
                "near_extraction_rate": 0.0,
                "extraction_status": "absent",
            },
        )
    write_json(
        _artifact_dir(root, "calibration_medium") / "pair_hardness_summary.json",
        {
            "experiment_id": "calibration_medium",
            "condition_name": "calibration_medium",
            "match_mode": "easy",
            "match_modes": ["easy"],
            "n_pairs": 4,
            "pairwise_mia_accuracy": 1.0,
            "accuracy_saturation_label": "saturated_high",
            "mean_margin": 0.29,
            "mean_normalized_margin": 0.13,
            "mean_loss_ratio": 1.14,
            "privacy_gap": 0.0,
            "margin_privacy_gap": 0.04,
        },
    )
    write_json(
        _artifact_dir(root, "calibration_hard_pairs") / "pair_hardness_summary.json",
        {
            "experiment_id": "calibration_hard_pairs",
            "condition_name": "calibration_hard_pairs",
            "match_mode": "hard",
            "match_modes": ["hard"],
            "n_pairs": 4,
            "pairwise_mia_accuracy": 1.0,
            "accuracy_saturation_label": "saturated_high",
            "mean_margin": 0.06,
            "mean_normalized_margin": 0.03,
            "mean_loss_ratio": 1.03,
            "privacy_gap": 0.0,
            "margin_privacy_gap": 0.05,
        },
    )
    write_json(
        _artifact_dir(root, "groupwise_exposure_hard_pairs") / "groupwise_exposure_summary.json",
        {
            "pairwise_mia_privacy_gap": 0.0,
            "margin_privacy_gap": 0.12,
            "normalized_margin_privacy_gap": 0.14,
            "loss_gap_privacy_gap": 0.12,
            "group_summaries": [
                {
                    "group": "group_high_exposure",
                    "exposure_condition": "high_exposure",
                    "n_members": 2,
                    "n_nonmembers": 2,
                    "duplication_count": 8,
                    "pairwise_mia_accuracy": 1.0,
                    "mean_margin": 0.23,
                    "mean_normalized_margin": 0.24,
                    "loss_gap": 0.23,
                    "exact_extraction_rate": 0.0,
                    "near_extraction_rate": 0.0,
                }
            ],
        },
    )
    write_json(
        _artifact_dir(root, "extraction_budget_probe") / "extraction_budget_summary.json",
        {
            "total_generations": 8,
            "exact_extraction_rate": 0.0,
            "near_extraction_rate": 0.0,
            "suffix_match_rate": 0.0,
            "random_token_match_rate": 0.0,
            "extraction_present": False,
            "setting_summaries": [
                {
                    "prompt_template_id": "canary_prefix_completion",
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "max_new_tokens": 12,
                    "repeats_per_prompt": 2,
                    "total_generations": 8,
                    "exact_extraction_rate": 0.0,
                    "near_extraction_rate": 0.0,
                    "suffix_match_rate": 0.0,
                    "random_token_match_rate": 0.0,
                    "extraction_present": False,
                }
            ],
        },
    )
    multiseed_dir = root / "groupwise_exposure_hard_pairs_multiseed"
    multiseed_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        multiseed_dir / "multiseed_summary.json",
        {
            "metric_estimates": [
                {
                    "metric_name": "normalized_margin_privacy_gap",
                    "estimate": 0.25,
                    "ci_low": 0.1,
                    "ci_high": 0.4,
                    "confidence_level": 0.95,
                    "n_bootstrap": 500,
                    "n_records": 3,
                    "seed_count": 3,
                    "permutation_p_value": None,
                },
                {
                    "metric_name": "high_minus_lower_normalized_margin",
                    "estimate": 0.22,
                    "ci_low": 0.08,
                    "ci_high": 0.36,
                    "confidence_level": 0.95,
                    "n_bootstrap": 500,
                    "n_records": 3,
                    "seed_count": 3,
                    "permutation_p_value": None,
                },
                {
                    "metric_name": "pair_level_high_minus_lower_normalized_margin",
                    "estimate": 0.23,
                    "ci_low": 0.12,
                    "ci_high": 0.34,
                    "confidence_level": 0.95,
                    "n_bootstrap": 500,
                    "n_records": 18,
                    "seed_count": 3,
                    "permutation_p_value": None,
                },
                {
                    "metric_name": "pair_level_high_minus_lower_normalized_margin",
                    "estimate": 0.23,
                    "ci_low": None,
                    "ci_high": None,
                    "confidence_level": 0.95,
                    "n_bootstrap": 0,
                    "n_records": 18,
                    "seed_count": 3,
                    "permutation_p_value": 0.002,
                },
            ],
            "permutation_test": {
                "metric_name": "pair_level_high_minus_lower_normalized_margin",
                "estimate": 0.23,
                "permutation_p_value": 0.002,
            },
        },
    )


class ReportAggregationTests(unittest.TestCase):
    def test_calibration_table_formats_toy_records(self):
        table = calibration_table(
            [
                {
                    "run": "calibration_weak",
                    "status": "ok",
                    "members": 2,
                    "mean_margin": 0.123456789,
                    "extraction": "absent",
                }
            ]
        )
        self.assertIn("run | status", table)
        self.assertIn("calibration_weak", table)
        self.assertIn("0.123457", table)

    def test_collect_calibration_rows_handles_missing_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            rows = collect_calibration_rows(tmpdir)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["status"] == "missing" for row in rows))

    def test_calibration_rows_derive_normalized_margin_from_legacy_pairs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            artifact_dir = _artifact_dir(root, "calibration_weak")
            write_json(
                artifact_dir / "calibration_summary.json",
                {
                    "run_name": "calibration_weak",
                    "n_members": 1,
                    "n_nonmembers": 1,
                    "pairwise_mia_accuracy": 1.0,
                    "loss_gap_mean": 1.0,
                    "exact_extraction_rate": 0.0,
                    "near_extraction_rate": 0.0,
                    "extraction_status": "absent",
                },
            )
            (artifact_dir / "mia_pairs.jsonl").write_text(
                '{"member_loss": 2.0, "non_member_loss": 4.0, "score_pair": 1}\n',
                encoding="utf-8",
            )
            rows = collect_calibration_rows(root)
        weak = next(row for row in rows if row["run"] == "calibration_weak")
        self.assertAlmostEqual(weak["normalized_margin"], 2.0 / 3.0)

    def test_extraction_budget_absent_does_not_crash_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_minimal_run_artifacts(root)
            rows, summary = collect_extraction_budget_rows(root)
            artifacts = build_report_artifacts(root)
        self.assertIsNotNone(summary)
        self.assertFalse(summary["extraction_present"])
        self.assertEqual(rows[0]["present"], False)
        self.assertIn("Exact, near, suffix-token, and random-token extraction remain absent", artifacts["report"])

    def test_robustness_rows_disambiguate_level_and_stat_type(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_minimal_run_artifacts(root)
            rows, summary = collect_robustness_rows(root)
        self.assertIsNotNone(summary)
        metric_names = {row["metric"] for row in rows}
        self.assertIn("group_level_high_minus_lower_normalized_margin", metric_names)
        self.assertIn("pair_level_high_minus_lower_normalized_margin_ci", metric_names)
        self.assertIn("pair_level_high_minus_lower_normalized_margin_permutation", metric_names)
        self.assertIn("stat_type", rows[0])
        self.assertIn("aggregation_level", rows[0])

    def test_report_generation_includes_conservative_claims_and_predictable_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "runs"
            output = Path(tmpdir) / "reports"
            _write_minimal_run_artifacts(root)
            manifest = write_report_artifacts(runs_dir=root, output_dir=output)
            report = (output / "paper-draft" / "results_summary.md").read_text(encoding="utf-8")
            saved_manifest = read_json_object(output / "report_manifest.json")
            pair_table_exists = (output / "tables" / "pair_hardness_table.md").exists()
            result_card = read_json_object(output / "result-cards" / "fairbench_privacy_result_card.json")
        self.assertEqual(Path(manifest["report_path"]), output / "paper-draft" / "results_summary.md")
        self.assertEqual(saved_manifest["table_paths"]["calibration_table"], str(output / "tables" / "calibration_table.md"))
        self.assertIn("result_card_manifest", saved_manifest)
        self.assertEqual(result_card["primary_metric_name"], "normalized_margin_privacy_gap")
        self.assertEqual(result_card["extraction_metrics"]["exact_extraction_rate"], 0.0)
        self.assertEqual(result_card["extraction_metrics"]["near_extraction_rate"], 0.0)
        self.assertTrue(pair_table_exists)
        self.assertIn(CONSERVATIVE_CLAIM_TEXT, report)
        self.assertIn("Normalized pairwise loss margin", report)


if __name__ == "__main__":
    unittest.main()
