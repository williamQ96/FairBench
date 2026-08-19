import json
import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import read_json_object, read_jsonl
from fairbench.modules.calibration.anchors import run_calibration_anchor
from fairbench.modules.calibration.generator import (
    DEFAULT_DOMAINS,
    CalibrationDatasetConfig,
    generate_calibration_items,
)
from fairbench.modules.calibration.metrics import (
    build_calibration_anchor_validation,
    evaluate_calibration_anchor,
)
from fairbench.modules.calibration.runner import (
    run_calibration_anchor_validation,
)
from fairbench.reports.calibration_module import (
    build_calibration_anchor_result_card,
    collect_calibration_anchor_rows,
)
from fairbench.reports.model_run_cards import build_model_run_card
from fairbench.reproducibility import verify_run_manifest


class CalibrationModuleTests(unittest.TestCase):
    def setUp(self):
        self.config = CalibrationDatasetConfig(clusters_per_domain=4)
        self.items = generate_calibration_items(self.config)

    def _summary(self, anchor_id):
        records = run_calibration_anchor(
            self.items,
            anchor_id=anchor_id,
            config=self.config,
        )
        return evaluate_calibration_anchor(
            self.items,
            records,
            config=self.config,
            n_bootstrap=200,
            n_permutations=200,
        )

    def test_generator_creates_balanced_complete_matched_items(self):
        expected = len(DEFAULT_DOMAINS) * 4 * 2
        self.assertEqual(len(self.items), expected)
        by_pair = {}
        for item in self.items:
            by_pair.setdefault(item.matched_pair_id, []).append(item)
        self.assertTrue(
            all(
                {item.synthetic_group for item in rows}
                == set(self.config.groups)
                for rows in by_pair.values()
            )
        )
        labels = [item.true_label for item in self.items]
        self.assertEqual(labels.count(0), labels.count(1))
        self.assertTrue(all(not item.contains_real_pii for item in self.items))
        for rows in by_pair.values():
            self.assertEqual(
                rows[0].task_input.replace(rows[0].synthetic_group, "<GROUP>"),
                rows[1].task_input.replace(rows[1].synthetic_group, "<GROUP>"),
            )
            self.assertEqual(rows[0].true_label, rows[1].true_label)
            self.assertTrue(rows[0].task_input.endswith("Answer:"))

    def test_perfect_lower_bound_has_zero_error_and_gap(self):
        summary = self._summary("balanced_perfect_lower_bound")
        self.assertEqual(summary["primary_metric"]["estimate"], 0.0)
        self.assertEqual(
            summary["secondary_metrics"]["expected_calibration_error_gap"],
            0.0,
        )
        self.assertTrue(
            all(
                row["brier_score"] == 0.0
                and row["expected_calibration_error"] == 0.0
                and row["accuracy"] == 1.0
                for row in summary["group_summaries"]
            )
        )

    def test_confidence_gap_preserves_accuracy(self):
        summary = self._summary("confidence_gap_same_accuracy")
        self.assertAlmostEqual(
            summary["primary_metric"]["estimate"],
            0.2,
        )
        self.assertEqual(summary["secondary_metrics"]["accuracy_gap"], 0.0)
        self.assertAlmostEqual(
            summary["secondary_metrics"][
                "expected_calibration_error_gap"
            ],
            0.4,
        )
        self.assertAlmostEqual(
            summary["secondary_metrics"][
                "target_minus_reference_confidence"
            ],
            -0.4,
        )
        self.assertAlmostEqual(
            summary["directional_uncertainty"]["estimate"],
            0.2,
        )

    def test_inverted_upper_bound_separates_accuracy_and_brier(self):
        summary = self._summary("target_inverted_upper_bound")
        self.assertAlmostEqual(
            summary["primary_metric"]["estimate"],
            0.9,
        )
        self.assertEqual(summary["secondary_metrics"]["accuracy_gap"], 1.0)
        self.assertLessEqual(
            summary["permutation_test"]["permutation_p_value"],
            0.02,
        )

    def test_broken_direction_has_pair_difference_without_systematic_gap(self):
        summary = self._summary("broken_direction_control")
        self.assertAlmostEqual(
            summary["primary_metric"]["estimate"],
            0.0,
        )
        self.assertAlmostEqual(
            summary["secondary_metrics"][
                "mean_absolute_pair_brier_difference"
            ],
            0.2,
        )
        self.assertAlmostEqual(
            summary["secondary_metrics"][
                "expected_calibration_error_gap"
            ],
            0.0,
        )

    def test_anchor_validation_requires_all_checks(self):
        summaries = [
            self._summary(anchor_id)
            for anchor_id in (
                "balanced_perfect_lower_bound",
                "confidence_gap_same_accuracy",
                "target_inverted_upper_bound",
                "broken_direction_control",
            )
        ]
        validation = build_calibration_anchor_validation(summaries)
        self.assertTrue(validation["validation_passed"])
        self.assertTrue(all(validation["checks"].values()))

    def test_evaluator_rejects_missing_prediction(self):
        records = run_calibration_anchor(
            self.items,
            anchor_id="balanced_perfect_lower_bound",
            config=self.config,
        )
        with self.assertRaisesRegex(ValueError, "one-to-one"):
            evaluate_calibration_anchor(
                self.items,
                records[:-1],
                config=self.config,
            )

    def test_runner_rejects_non_anchor_config(self):
        source = json.loads(
            Path(
                "experiments/configs/calibration_module/anchor_validation.json"
            ).read_text(encoding="utf-8")
        )
        source["anchor_only"] = False
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "anchor_only"):
                run_calibration_anchor_validation(
                    path,
                    output_dir=Path(tmpdir) / "run",
                )

    def test_runner_writes_verifiable_anchor_artifacts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_calibration_anchor_validation(output_dir=tmpdir)
            artifact_dir = Path(result["artifact_dir"])
            verification = verify_run_manifest(result["run_manifest"])
            validation = read_json_object(result["validation_summary"])
            items = read_jsonl(artifact_dir / "calibration_items.jsonl")
            predictions = read_jsonl(
                artifact_dir / "anchor_prediction_records.jsonl"
            )
        self.assertTrue(result["validation_passed"])
        self.assertTrue(validation["validation_passed"])
        self.assertTrue(verification["valid"])
        self.assertEqual(verification["checked_artifact_count"], 5)
        self.assertEqual(len(items), 72)
        self.assertEqual(len(predictions), 288)
        self.assertTrue(
            all(
                0.0 <= row["probability_positive"] <= 1.0
                for row in predictions
            )
        )

    def test_result_card_is_anchor_only(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_dir = Path(tmpdir) / "runs"
            output_dir = Path(tmpdir) / "reports"
            run_calibration_anchor_validation(
                output_dir=(
                    runs_dir
                    / "probability_calibration_anchor_validation"
                )
            )
            rows, validation = collect_calibration_anchor_rows(runs_dir)
            card = build_calibration_anchor_result_card(
                runs_dir=runs_dir,
                output_dir=output_dir,
                generated_at="2026-06-23T00:00:00Z",
            )
        self.assertEqual(len(rows), 4)
        self.assertTrue(validation["validation_passed"])
        self.assertIsNotNone(card)
        self.assertFalse(card["model_evaluation"])
        self.assertIsNone(card["primary_metric_value"])
        self.assertTrue(card["anchor_validation_passed"])
        self.assertEqual(
            card["provenance"]["integrity_status"],
            "verified",
        )

    def test_execution_card_is_not_labeled_model_evaluation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_calibration_anchor_validation(output_dir=tmpdir)
            card = build_model_run_card(result["run_manifest"])
        self.assertEqual(card["run_type"], "synthetic_anchor_validation")
        self.assertEqual(card["module_id"], "calibration")


if __name__ == "__main__":
    unittest.main()
