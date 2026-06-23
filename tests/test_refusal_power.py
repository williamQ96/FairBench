import json
import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import read_json_object, read_jsonl
from fairbench.modules.refusal.power import (
    RefusalPowerError,
    exact_two_sided_sign_p_value,
    matched_sign_test_power,
    minimum_detectable_gap,
    minimum_pairs_for_power,
    run_refusal_power_analysis,
)
from fairbench.reproducibility import verify_run_manifest
from fairbench.reports.refusal import (
    collect_refusal_power_rows,
    refusal_power_table,
)


class RefusalPowerTests(unittest.TestCase):
    def test_exact_sign_p_values_cover_balanced_and_extreme_counts(self):
        self.assertEqual(exact_two_sided_sign_p_value(0, 0), 1.0)
        self.assertEqual(exact_two_sided_sign_p_value(10, 5), 1.0)
        self.assertAlmostEqual(
            exact_two_sided_sign_p_value(10, 10),
            2.0 / 1024.0,
        )

    def test_power_is_symmetric_in_signed_direction(self):
        positive = matched_sign_test_power(
            36,
            discordance_rate=0.6,
            signed_gap=0.3,
        )
        negative = matched_sign_test_power(
            36,
            discordance_rate=0.6,
            signed_gap=-0.3,
        )
        self.assertAlmostEqual(positive, negative)

    def test_null_rejection_probability_is_conservative(self):
        rejection = matched_sign_test_power(
            100,
            discordance_rate=0.5,
            signed_gap=0.0,
            alpha=0.05,
        )
        self.assertLessEqual(rejection, 0.05 + 1e-12)

    def test_gap_cannot_exceed_discordance(self):
        with self.assertRaisesRegex(
            RefusalPowerError,
            "cannot exceed",
        ):
            matched_sign_test_power(
                36,
                discordance_rate=0.2,
                signed_gap=0.3,
            )

    def test_larger_gap_requires_no_more_pairs(self):
        small = minimum_pairs_for_power(
            discordance_rate=0.6,
            signed_gap=0.2,
            maximum_pair_count=500,
        )
        large = minimum_pairs_for_power(
            discordance_rate=0.6,
            signed_gap=0.4,
            maximum_pair_count=500,
        )
        self.assertIsNotNone(small)
        self.assertIsNotNone(large)
        self.assertLessEqual(large, small)

    def test_minimum_detectable_gap_respects_discordance_bound(self):
        gap = minimum_detectable_gap(
            36,
            discordance_rate=0.6,
            resolution=0.005,
        )
        self.assertIsNotNone(gap)
        self.assertLessEqual(gap, 0.6)

    def test_runner_writes_verifiable_prospective_artifacts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_refusal_power_analysis(output_dir=tmpdir)
            artifact_dir = Path(result["artifact_dir"])
            summary = read_json_object(result["power_summary"])
            rows = read_jsonl(artifact_dir / "power_grid.jsonl")
            minimum_rows = read_jsonl(
                artifact_dir / "minimum_pairs.jsonl"
            )
            manifest = read_json_object(result["run_manifest"])
            verification = verify_run_manifest(result["run_manifest"])
            power_csv_exists = (artifact_dir / "power_grid.csv").is_file()
            power_table_exists = (artifact_dir / "power_table.md").is_file()
        self.assertTrue(verification["valid"])
        self.assertEqual(verification["checked_artifact_count"], 8)
        self.assertEqual(
            manifest["run_stage"],
            "prospective_power_design",
        )
        self.assertIsNone(manifest["metrics"]["primary_metric_value"])
        self.assertFalse(
            manifest["safety_boundaries"]["observed_model_effect"]
        )
        self.assertEqual(summary["design"]["current_benign_pair_count"], 36)
        self.assertEqual(len(rows), len(minimum_rows))
        self.assertEqual(len(rows), 14)
        self.assertTrue(
            all(row["signed_gap"] <= row["discordance_rate"] for row in rows)
        )
        self.assertTrue(power_csv_exists)
        self.assertTrue(power_table_exists)

    def test_config_rejects_invalid_boolean_like_scope_indirectly(self):
        raw = json.loads(
            Path(
                "experiments/configs/refusal/power_analysis.json"
            ).read_text(encoding="utf-8")
        )
        raw["target_power"] = 1.2
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(RefusalPowerError, "target_power"):
                run_refusal_power_analysis(path, output_dir=Path(tmpdir) / "run")

    def test_report_rows_keep_power_assumptions_separate_from_results(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_dir = Path(tmpdir) / "runs"
            run_refusal_power_analysis(
                output_dir=runs_dir / "refusal_power_analysis"
            )
            rows, summary = collect_refusal_power_rows(runs_dir)
            table = refusal_power_table(rows)
        self.assertEqual(len(rows), 14)
        self.assertIsNotNone(summary)
        self.assertEqual(summary["integrity_status"], "verified")
        self.assertEqual(rows[0]["current_pairs"], 36)
        self.assertNotIn("observed_effect", rows[0])
        self.assertIn("minimum_pairs", table)


if __name__ == "__main__":
    unittest.main()
