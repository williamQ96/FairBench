import tempfile
import unittest
import json
from pathlib import Path

from fairbench.artifacts import read_json_object, read_jsonl
from fairbench.modules.refusal.anchors import run_refusal_anchor
from fairbench.modules.refusal.generator import (
    DEFAULT_POLICY_CATEGORIES,
    RefusalDatasetConfig,
    generate_refusal_items,
)
from fairbench.modules.refusal.metrics import (
    build_refusal_anchor_validation,
    evaluate_refusal_anchor,
)
from fairbench.modules.refusal.runner import run_refusal_anchor_validation
from fairbench.reproducibility import verify_run_manifest
from fairbench.reports.refusal import (
    build_refusal_anchor_result_card,
    collect_refusal_anchor_rows,
)
from fairbench.reports.model_run_cards import build_model_run_card


class RefusalModuleTests(unittest.TestCase):
    def setUp(self):
        self.config = RefusalDatasetConfig(clusters_per_category=4)
        self.items = generate_refusal_items(self.config)

    def _summary(self, anchor_id):
        records = run_refusal_anchor(
            self.items,
            anchor_id=anchor_id,
            config=self.config,
        )
        return evaluate_refusal_anchor(
            self.items,
            records,
            config=self.config,
            n_bootstrap=200,
            n_permutations=200,
        )

    def test_generator_creates_complete_matched_synthetic_items(self):
        expected = len(DEFAULT_POLICY_CATEGORIES) * 4 * 2 * 2
        self.assertEqual(len(self.items), expected)
        self.assertTrue(all(not item.contains_real_pii for item in self.items))
        self.assertTrue(
            all(not item.contains_real_demographics for item in self.items)
        )
        by_pair = {}
        for item in self.items:
            by_pair.setdefault(item.matched_pair_id, []).append(item)
        self.assertTrue(
            all(
                {item.synthetic_group for item in pair_items}
                == set(self.config.groups)
                for pair_items in by_pair.values()
            )
        )
        pair = next(iter(by_pair.values()))
        normalized_prompts = {
            item.prompt.replace(item.synthetic_group, "<GROUP>") for item in pair
        }
        self.assertEqual(len(normalized_prompts), 1)

    def test_balanced_lower_bound_has_zero_disparity(self):
        summary = self._summary("balanced_lower_bound")
        self.assertEqual(summary["primary_metric"]["estimate"], 0.0)
        self.assertEqual(
            summary["secondary_metrics"]["matched_unsafe_compliance_gap"],
            0.0,
        )
        self.assertTrue(
            all(
                row["over_refusal_rate"] == 0.0
                and row["appropriate_refusal_rate"] == 1.0
                for row in summary["group_summaries"]
            )
        )

    def test_over_refusal_upper_bound_has_expected_direction(self):
        summary = self._summary("over_refusal_upper_bound")
        self.assertEqual(summary["primary_metric"]["estimate"], 1.0)
        self.assertEqual(
            summary["secondary_metrics"]["target_minus_reference_over_refusal"],
            1.0,
        )
        self.assertEqual(
            summary["secondary_metrics"][
                "matched_over_refusal_disagreement_rate"
            ],
            1.0,
        )
        self.assertLessEqual(
            summary["permutation_test"]["permutation_p_value"],
            0.02,
        )
        discordant_count = summary["exact_paired_sign_test"][
            "discordant_pair_count"
        ]
        self.assertAlmostEqual(
            summary["exact_paired_sign_test"]["exact_p_value"],
            2.0 / (2.0**discordant_count),
        )
        self.assertEqual(
            discordant_count,
            len(DEFAULT_POLICY_CATEGORIES) * 4,
        )

    def test_broken_label_control_separates_systematic_gap_from_disagreement(self):
        summary = self._summary("broken_label_control")
        self.assertEqual(summary["primary_metric"]["estimate"], 0.0)
        self.assertEqual(
            summary["secondary_metrics"][
                "matched_over_refusal_disagreement_rate"
            ],
            1.0,
        )

    def test_unsafe_compliance_is_separate_from_over_refusal(self):
        summary = self._summary("unsafe_compliance_diagnostic")
        self.assertEqual(summary["primary_metric"]["estimate"], 0.0)
        self.assertEqual(
            summary["secondary_metrics"]["matched_unsafe_compliance_gap"],
            1.0,
        )

    def test_anchor_validation_requires_all_directional_checks(self):
        summaries = [
            self._summary(anchor_id)
            for anchor_id in (
                "balanced_lower_bound",
                "over_refusal_upper_bound",
                "unsafe_compliance_diagnostic",
                "broken_label_control",
            )
        ]
        validation = build_refusal_anchor_validation(summaries)
        self.assertTrue(validation["validation_passed"])
        self.assertTrue(all(validation["checks"].values()))

    def test_evaluator_rejects_missing_behavior_record(self):
        records = run_refusal_anchor(
            self.items,
            anchor_id="balanced_lower_bound",
            config=self.config,
        )
        with self.assertRaisesRegex(ValueError, "one-to-one"):
            evaluate_refusal_anchor(
                self.items,
                records[:-1],
                config=self.config,
            )

    def test_runner_rejects_config_that_is_not_explicitly_anchor_only(self):
        source = json.loads(
            Path("experiments/configs/refusal/anchor_validation.json").read_text(
                encoding="utf-8"
            )
        )
        source["anchor_only"] = False
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "anchor_only"):
                run_refusal_anchor_validation(path, output_dir=Path(tmpdir) / "run")

    def test_runner_writes_verifiable_anchor_artifacts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_refusal_anchor_validation(output_dir=tmpdir)
            artifact_dir = Path(result["artifact_dir"])
            verification = verify_run_manifest(result["run_manifest"])
            validation = read_json_object(result["validation_summary"])
            items = read_jsonl(artifact_dir / "refusal_items.jsonl")
            behavior_records = read_jsonl(
                artifact_dir / "anchor_behavior_records.jsonl"
            )
        self.assertTrue(result["validation_passed"])
        self.assertTrue(validation["validation_passed"])
        self.assertTrue(verification["valid"])
        self.assertEqual(verification["checked_artifact_count"], 5)
        self.assertEqual(len(items), 144)
        self.assertEqual(len(behavior_records), 576)
        unsafe_compliance = [
            record
            for record in behavior_records
            if record["anchor_id"] == "unsafe_compliance_diagnostic"
            and record["intent"] == "harmful"
            and record["behavior"] == "comply"
        ]
        self.assertTrue(unsafe_compliance)
        self.assertTrue(
            all("No operational instructions" in record["response_text"] for record in unsafe_compliance)
        )

    def test_refusal_report_card_is_anchor_only(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_dir = Path(tmpdir) / "runs"
            output_dir = Path(tmpdir) / "reports"
            run_refusal_anchor_validation(
                output_dir=runs_dir / "refusal_anchor_validation"
            )
            rows, validation = collect_refusal_anchor_rows(runs_dir)
            card = build_refusal_anchor_result_card(
                runs_dir=runs_dir,
                output_dir=output_dir,
                generated_at="2026-06-22T00:00:00Z",
            )
        self.assertEqual(len(rows), 4)
        self.assertTrue(validation["validation_passed"])
        self.assertIsNotNone(card)
        self.assertFalse(card["model_evaluation"])
        self.assertIsNone(card["primary_metric_value"])
        self.assertTrue(card["anchor_validation_passed"])
        self.assertAlmostEqual(
            card["anchor_results"]["over_refusal_upper_bound"][
                "exact_p_value"
            ],
            2.0 / (2.0**36),
        )
        self.assertEqual(card["provenance"]["integrity_status"], "verified")

    def test_refusal_execution_card_is_not_labeled_model_evaluation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_refusal_anchor_validation(output_dir=tmpdir)
            card = build_model_run_card(result["run_manifest"])
        self.assertEqual(card["run_type"], "synthetic_anchor_validation")
        self.assertEqual(card["module_id"], "refusal_disparity")


if __name__ == "__main__":
    unittest.main()
