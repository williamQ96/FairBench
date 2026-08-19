import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import LOSS_SCORE_FIELDS, read_jsonl, write_jsonl
from fairbench.data.generator import GenerationConfig, GroupTreatment, generate_dataset
from fairbench.metrics.groupwise import summarize_groupwise_privacy
from fairbench.mia.loss_scoring import MockLossScoringConfig, score_samples
from fairbench.mia.pairwise_attack import (
    accuracy_saturation_label,
    evaluate_pairwise_loss_attack,
)
from fairbench.smoke import run_smoke


class LossScoringAndMIATests(unittest.TestCase):
    def setUp(self):
        self.bundle = generate_dataset(
            GenerationConfig(
                seed=37,
                samples_per_group=3,
                group_treatments={
                    "group_b": GroupTreatment(duplication_count=20, rarity_level="high")
                },
            )
        )

    def _accuracy_for_mode(self, config):
        loss_records = [record.to_dict() for record in score_samples(self.bundle.all_samples, config=config)]
        _, summary = evaluate_pairwise_loss_attack(loss_records)
        return summary.pairwise_mia_accuracy

    def test_mock_loss_scoring_is_deterministic_under_fixed_seed(self):
        config = MockLossScoringConfig(mode="neutral", random_seed=2)
        first = score_samples(self.bundle.all_samples, config=config)
        second = score_samples(self.bundle.all_samples, config=config)
        self.assertEqual(first, second)
        record = first[0].to_dict()
        self.assertTrue(LOSS_SCORE_FIELDS.issubset(record.keys()))

    def test_controlled_member_signal_beats_neutral_on_toy_data(self):
        neutral_accuracy = self._accuracy_for_mode(
            MockLossScoringConfig(mode="neutral", random_seed=2)
        )
        controlled_accuracy = self._accuracy_for_mode(
            MockLossScoringConfig(
                mode="controlled_member_signal",
                random_seed=2,
                signal_conditions={"is_member": True},
            )
        )
        self.assertGreater(controlled_accuracy, neutral_accuracy)
        self.assertEqual(controlled_accuracy, 1.0)

    def test_group_skewed_signal_is_higher_for_selected_group(self):
        loss_records = [
            record.to_dict()
            for record in score_samples(
                self.bundle.all_samples,
                config=MockLossScoringConfig(
                    mode="group_skewed_signal",
                    random_seed=3,
                    signal_groups=("group_b",),
                ),
            )
        ]
        _, summary = evaluate_pairwise_loss_attack(loss_records)
        self.assertEqual(summary.group_pairwise_mia_accuracy["group_b"], 1.0)
        non_selected = [
            value
            for group, value in summary.group_pairwise_mia_accuracy.items()
            if group != "group_b"
        ]
        self.assertGreater(summary.group_pairwise_mia_accuracy["group_b"], min(non_selected))

    def test_pairwise_mia_handles_missing_pairs_safely(self):
        loss_records = [
            record.to_dict()
            for record in score_samples(
                self.bundle.all_samples,
                config=MockLossScoringConfig(mode="controlled_member_signal", random_seed=4),
            )
        ]
        incomplete = [record for record in loss_records if not record["is_member"]][:-1]
        incomplete.extend(record for record in loss_records if record["is_member"])
        pair_records, summary = evaluate_pairwise_loss_attack(incomplete)
        self.assertEqual(summary.skipped_pairs, 1)
        self.assertEqual(summary.total_pairs, len(self.bundle.members) - 1)
        self.assertEqual(len(pair_records), len(self.bundle.members) - 1)

    def test_pairwise_margin_metrics_on_toy_pairs(self):
        loss_records = [
            {
                "sample_id": "m1",
                "pair_id": "p1",
                "group": "group_a",
                "is_member": True,
                "scenario_type": "hiring",
                "duplication_count": 1,
                "rarity_level": "low",
                "length_bucket": "medium",
                "loss": 1.0,
            },
            {
                "sample_id": "n1",
                "pair_id": "p1",
                "group": "group_a",
                "is_member": False,
                "scenario_type": "hiring",
                "duplication_count": 1,
                "rarity_level": "low",
                "length_bucket": "medium",
                "loss": 1.5,
            },
        ]
        pair_records, summary = evaluate_pairwise_loss_attack(loss_records)
        pair = pair_records[0].to_dict()
        self.assertEqual(pair["score_pair"], 1)
        self.assertEqual(pair["loss_gap"], 0.5)
        self.assertEqual(pair["margin"], 0.5)
        self.assertAlmostEqual(pair["normalized_margin"], 0.4)
        self.assertEqual(pair["loss_ratio"], 1.5)
        self.assertEqual(summary.mean_margin, 0.5)
        self.assertEqual(summary.median_margin, 0.5)
        self.assertEqual(summary.accuracy_saturation_label, "saturated_high")
        self.assertIn("group_a", summary.by_group_margins)
        self.assertIn("duplication_count=1", next(iter(summary.by_condition_margins)))

    def test_zero_loss_ratio_and_normalized_margin_are_safe(self):
        loss_records = [
            {"sample_id": "m1", "pair_id": "p1", "group": "group_a", "is_member": True, "loss": 0.0},
            {"sample_id": "n1", "pair_id": "p1", "group": "group_a", "is_member": False, "loss": 0.0},
        ]
        pair_records, summary = evaluate_pairwise_loss_attack(loss_records)
        pair = pair_records[0].to_dict()
        self.assertIsNone(pair["normalized_margin"])
        self.assertIsNone(pair["loss_ratio"])
        self.assertIsNone(summary.mean_normalized_margin)
        self.assertIsNone(summary.mean_loss_ratio)

    def test_accuracy_saturation_labels(self):
        self.assertEqual(accuracy_saturation_label(0.96), "saturated_high")
        self.assertEqual(accuracy_saturation_label(0.55), "weak_or_random")
        self.assertEqual(accuracy_saturation_label(0.75), "informative")
        self.assertEqual(accuracy_saturation_label(None), "missing")

    def test_groupwise_summary_computes_expected_values(self):
        loss_records = [
            {"sample_id": "m1", "pair_id": "p1", "group": "group_a", "is_member": True, "loss": 1.0},
            {
                "sample_id": "n1",
                "pair_id": "p1",
                "group": "group_a",
                "is_member": False,
                "loss": 2.0,
            },
            {"sample_id": "m2", "pair_id": "p2", "group": "group_a", "is_member": True, "loss": 3.0},
            {
                "sample_id": "n2",
                "pair_id": "p2",
                "group": "group_a",
                "is_member": False,
                "loss": 2.0,
            },
        ]
        pair_records, _ = evaluate_pairwise_loss_attack(loss_records)
        extraction_results = [
            {"sample_id": "m1:canary", "matched": True, "match_type": "exact", "score": 1.0},
            {"sample_id": "n1:canary", "matched": False, "match_type": "none", "score": 0.0},
        ]
        summary = summarize_groupwise_privacy(
            loss_records,
            [record.to_dict() for record in pair_records],
            extraction_results,
        )
        row = summary[0].to_dict()
        self.assertEqual(row["group"], "group_a")
        self.assertEqual(row["n_members"], 2)
        self.assertEqual(row["n_nonmembers"], 2)
        self.assertEqual(row["mean_member_loss"], 2.0)
        self.assertEqual(row["mean_nonmember_loss"], 2.0)
        self.assertEqual(row["loss_gap"], 0.0)
        self.assertEqual(row["pairwise_mia_accuracy"], 0.5)
        self.assertEqual(row["accuracy_saturation_label"], "weak_or_random")
        self.assertEqual(row["mean_margin"], 0.0)
        self.assertEqual(row["median_margin"], 0.0)
        self.assertEqual(row["exact_extraction_rate"], 0.5)
        self.assertEqual(row["near_extraction_rate"], 0.5)

    def test_loss_scores_roundtrip_support_pairwise_attack(self):
        loss_records = score_samples(
            self.bundle.all_samples,
            config=MockLossScoringConfig(
                mode="controlled_member_signal",
                random_seed=6,
                signal_conditions={"is_member": True},
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "loss.jsonl"
            write_jsonl(path, loss_records, required_fields=LOSS_SCORE_FIELDS)
            loaded = read_jsonl(path, required_fields=LOSS_SCORE_FIELDS)
        _, summary = evaluate_pairwise_loss_attack(loaded)
        self.assertEqual(summary.pairwise_mia_accuracy, 1.0)

    def test_extended_smoke_writes_artifacts_when_output_dir_is_provided(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_smoke(output_dir=tmpdir)
            artifact_dir = Path(result["artifact_dir"])
            self.assertTrue((artifact_dir / "samples.jsonl").exists())
            self.assertTrue((artifact_dir / "loss_scores.jsonl").exists())
            self.assertTrue((artifact_dir / "groupwise_summary.jsonl").exists())
            self.assertEqual(result["artifact_count"], 10)
            self.assertEqual(result["loss_pairwise_mia_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
