import tempfile
import unittest
from pathlib import Path

from fairbench.analysis.bootstrap import bootstrap_ci
from fairbench.analysis.permutation import permutation_test_high_vs_lower
from fairbench.artifacts import read_json_object, write_json, write_jsonl
from fairbench.experiments.multiseed import (
    aggregate_multiseed_run_dirs,
    materialize_seeded_config,
)


class StatisticalRobustnessTests(unittest.TestCase):
    def test_bootstrap_ci_on_toy_values(self):
        estimate = bootstrap_ci(
            [1.0, 2.0, 3.0, 4.0],
            metric_name="toy_mean",
            n_bootstrap=200,
            random_seed=7,
        )
        self.assertEqual(estimate.metric_name, "toy_mean")
        self.assertEqual(estimate.estimate, 2.5)
        self.assertEqual(estimate.n_records, 4)
        self.assertLessEqual(estimate.ci_low, estimate.estimate)
        self.assertGreaterEqual(estimate.ci_high, estimate.estimate)

    def test_bootstrap_ci_handles_empty_and_single_value(self):
        empty = bootstrap_ci([], metric_name="empty")
        self.assertIsNone(empty.estimate)
        self.assertIn("no records", empty.notes)
        single = bootstrap_ci([3.0], metric_name="single")
        self.assertEqual(single.estimate, 3.0)
        self.assertEqual(single.ci_low, 3.0)
        self.assertEqual(single.ci_high, 3.0)

    def test_permutation_p_value_detects_large_toy_gap(self):
        records = [
            {"exposure_condition": "high_exposure", "normalized_margin": 10.0},
            {"exposure_condition": "high_exposure", "normalized_margin": 9.0},
            {"exposure_condition": "high_exposure", "normalized_margin": 11.0},
            {"exposure_condition": "lower_exposure", "normalized_margin": 1.0},
            {"exposure_condition": "lower_exposure", "normalized_margin": 2.0},
            {"exposure_condition": "lower_exposure", "normalized_margin": 1.5},
        ]
        result = permutation_test_high_vs_lower(
            records,
            metric_field="normalized_margin",
            n_permutations=300,
            random_seed=3,
        )
        self.assertGreater(result.estimate, 0.0)
        self.assertIsNotNone(result.permutation_p_value)
        self.assertLess(result.permutation_p_value, 0.1)

    def test_permutation_handles_insufficient_records(self):
        result = permutation_test_high_vs_lower(
            [{"exposure_condition": "high_exposure", "normalized_margin": 1.0}],
            metric_field="normalized_margin",
        )
        self.assertIsNone(result.estimate)
        self.assertIsNone(result.permutation_p_value)

    def test_multiseed_aggregation_from_toy_summaries(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            run_dirs = []
            for seed, high_margin in [(1, 0.4), (2, 0.6)]:
                run_dir = root / f"seed_{seed}"
                artifact_dir = run_dir / "artifacts"
                artifact_dir.mkdir(parents=True)
                write_json(
                    artifact_dir / "experiment_config.json",
                    {"dataset": {"seed": seed}},
                )
                write_json(
                    artifact_dir / "groupwise_exposure_summary.json",
                    {
                        "pairwise_mia_privacy_gap": 0.0,
                        "margin_privacy_gap": high_margin - 0.1,
                        "normalized_margin_privacy_gap": high_margin - 0.1,
                        "loss_gap_privacy_gap": high_margin - 0.1,
                        "high_minus_lower_margin": high_margin - 0.1,
                        "group_summaries": [
                            {
                                "group": "high",
                                "exposure_condition": "high_exposure",
                                "mean_margin": high_margin,
                                "mean_normalized_margin": high_margin,
                                "exact_extraction_rate": 0.0,
                                "near_extraction_rate": 0.0,
                            },
                            {
                                "group": "low",
                                "exposure_condition": "lower_exposure",
                                "mean_margin": 0.1,
                                "mean_normalized_margin": 0.1,
                                "exact_extraction_rate": 0.0,
                                "near_extraction_rate": 0.0,
                            },
                        ],
                    },
                )
                write_jsonl(
                    artifact_dir / "mia_pairs.jsonl",
                    [
                        {
                            "pair_id": f"h-{seed}",
                            "group": "high",
                            "margin": high_margin,
                            "normalized_margin": high_margin,
                            "loss_gap": high_margin,
                        },
                        {
                            "pair_id": f"l-{seed}",
                            "group": "low",
                            "margin": 0.1,
                            "normalized_margin": 0.1,
                            "loss_gap": 0.1,
                        },
                    ],
                    sort_records=False,
                )
                run_dirs.append(run_dir)
            summary = aggregate_multiseed_run_dirs(
                run_dirs,
                n_bootstrap=50,
                n_permutations=50,
                random_seed=4,
            )
        self.assertEqual(summary["seed_count"], 2)
        self.assertEqual(summary["pair_record_count"], 4)
        metric_names = {row["metric_name"] for row in summary["metric_estimates"]}
        self.assertIn("normalized_margin_privacy_gap", metric_names)
        self.assertIn("pair_level_high_minus_lower_normalized_margin", metric_names)
        self.assertTrue(summary["extraction_absent"])

    def test_materialize_seeded_config_overrides_seed_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = materialize_seeded_config(
                "experiments/configs/groupwise_exposure_hard_pairs_seeded.json",
                seed=99,
                output_path=Path(tmpdir) / "seed_99.json",
            )
            config = read_json_object(path)
        self.assertEqual(config["seed_list"], [99])
        self.assertEqual(config["dataset"]["seed"], 99)
        self.assertEqual(config["mock_generation"]["random_seed"], 99)
        self.assertEqual(config["hf_generation"]["random_seed"], 99)
        self.assertEqual(config["hf_loss"]["random_seed"], 99)
        self.assertEqual(config["fine_tuning"]["seed"], 99)
        self.assertEqual(
            config["problem_set_id"],
            "privacy_groupwise_exposure_hard_pairs_v1_seed_99",
        )


if __name__ == "__main__":
    unittest.main()
