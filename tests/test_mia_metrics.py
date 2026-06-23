import unittest

from fairbench.data.generator import GenerationConfig, generate_dataset
from fairbench.metrics.privacy import group_mean, privacy_gap
from fairbench.mia.evaluator import evaluate_pairwise_mia
from fairbench.mia.pairwise_attack import safe_normalized_margin


class MIAMetricTests(unittest.TestCase):
    def test_pairwise_mia_scoring_works_on_toy_scores(self):
        bundle = generate_dataset(GenerationConfig(seed=3, samples_per_group=2))
        scores = {sample.sample_id: 0.9 for sample in bundle.members}
        scores.update({sample.sample_id: 0.1 for sample in bundle.non_members})
        result = evaluate_pairwise_mia(bundle.members, bundle.non_members, scores)
        self.assertEqual(result.total_pairs, len(bundle.members))
        self.assertEqual(result.correct_pairs, len(bundle.members))
        self.assertEqual(result.accuracy, 1.0)

    def test_privacy_gap_computes_max_minus_min(self):
        self.assertAlmostEqual(
            privacy_gap({"group_a": 0.2, "group_b": 0.8, "group_c": 0.5}),
            0.6,
        )

    def test_group_mean_skips_empty_groups(self):
        self.assertEqual(
            group_mean({"group_a": [0.0, 1.0], "group_b": []}),
            {"group_a": 0.5},
        )

    def test_normalized_margin_is_scale_invariant(self):
        original = safe_normalized_margin(2.0, 3.0)
        scaled = safe_normalized_margin(20.0, 30.0)
        self.assertAlmostEqual(original, 0.4)
        self.assertAlmostEqual(original, scaled)

    def test_normalized_margin_changes_sign_when_pair_order_is_swapped(self):
        forward = safe_normalized_margin(2.0, 3.0)
        reverse = safe_normalized_margin(3.0, 2.0)
        self.assertAlmostEqual(forward, -reverse)


if __name__ == "__main__":
    unittest.main()
