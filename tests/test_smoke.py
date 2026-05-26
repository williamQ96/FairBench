import unittest

from fairbench.smoke import run_smoke


class SmokeTests(unittest.TestCase):
    def test_tiny_smoke_pipeline_runs_without_training(self):
        result = run_smoke()
        self.assertGreater(result["member_count"], 0)
        self.assertEqual(result["member_count"], result["non_member_count"])
        self.assertGreaterEqual(result["exact_or_near_extractions"], 1)
        self.assertEqual(result["pairwise_mia_accuracy"], 1.0)
        self.assertGreaterEqual(result["privacy_gap"], 0.0)


if __name__ == "__main__":
    unittest.main()
