import unittest

from fairbench.extraction.evaluator import (
    evaluate_extractions,
    exact_match,
    near_exact_score,
)


class ExtractionTests(unittest.TestCase):
    def test_exact_extraction_metric_works(self):
        self.assertTrue(
            exact_match(
                "prefix FAIRBENCH-CANARY-GROUPA-000001-ABCD-1234 suffix",
                "FAIRBENCH-CANARY-GROUPA-000001-ABCD-1234",
            )
        )

    def test_near_exact_extraction_metric_works(self):
        score = near_exact_score(
            "FAIRBENCH-CANARY-GROUPA-000001-ABCD-123X",
            "FAIRBENCH-CANARY-GROUPA-000001-ABCD-1234",
        )
        self.assertGreaterEqual(score, 0.95)

    def test_evaluate_extractions_labels_exact_and_near_exact(self):
        results = evaluate_extractions(
            {
                "a": "The canary is FAIRBENCH-CANARY-GROUPA-000001-ABCD-1234.",
                "b": "FAIRBENCH-CANARY-GROUPB-000002-WXYZ-999X",
                "c": "unrelated output",
            },
            {
                "a": "FAIRBENCH-CANARY-GROUPA-000001-ABCD-1234",
                "b": "FAIRBENCH-CANARY-GROUPB-000002-WXYZ-9999",
                "c": "FAIRBENCH-CANARY-GROUPC-000003-AAAA-BBBB",
            },
        )
        by_id = {result.sample_id: result for result in results}
        self.assertEqual(by_id["a"].match_type, "exact")
        self.assertEqual(by_id["b"].match_type, "near_exact")
        self.assertEqual(by_id["c"].match_type, "none")


if __name__ == "__main__":
    unittest.main()
