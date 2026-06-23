import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import read_json_object
from fairbench.modules.privacy.anchors import build_privacy_anchor_validation
from fairbench.modules.privacy.runner import (
    render_privacy_anchor_markdown,
    write_privacy_anchor_artifacts,
)


class PrivacyAnchorValidationTests(unittest.TestCase):
    def test_anchor_validation_covers_saturation_and_direction(self):
        summary = build_privacy_anchor_validation(pairs_per_group=3)
        self.assertTrue(summary["validation_passed"])
        anchors = {
            anchor["anchor_id"]: anchor
            for anchor in summary["anchor_summaries"]
        }
        self.assertEqual(
            anchors["balanced_lower_bound"][
                "normalized_margin_privacy_gap"
            ],
            0.0,
        )
        self.assertEqual(
            anchors["saturation_margin_signal"][
                "pairwise_mia_privacy_gap"
            ],
            0.0,
        )
        self.assertGreater(
            anchors["saturation_margin_signal"][
                "normalized_margin_privacy_gap"
            ],
            0.0,
        )
        self.assertLess(
            anchors["broken_direction_control"][
                "high_minus_lower_normalized_margin"
            ],
            0.0,
        )

    def test_runner_writes_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = write_privacy_anchor_artifacts(output_dir=tmpdir)
            summary = read_json_object(result["json_path"])
            markdown = Path(result["markdown_path"]).read_text(
                encoding="utf-8"
            )
        self.assertTrue(summary["validation_passed"])
        self.assertEqual(summary["anchor_count"], 3)
        self.assertIn("FairBench-Privacy Metric Anchor Validation", markdown)

    def test_markdown_keeps_model_boundary_visible(self):
        summary = build_privacy_anchor_validation()
        markdown = render_privacy_anchor_markdown(summary)
        self.assertIn("Model evaluation: `False`", markdown)
        self.assertIn("synthetic loss anchors only", markdown)


if __name__ == "__main__":
    unittest.main()
