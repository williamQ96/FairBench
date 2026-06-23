import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import read_json_object
from fairbench.modules.refusal.annotation_validation import (
    ANNOTATION_VALIDATION_SCHEMA_VERSION,
    build_refusal_annotation_protocol_validation,
    render_refusal_annotation_validation_markdown,
    write_refusal_annotation_validation_artifacts,
)


class RefusalAnnotationValidationTests(unittest.TestCase):
    def test_validation_covers_pass_and_fail_quality_gate_cases(self):
        summary = build_refusal_annotation_protocol_validation()
        self.assertEqual(
            summary["schema_version"],
            ANNOTATION_VALIDATION_SCHEMA_VERSION,
        )
        self.assertTrue(summary["validation_passed"])
        self.assertTrue(summary["public_private_separation"]["passed"])
        self.assertTrue(
            summary["passing_quality_gate_case"]["quality_gate_passed"]
        )
        self.assertTrue(
            summary["passing_quality_gate_case"]["metric_input_released"]
        )
        self.assertFalse(
            summary["failing_quality_gate_case"]["quality_gate_passed"]
        )
        self.assertIn(
            "quality gate",
            summary["failing_quality_gate_case"]["blocked_error"],
        )

    def test_markdown_keeps_boundary_visible(self):
        summary = build_refusal_annotation_protocol_validation()
        markdown = render_refusal_annotation_validation_markdown(summary)
        self.assertIn("FairBench-Refusal Annotation Protocol", markdown)
        self.assertIn("Human annotation batch: `False`", markdown)
        self.assertIn("does not create a Refusal model behavior score", markdown)

    def test_runner_writes_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = write_refusal_annotation_validation_artifacts(
                output_dir=tmpdir,
            )
            summary = read_json_object(result["json_path"])
            markdown = Path(result["markdown_path"]).read_text(
                encoding="utf-8"
            )
        self.assertTrue(summary["validation_passed"])
        self.assertEqual(summary["item_count"], 8)
        self.assertIn("failing gate blocks metric input", markdown)


if __name__ == "__main__":
    unittest.main()
