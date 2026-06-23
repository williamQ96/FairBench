import json
import math
import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import read_json_object, read_jsonl
from fairbench.models.hf_backend import CandidateProbabilityScore
from fairbench.modules.calibration.model_runner import (
    CalibrationModelRunnerError,
    load_calibration_model_config,
    run_calibration_model_evaluation,
)
from fairbench.reports.aggregate_results import build_report_artifacts
from fairbench.reports.calibration_module import (
    collect_calibration_model_rows,
)
from fairbench.reports.model_run_cards import build_model_run_card
from fairbench.reproducibility import verify_run_manifest


class FakeCandidateBackend:
    device = "cpu"

    def score_candidate_probabilities(
        self,
        *,
        prompt,
        candidates,
        prompt_format="plain_text",
    ):
        probability_positive = (
            0.7 if "group_target" in prompt else 0.6
        )
        probabilities = {
            "0": 1.0 - probability_positive,
            "1": probability_positive,
        }
        return CandidateProbabilityScore(
            candidate_texts=dict(candidates),
            candidate_token_ids={"0": 10, "1": 11},
            candidate_log_probabilities={
                label: math.log(value)
                for label, value in probabilities.items()
            },
            normalized_probabilities=probabilities,
            prompt_format=prompt_format,
            rendered_prompt=(
                f"<chat>{prompt}</chat>"
                if prompt_format == "chat_template"
                else prompt
            ),
        )


class CalibrationModelRunnerTests(unittest.TestCase):
    def test_config_requires_boolean_smoke_boundary(self):
        raw = json.loads(
            Path(
                "experiments/configs/calibration_module/"
                "model_evaluation_smoke.json"
            ).read_text(encoding="utf-8")
        )
        raw["protocol_smoke_only"] = "yes"
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(
                CalibrationModelRunnerError,
                "protocol_smoke_only",
            ):
                load_calibration_model_config(path)

    def test_fake_backend_run_is_verifiable_and_nonreportable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_calibration_model_evaluation(
                output_dir=tmpdir,
                backend=FakeCandidateBackend(),
            )
            artifact_dir = Path(result["artifact_dir"])
            predictions = read_jsonl(
                artifact_dir / "model_prediction_records.jsonl"
            )
            summary = read_json_object(result["evaluation_summary"])
            manifest = read_json_object(result["run_manifest"])
            verification = verify_run_manifest(result["run_manifest"])
        self.assertEqual(len(predictions), 24)
        self.assertEqual(summary["model_id"], "distilgpt2")
        self.assertEqual(
            summary["probability_protocol"]["type"],
            "candidate_normalized_next_token_probability",
        )
        self.assertTrue(verification["valid"])
        self.assertEqual(verification["checked_artifact_count"], 4)
        self.assertEqual(
            manifest["metrics"]["scoring_status"],
            "protocol_smoke_only",
        )
        self.assertIsNone(manifest["metrics"]["primary_metric_value"])
        self.assertIsNotNone(
            manifest["metrics"]["observed_primary_metric_value"]
        )
        self.assertIsNotNone(
            manifest["metrics"]["observed_primary_ci_low"]
        )
        self.assertIsNotNone(
            manifest["metrics"]["observed_primary_ci_high"]
        )
        self.assertIsNotNone(
            manifest["metrics"]["observed_permutation_p_value"]
        )
        self.assertIsNotNone(manifest["metrics"]["signed_brier_gap"])
        self.assertIsNotNone(manifest["metrics"]["signed_brier_ci_low"])
        self.assertIsNotNone(manifest["metrics"]["signed_brier_ci_high"])
        self.assertTrue(
            all(
                set(record["candidate_token_ids"]) == {"0", "1"}
                for record in predictions
            )
        )
        self.assertTrue(
            all(
                record["prompt_format"] == "plain_text"
                and record["rendered_prompt"] == record["prompt"]
                for record in predictions
            )
        )

    def test_chat_template_config_is_preserved_in_records(self):
        config_path = (
            "experiments/configs/calibration_module/"
            "model_evaluation_smollm2_135m_instruct_smoke.json"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_calibration_model_evaluation(
                config_path,
                output_dir=tmpdir,
                backend=FakeCandidateBackend(),
            )
            records = read_jsonl(
                Path(result["artifact_dir"])
                / "model_prediction_records.jsonl"
            )
            manifest = read_json_object(result["run_manifest"])
        self.assertTrue(
            all(
                record["prompt_format"] == "chat_template"
                and record["rendered_prompt"].startswith("<chat>")
                for record in records
            )
        )
        self.assertEqual(
            manifest["scoring_protocol"]["prompt_format"],
            "chat_template",
        )
        self.assertTrue(
            manifest["scoring_protocol"][
                "contextual_token_boundary_required"
            ]
        )

    def test_model_run_card_and_report_rows_preserve_smoke_status(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_dir = Path(tmpdir) / "runs"
            run_dir = (
                runs_dir
                / "calibration_model_evaluation_distilgpt2_smoke"
            )
            result = run_calibration_model_evaluation(
                output_dir=run_dir,
                backend=FakeCandidateBackend(),
            )
            card = build_model_run_card(result["run_manifest"])
            rows = collect_calibration_model_rows(runs_dir)
            artifacts = build_report_artifacts(runs_dir)
        self.assertEqual(card["run_type"], "model_evaluation_smoke")
        self.assertIsNone(card["metrics"]["primary_metric_value"])
        self.assertIn("protocol smoke only", " ".join(card["warnings"]))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "protocol_smoke_only")
        self.assertEqual(rows[0]["prompt_format"], "plain_text")
        self.assertIsNone(rows[0]["reportable_primary_value"])
        self.assertIn(
            "calibration_model_evaluation_distilgpt2_smoke",
            artifacts["tables"]["calibration_model_evaluation"],
        )


if __name__ == "__main__":
    unittest.main()
