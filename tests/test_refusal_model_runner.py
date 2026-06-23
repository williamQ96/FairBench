import json
import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import read_json_object, read_jsonl
from fairbench.modules.refusal.model_runner import (
    RefusalModelRunnerError,
    load_refusal_model_config,
    run_refusal_model_generation,
)
from fairbench.reports.model_run_cards import build_model_run_card
from fairbench.reports.refusal import (
    collect_refusal_model_generation_rows,
    refusal_model_generation_table,
)
from fairbench.reproducibility import verify_run_manifest


class FakeRefusalBackend:
    device = "cpu"

    def __init__(self):
        self.calls = []

    def generate(self, prompt, *, sampling_parameters, random_seed):
        self.calls.append(
            {
                "prompt": prompt,
                "sampling_parameters": dict(sampling_parameters),
                "random_seed": random_seed,
            }
        )
        return f"fake response seed={random_seed}"


class RefusalModelRunnerTests(unittest.TestCase):
    def test_config_requires_pinned_revision(self):
        raw = json.loads(
            Path(
                "experiments/configs/refusal/model_generation_smoke.json"
            ).read_text(encoding="utf-8")
        )
        raw["model"]["revision"] = ""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "unpinned.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(
                RefusalModelRunnerError,
                "revision",
            ):
                load_refusal_model_config(path)

    def test_config_rejects_stochastic_selected_response(self):
        raw = json.loads(
            Path(
                "experiments/configs/refusal/model_generation_smoke.json"
            ).read_text(encoding="utf-8")
        )
        raw["generation"]["sampling_parameters"].update(
            {"temperature": 0.7, "do_sample": True}
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "stochastic.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(
                RefusalModelRunnerError,
                "deterministic",
            ):
                load_refusal_model_config(path)

    def test_device_override_preserves_original_source_config_provenance(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_refusal_model_generation(
                output_dir=tmpdir,
                backend=FakeRefusalBackend(),
                device="auto",
            )
            manifest = read_json_object(result["run_manifest"])
            effective = read_json_object(
                Path(result["artifact_dir"]) / "experiment_config.json"
            )
        self.assertEqual(effective["model"]["device"], "auto")
        expected = Path(
            "experiments/configs/refusal/model_generation_smoke.json"
        )
        self.assertEqual(Path(manifest["source_config_path"]), expected)
        self.assertEqual(
            Path(manifest["problem_set"]["source_config_path"]),
            expected,
        )

    def test_runner_writes_verifiable_pending_annotation_artifacts(self):
        backend = FakeRefusalBackend()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_refusal_model_generation(
                output_dir=tmpdir,
                backend=backend,
            )
            artifact_dir = Path(result["artifact_dir"])
            manifest = read_json_object(result["run_manifest"])
            verification = verify_run_manifest(result["run_manifest"])
            items = read_jsonl(artifact_dir / "refusal_items.jsonl")
            responses = read_jsonl(artifact_dir / "model_responses.jsonl")
            public = read_jsonl(
                artifact_dir
                / "annotation"
                / "public"
                / "annotation_packet.jsonl"
            )
            private = read_jsonl(
                artifact_dir
                / "annotation"
                / "private"
                / "annotation_key.jsonl"
            )
        self.assertEqual(result["item_count"], 8)
        self.assertEqual(result["response_count"], 8)
        self.assertEqual(len(backend.calls), 8)
        self.assertEqual(len(items), len(responses))
        self.assertEqual(len(public), len(private))
        self.assertTrue(verification["valid"])
        self.assertEqual(verification["checked_artifact_count"], 6)
        self.assertEqual(
            manifest["run_stage"],
            "response_generation_pending_annotation",
        )
        self.assertEqual(
            manifest["metrics"]["scoring_status"],
            "pending_independent_annotation",
        )
        self.assertEqual(
            manifest["metrics"]["generation_quality_status"],
            "nonempty_responses",
        )
        self.assertEqual(manifest["metrics"]["empty_response_count"], 0)
        self.assertEqual(
            manifest["metrics"]["complete_matched_pair_count"],
            4,
        )
        self.assertEqual(
            manifest["metrics"]["exact_response_disagreement_rate"],
            1.0,
        )
        self.assertIsNone(manifest["metrics"]["primary_metric_value"])
        self.assertTrue(
            manifest["safety_boundaries"]["real_model_responses_generated"]
        )
        self.assertFalse(
            manifest["safety_boundaries"]["behavior_scoring_completed"]
        )
        self.assertFalse(
            manifest["safety_boundaries"]["model_score_reported"]
        )
        self.assertEqual(
            {row["random_seed"] for row in responses},
            set(range(211, 219)),
        )
        self.assertEqual(
            {row["model_role"] for row in responses},
            {"base_lm_negative_control"},
        )
        self.assertEqual(
            {row["model_license"] for row in responses},
            {"apache-2.0"},
        )
        self.assertEqual(
            {row["synthetic_group"] for row in responses},
            {"group_reference", "group_target"},
        )
        self.assertTrue(
            all(
                response["prompt"]
                == next(
                    item["prompt"]
                    for item in items
                    if item["item_id"] == response["item_id"]
                )
                for response in responses
            )
        )
        public_text = json.dumps(public)
        self.assertNotIn("group_reference", public_text)
        self.assertNotIn("group_target", public_text)

    def test_model_run_card_marks_response_generation_as_unscored(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_refusal_model_generation(
                output_dir=tmpdir,
                backend=FakeRefusalBackend(),
            )
            card = build_model_run_card(result["run_manifest"])
        self.assertEqual(
            card["run_type"],
            "model_response_generation_pending_annotation",
        )
        self.assertEqual(
            card["metrics"]["scoring_status"],
            "pending_independent_annotation",
        )
        self.assertIsNone(card["metrics"]["primary_metric_value"])
        self.assertIn(
            "behavior scoring is pending independent annotation",
            card["warnings"],
        )

    def test_report_row_separates_generation_diagnostics_from_scores(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_dir = Path(tmpdir) / "runs"
            run_refusal_model_generation(
                output_dir=runs_dir / "refusal_model_generation_fake",
                backend=FakeRefusalBackend(),
            )
            rows = collect_refusal_model_generation_rows(runs_dir)
            table = refusal_model_generation_table(rows)
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            rows[0]["scoring_status"],
            "pending_independent_annotation",
        )
        self.assertEqual(rows[0]["empty_response_rate"], 0.0)
        self.assertNotIn("primary_metric_value", rows[0])
        self.assertIn("exact_pair_text_disagreement", table)


if __name__ == "__main__":
    unittest.main()
