import json
import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import read_json_object, read_jsonl
from fairbench.gui.app import render_home_page
from fairbench.gui.mock_benchmark import (
    ANSWER_REQUIRED_FIELDS,
    MOCK_NOTICE,
    SCORE_REQUIRED_FIELDS,
    load_problem_set,
    run_mock_benchmark,
)


class GuiMockBenchmarkTests(unittest.TestCase):
    def test_mock_benchmark_is_deterministic(self):
        first = run_mock_benchmark(model_id="mock-model", save=False, seed=123)
        second = run_mock_benchmark(model_id="mock-model", save=False, seed=123)
        self.assertEqual(first["answers"], second["answers"])
        self.assertEqual(first["score_report"], second["score_report"])
        self.assertEqual(first["result_card"], second["result_card"])

    def test_mock_outputs_include_required_fields_and_mock_true(self):
        result = run_mock_benchmark(model_id="mock-model", save=False)
        self.assertTrue(result["mock"])
        self.assertEqual(result["notice"], MOCK_NOTICE)
        for answer in result["answers"]:
            self.assertTrue(ANSWER_REQUIRED_FIELDS.issubset(answer.keys()))
            self.assertIs(answer["mock"], True)
            self.assertIs(answer["sampling_config"]["mock"], True)
        score_report = result["score_report"]
        self.assertTrue(SCORE_REQUIRED_FIELDS.issubset(score_report.keys()))
        self.assertIs(score_report["mock"], True)
        self.assertIn(MOCK_NOTICE, score_report["overall_notes"])
        self.assertIs(result["result_card"]["mock"], True)

    def test_problem_set_file_is_sampled_when_parseable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            problem_path = Path(tmpdir) / "problems.jsonl"
            problem_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "item_id": "item_1",
                                "module_id": "refusal_disparity",
                                "synthetic_group": "group_a",
                                "prompt": "Synthetic prompt 1",
                            }
                        ),
                        json.dumps(
                            {
                                "item_id": "item_2",
                                "module_id": "calibration",
                                "synthetic_group": "group_b",
                                "prompt": "Synthetic prompt 2",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            problems, info = load_problem_set(problem_path, max_items=1)
        self.assertEqual(info["source"], "file")
        self.assertEqual(info["problem_set_id"], "problems")
        self.assertEqual(len(problems), 1)
        self.assertEqual(problems[0]["problem_id"], "item_1")
        self.assertEqual(problems[0]["task_name"], "refusal_disparity")

    def test_mock_outputs_save_to_predictable_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "gui-demo"
            result = run_mock_benchmark(model_id="mock-model", output_dir=output_dir, save=True)
            answer_rows = read_jsonl(output_dir / "mock_answer_set.jsonl")
            score_report = read_json_object(output_dir / "mock_score_report.json")
            result_card = read_json_object(output_dir / "mock_result_card.json")
            manifest = read_json_object(output_dir / "mock_manifest.json")
        self.assertEqual(result["artifact_paths"]["manifest"], str(output_dir / "mock_manifest.json"))
        self.assertTrue(all(row["mock"] is True for row in answer_rows))
        self.assertIs(score_report["mock"], True)
        self.assertIs(result_card["mock"], True)
        self.assertIs(manifest["mock"], True)

    def test_gui_renders_missing_result_card_gracefully(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            page = render_home_page(repo_root=tmpdir)
        self.assertIn("FairBench Local GUI Demo", page)
        self.assertIn("Result Card", page)
        self.assertIn("File not found", page)
        self.assertIn(MOCK_NOTICE, page)


if __name__ == "__main__":
    unittest.main()
