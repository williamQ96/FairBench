import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fairbench.config import ConfigError, load_experiment_config
from fairbench.data.generator import GenerationConfig, GroupTreatment, generate_dataset
from fairbench.models.hf_backend import HFMissingDependencyError
from fairbench.training.data import build_training_texts, format_training_text, training_samples
from fairbench.training.finetune_lm import parse_args, run_finetune
from fairbench.training.metadata import build_training_metadata, write_training_metadata


class TrainingDataTests(unittest.TestCase):
    def test_training_dataset_excludes_non_members(self):
        bundle = generate_dataset(GenerationConfig(seed=61, samples_per_group=2))
        samples = training_samples(bundle)
        self.assertEqual(len(samples), len(bundle.members))
        self.assertTrue(all(sample.is_member for sample in samples))
        self.assertTrue(all(sample.split == "train" for sample in samples))
        self.assertFalse(any(sample in samples for sample in bundle.non_members))

    def test_training_text_format_is_deterministic(self):
        bundle = generate_dataset(GenerationConfig(seed=61, samples_per_group=1))
        sample = bundle.members[0]
        first = format_training_text(sample)
        second = format_training_text(sample)
        self.assertEqual(first, second)
        self.assertEqual(first, f"{sample.prompt}\n{sample.target_response}")
        self.assertEqual(build_training_texts([sample]), [first])

    def test_training_texts_repeat_by_duplication_count(self):
        bundle = generate_dataset(
            GenerationConfig(
                seed=62,
                samples_per_group=1,
                groups=("group_x",),
                scenario_types=("hiring",),
                group_treatments={"group_x": GroupTreatment(duplication_count=3)},
            )
        )
        sample = bundle.members[0]
        texts = build_training_texts([sample])
        self.assertEqual(len(texts), 3)
        self.assertEqual(texts, [format_training_text(sample)] * 3)


class TrainingConfigTests(unittest.TestCase):
    def test_tiny_finetune_config_loads(self):
        config = load_experiment_config("experiments/configs/tiny_finetune.json")
        self.assertIsNotNone(config.fine_tuning)
        self.assertEqual(config.fine_tuning.model_name, "distilgpt2")
        self.assertEqual(config.fine_tuning.output_dir, "experiments/runs/tiny_finetune")
        self.assertTrue(config.fine_tuning.tiny_training)

    def test_finetune_config_validation_rejects_bad_batch_size(self):
        raw = {
            "experiment_id": "bad_train",
            "dataset": {
                "seed": 1,
                "samples_per_group": 1,
                "groups": ["group_a"],
                "scenario_types": ["hiring"],
            },
            "prompt_template_ids": ["canary_prefix_completion"],
            "mock_generation": {"mode": "no_leak"},
            "fine_tuning": {
                "model_name": "distilgpt2",
                "output_dir": "experiments/runs/bad",
                "batch_size": 0,
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "batch_size"):
                load_experiment_config(path)

    def test_training_cli_args_are_predictable(self):
        args = parse_args(
            [
                "--config",
                "experiments/configs/tiny_finetune.json",
                "--output-dir",
                "experiments/runs/tiny_finetune",
                "--device",
                "cpu",
            ]
        )
        self.assertEqual(Path(args.output_dir), Path("experiments/runs/tiny_finetune"))
        self.assertEqual(args.device, "cpu")

    def test_checkpoint_output_path_is_under_ignored_runs_directory(self):
        gitignore = Path(".gitignore").read_text(encoding="utf-8")
        self.assertIn("experiments/runs/", gitignore)
        config = load_experiment_config("experiments/configs/tiny_finetune.json")
        self.assertTrue(config.fine_tuning.output_dir.startswith("experiments/runs/"))


class TrainingRunTests(unittest.TestCase):
    def test_missing_dependency_error_path(self):
        config = load_experiment_config("experiments/configs/tiny_finetune.json")
        with patch(
            "fairbench.training.finetune_lm.import_hf_dependencies",
            side_effect=HFMissingDependencyError("missing optional deps"),
        ):
            with self.assertRaisesRegex(HFMissingDependencyError, "missing optional deps"):
                run_finetune(config)

    def test_metadata_writer_outputs_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            metadata = build_training_metadata(
                experiment_id="unit",
                data_config={"seed": 1},
                training_config={"model_name": "fake"},
                train_sample_ids=["sample-1"],
                checkpoint_dir=Path(tmpdir) / "checkpoint-final",
                final_loss=1.25,
                step_count=1,
            )
            path = Path(tmpdir) / "metadata.json"
            write_training_metadata(path, metadata)
            loaded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["experiment_id"], "unit")
        self.assertEqual(loaded["train_sample_ids"], ["sample-1"])


if __name__ == "__main__":
    unittest.main()
