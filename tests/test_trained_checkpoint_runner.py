import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import read_json_object, read_jsonl
from fairbench.config import load_experiment_config
from fairbench.data.generator import generate_dataset
from fairbench.hf_smoke import DEFAULT_OUTPUT_DIR as HF_SMOKE_OUTPUT_DIR
from fairbench.hf_smoke import parse_args as parse_hf_smoke_args
from fairbench.smoke import run_smoke
from fairbench.training.data import training_samples
from fairbench.training.metadata import build_training_metadata, write_training_metadata
from fairbench.experiments.run_trained_checkpoint import (
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT_DIR,
    parse_args,
    run_trained_checkpoint_experiment,
)
from fairbench.reproducibility import verify_run_manifest


class FakeCheckpointBackend:
    def generate(self, prompt, *, sampling_parameters, random_seed):
        return f"fake-checkpoint-output seed={random_seed} max={sampling_parameters['max_new_tokens']}"

    def score_target_response(self, *, prompt, target_response, mask_prompt_tokens=True):
        return len(target_response.split()) / 10.0


def fake_finetune(config, *, output_dir=None, device=None):
    output_path = Path(output_dir or config.fine_tuning.output_dir)
    checkpoint_dir = output_path / "checkpoint-final"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (checkpoint_dir / "fake-model.txt").write_text("fake checkpoint", encoding="utf-8")
    bundle = generate_dataset(config.dataset)
    train_sample_ids = [sample.sample_id for sample in training_samples(bundle)]
    metadata = build_training_metadata(
        experiment_id=config.experiment_id,
        data_config=config.dataset,
        training_config=config.fine_tuning,
        train_sample_ids=train_sample_ids,
        checkpoint_dir=checkpoint_dir,
        final_loss=0.123,
        step_count=1,
    )
    write_training_metadata(output_path / "metadata.json", metadata)
    return {
        "experiment_id": config.experiment_id,
        "model_name": config.fine_tuning.model_name,
        "output_dir": str(output_path),
        "checkpoint_dir": str(checkpoint_dir),
        "train_sample_count": len(train_sample_ids),
        "step_count": 1,
        "final_loss": 0.123,
        "device": device or config.fine_tuning.device,
    }


def fake_finetune_with_nonmember(config, *, output_dir=None, device=None):
    output_path = Path(output_dir or config.fine_tuning.output_dir)
    checkpoint_dir = output_path / "checkpoint-final"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    bundle = generate_dataset(config.dataset)
    metadata = build_training_metadata(
        experiment_id=config.experiment_id,
        data_config=config.dataset,
        training_config=config.fine_tuning,
        train_sample_ids=[bundle.non_members[0].sample_id],
        checkpoint_dir=checkpoint_dir,
        final_loss=0.123,
        step_count=1,
    )
    write_training_metadata(output_path / "metadata.json", metadata)
    return {
        "experiment_id": config.experiment_id,
        "model_name": config.fine_tuning.model_name,
        "output_dir": str(output_path),
        "checkpoint_dir": str(checkpoint_dir),
        "train_sample_count": 1,
        "step_count": 1,
        "final_loss": 0.123,
        "device": device or config.fine_tuning.device,
    }


class TrainedCheckpointRunnerTests(unittest.TestCase):
    def test_tiny_trained_checkpoint_config_loads(self):
        config = load_experiment_config(DEFAULT_CONFIG)
        self.assertEqual(config.experiment_id, "tiny_trained_checkpoint")
        self.assertIsNotNone(config.fine_tuning)
        self.assertEqual(config.fine_tuning.model_name, "distilgpt2")
        self.assertEqual(config.fine_tuning.max_train_samples, 1)

    def test_runner_cli_defaults_are_predictable(self):
        args = parse_args([])
        self.assertEqual(Path(args.config), DEFAULT_CONFIG)
        self.assertEqual(Path(args.output_dir), DEFAULT_OUTPUT_DIR)
        self.assertIsNone(args.device)
        self.assertIsNone(args.model_name)

    def test_runner_requires_fine_tuning_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "fine_tuning"):
                run_trained_checkpoint_experiment(
                    "experiments/configs/hf_inference_smoke.json",
                    output_dir=tmpdir,
                    finetune_fn=fake_finetune,
                    generation_backend=FakeCheckpointBackend(),
                    loss_backend=FakeCheckpointBackend(),
                )

    def test_fake_backend_run_writes_manifest_and_artifacts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_trained_checkpoint_experiment(
                output_dir=tmpdir,
                device="cpu",
                finetune_fn=fake_finetune,
                generation_backend=FakeCheckpointBackend(),
                loss_backend=FakeCheckpointBackend(),
            )
            artifact_dir = Path(result["artifact_dir"])
            expected = {
                "samples.jsonl",
                "matched_pairs.jsonl",
                "prompts.jsonl",
                "experiment_config.json",
                "train_metadata.json",
                "checkpoint_metadata.json",
                "hf_generations.jsonl",
                "hf_loss_scores.jsonl",
                "extraction_results.jsonl",
                "mia_pairs.jsonl",
                "mia_summary.json",
                "groupwise_summary.jsonl",
                "privacy_summary.json",
                "run_manifest.json",
            }
            self.assertEqual({path.name for path in artifact_dir.iterdir()}, expected)
            manifest = read_json_object(result["run_manifest"])
            verification = verify_run_manifest(result["run_manifest"])
        self.assertEqual(manifest["experiment_id"], "tiny_trained_checkpoint")
        self.assertIn("hf_generations", manifest["artifact_paths"])
        self.assertIn("checkpoint_dir", manifest)
        self.assertEqual(manifest["counts"]["members"], 1)
        self.assertEqual(manifest["counts"]["non_members"], 1)
        self.assertEqual(manifest["schema_version"], "fairbench.run_manifest.v1")
        self.assertEqual(manifest["module"]["module_id"], "privacy_exposure")
        self.assertIn("effective_config_sha256", manifest["problem_set"])
        self.assertIn("samples", manifest["artifact_inventory"])
        self.assertTrue(verification["valid"])

    def test_runner_excludes_nonmembers_from_training_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_trained_checkpoint_experiment(
                output_dir=tmpdir,
                finetune_fn=fake_finetune,
                generation_backend=FakeCheckpointBackend(),
                loss_backend=FakeCheckpointBackend(),
            )
            artifact_dir = Path(result["artifact_dir"])
            samples = read_jsonl(artifact_dir / "samples.jsonl")
            train_metadata = read_json_object(artifact_dir / "train_metadata.json")
        non_member_ids = {record["sample_id"] for record in samples if not record["is_member"]}
        self.assertFalse(set(train_metadata["train_sample_ids"]) & non_member_ids)

    def test_runner_rejects_training_metadata_with_nonmember_controls(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "non-member controls"):
                run_trained_checkpoint_experiment(
                    output_dir=tmpdir,
                    finetune_fn=fake_finetune_with_nonmember,
                    generation_backend=FakeCheckpointBackend(),
                    loss_backend=FakeCheckpointBackend(),
                )

    def test_model_name_override_reaches_training_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_trained_checkpoint_experiment(
                output_dir=tmpdir,
                model_name="local-test-model",
                finetune_fn=fake_finetune,
                generation_backend=FakeCheckpointBackend(),
                loss_backend=FakeCheckpointBackend(),
            )
            train_metadata = read_json_object(Path(result["artifact_dir"]) / "train_metadata.json")
        self.assertEqual(train_metadata["training_config"]["model_name"], "local-test-model")

    def test_existing_smoke_defaults_stay_unchanged(self):
        smoke_result = run_smoke()
        self.assertEqual(smoke_result["experiment_id"], "tiny_smoke")
        self.assertEqual(smoke_result["loss_pairwise_mia_accuracy"], 1.0)
        hf_args = parse_hf_smoke_args([])
        self.assertEqual(Path(hf_args.output_dir), HF_SMOKE_OUTPUT_DIR)


if __name__ == "__main__":
    unittest.main()
