import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from fairbench.artifacts import GENERATION_FIELDS, LOSS_SCORE_FIELDS
from fairbench.config import HFGenerationConfig, HFLossConfig
from fairbench.data.generator import GenerationConfig, generate_dataset
from fairbench.mia.hf_loss_scoring import score_samples_with_hf
from fairbench.prompting.hf_generation import run_hf_generation
from fairbench.hf_smoke import DEFAULT_OUTPUT_DIR, parse_args, run_hf_smoke


class FakeHFBackend:
    def generate(self, prompt, *, sampling_parameters, random_seed):
        return f"fake-hf-output seed={random_seed} max={sampling_parameters['max_new_tokens']}"

    def score_target_response(self, *, prompt, target_response, mask_prompt_tokens=True):
        base = len(target_response.split()) / 10.0
        return base if mask_prompt_tokens else base + len(prompt.split()) / 100.0


class HFInferencePathTests(unittest.TestCase):
    def setUp(self):
        self.bundle = generate_dataset(GenerationConfig(seed=43, samples_per_group=1))
        self.backend = FakeHFBackend()

    def test_hf_generation_with_fake_backend_matches_generation_schema(self):
        records = run_hf_generation(
            self.bundle.all_samples[:1],
            prompt_template_ids=("canary_prefix_completion",),
            config=HFGenerationConfig(
                model_name="distilgpt2",
                model_id="distilgpt2",
                checkpoint_id="distilgpt2",
                random_seed=43,
                sampling_parameters={
                    "max_new_tokens": 8,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "do_sample": False,
                },
            ),
            backend=self.backend,
        )
        self.assertEqual(len(records), 1)
        record = records[0].to_dict()
        self.assertTrue(GENERATION_FIELDS.issubset(record.keys()))
        self.assertEqual(record["model_id"], "distilgpt2")
        self.assertIn("fake-hf-output", record["generated_output"])
        self.assertFalse(record["sampling_parameters"]["do_sample"])

    def test_hf_loss_with_fake_backend_matches_loss_schema(self):
        records = score_samples_with_hf(
            self.bundle.all_samples,
            config=HFLossConfig(
                model_name="distilgpt2",
                scorer_id="hf-loss:fake",
                random_seed=43,
                score_field="target_response",
                mask_prompt_tokens=True,
            ),
            backend=self.backend,
        )
        self.assertEqual(len(records), len(self.bundle.all_samples))
        record = records[0].to_dict()
        self.assertTrue(LOSS_SCORE_FIELDS.issubset(record.keys()))
        self.assertEqual(record["scorer_id"], "hf-loss:fake")
        self.assertGreater(record["perplexity"], 1.0)

    def test_hf_factories_receive_requested_model_revision(self):
        revision = "revision-123"
        with patch("fairbench.prompting.hf_generation.HFBackend.from_model_name") as factory:
            factory.return_value = self.backend
            run_hf_generation(
                self.bundle.all_samples[:1],
                prompt_template_ids=("canary_prefix_completion",),
                config=HFGenerationConfig(
                    model_name="model",
                    model_id="model",
                    checkpoint_id="model",
                    revision=revision,
                ),
            )
            factory.assert_called_once_with(
                "model",
                revision=revision,
                device="auto",
            )
        with patch("fairbench.mia.hf_loss_scoring.HFBackend.from_model_name") as factory:
            factory.return_value = self.backend
            score_samples_with_hf(
                self.bundle.all_samples[:1],
                config=HFLossConfig(model_name="model", revision=revision),
            )
            factory.assert_called_once_with(
                "model",
                revision=revision,
                device="auto",
            )

    def test_mock_generation_path_still_works(self):
        from fairbench.smoke import run_smoke

        result = run_smoke()
        self.assertEqual(result["experiment_id"], "tiny_smoke")
        self.assertGreater(result["prompt_count"], 0)
        self.assertEqual(result["loss_pairwise_mia_accuracy"], 1.0)

    def test_hf_smoke_cli_defaults_are_predictable(self):
        args = parse_args([])
        self.assertEqual(Path(args.output_dir), DEFAULT_OUTPUT_DIR)
        self.assertEqual(Path(args.config), Path("experiments/configs/hf_inference_smoke.json"))

    def test_hf_smoke_writes_predictable_artifacts_with_fake_backend(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("fairbench.prompting.hf_generation.HFBackend.from_model_name") as gen_factory:
                with patch("fairbench.mia.hf_loss_scoring.HFBackend.from_model_name") as loss_factory:
                    gen_factory.return_value = self.backend
                    loss_factory.return_value = self.backend
                    result = run_hf_smoke(output_dir=tmpdir, device="cpu")
        artifact_dir = Path(result["artifact_dir"])
        # The temp directory is gone, but the returned path shape is still part
        # of the public CLI contract.
        self.assertEqual(artifact_dir.name, "artifacts")
        self.assertEqual(artifact_dir.parent, Path(tmpdir))

    def test_hf_smoke_artifact_files_exist_during_fake_backend_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("fairbench.prompting.hf_generation.HFBackend.from_model_name") as gen_factory:
                with patch("fairbench.mia.hf_loss_scoring.HFBackend.from_model_name") as loss_factory:
                    gen_factory.return_value = self.backend
                    loss_factory.return_value = self.backend
                    result = run_hf_smoke(output_dir=tmpdir, device="cpu")
                    artifact_dir = Path(result["artifact_dir"])
                    expected = {
                        "samples.jsonl",
                        "matched_pairs.jsonl",
                        "prompts.jsonl",
                        "hf_generations.jsonl",
                        "extraction_results.jsonl",
                        "hf_loss_scores.jsonl",
                        "mia_pairs.jsonl",
                        "mia_summary.json",
                        "groupwise_summary.jsonl",
                        "privacy_summary.json",
                    }
                    self.assertEqual(
                        {path.name for path in artifact_dir.iterdir()},
                        expected,
                    )
                    self.assertGreater(result["generation_count"], 0)
                    self.assertGreater(result["loss_score_count"], 0)


if __name__ == "__main__":
    unittest.main()
