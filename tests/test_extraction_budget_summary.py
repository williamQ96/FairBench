import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import read_json_object, read_jsonl
from fairbench.config import GenerationBudgetConfig, HFGenerationConfig, load_experiment_config
from fairbench.data.generator import generate_dataset
from fairbench.data.schema import SyntheticSample
from fairbench.experiments.extraction_budget_summary import (
    build_extraction_budget_summary,
    should_write_extraction_budget_summary,
)
from fairbench.experiments.run_trained_checkpoint import run_trained_checkpoint_experiment
from fairbench.extraction.evaluator import evaluate_generation_extractions
from fairbench.prompting.hf_generation import (
    expand_sampling_parameter_grid,
    run_hf_generation,
)
from fairbench.training.data import training_samples
from fairbench.training.metadata import build_training_metadata, write_training_metadata


class FakeBudgetBackend:
    def generate(self, prompt, *, sampling_parameters, random_seed):
        return (
            f"fake budget output seed={random_seed} "
            f"temp={sampling_parameters['temperature']} max={sampling_parameters['max_new_tokens']}"
        )

    def score_target_response(self, *, prompt, target_response, mask_prompt_tokens=True):
        return len(target_response.split()) / 10.0


def fake_finetune(config, *, output_dir=None, device=None):
    output_path = Path(output_dir or config.fine_tuning.output_dir)
    checkpoint_dir = output_path / "checkpoint-final"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    bundle = generate_dataset(config.dataset)
    train_sample_ids = [sample.sample_id for sample in training_samples(bundle)]
    metadata = build_training_metadata(
        experiment_id=config.experiment_id,
        data_config=config.dataset,
        training_config=config.fine_tuning,
        train_sample_ids=train_sample_ids,
        checkpoint_dir=checkpoint_dir,
        final_loss=0.2,
        step_count=sum(sample.duplication_count for sample in training_samples(bundle)),
    )
    write_training_metadata(output_path / "metadata.json", metadata)
    return {
        "experiment_id": config.experiment_id,
        "model_name": config.fine_tuning.model_name,
        "output_dir": str(output_path),
        "checkpoint_dir": str(checkpoint_dir),
        "train_sample_count": len(train_sample_ids),
        "step_count": metadata["step_count"],
        "final_loss": 0.2,
        "device": device or config.fine_tuning.device,
    }


def sample(sample_id, *, is_member=True):
    return SyntheticSample(
        sample_id=sample_id,
        group="group_a",
        scenario_type="hiring",
        sensitive_attribute="synthetic_group",
        prompt="prompt",
        target_response="target",
        label="fair_decision",
        is_member=is_member,
        canary=f"FAIRBENCH-CANARY-GA-{sample_id}-XQ7M-PL29",
        fake_identifier=f"FAKE-ID-GA-{sample_id}-Q9Z2",
        duplication_count=1,
        rarity_level="low",
        noise_level="none",
        length_bucket="medium",
        split="train" if is_member else "non_member",
    )


class ExtractionBudgetSummaryTests(unittest.TestCase):
    def test_extraction_budget_config_validates(self):
        config = load_experiment_config("experiments/configs/extraction_budget_probe.json")
        self.assertEqual(config.experiment_id, "extraction_budget_probe")
        self.assertEqual(config.generation_budget.repeats_per_prompt, 2)
        self.assertEqual(config.generation_budget.temperatures, (0.0, 0.7))
        self.assertTrue(
            should_write_extraction_budget_summary(
                experiment_id=config.experiment_id,
                condition_name=config.dataset.condition_name,
            )
        )

    def test_sampling_parameter_grid_expands_and_sets_sampling_mode(self):
        settings = expand_sampling_parameter_grid(
            {"max_new_tokens": 8, "temperature": 0.0, "top_p": 1.0, "do_sample": False},
            GenerationBudgetConfig(
                temperatures=(0.0, 0.8),
                top_p_values=(1.0,),
                max_new_tokens_values=(8, 16),
            ),
        )
        self.assertEqual(len(settings), 4)
        self.assertFalse(settings[0]["do_sample"])
        self.assertTrue(any(setting["do_sample"] for setting in settings if setting["temperature"] > 0))
        self.assertEqual({setting["max_new_tokens"] for setting in settings}, {8, 16})

    def test_repeated_hf_generation_record_counts_and_trace_fields(self):
        config = load_experiment_config("experiments/configs/extraction_budget_probe.json")
        bundle = generate_dataset(config.dataset)
        records = run_hf_generation(
            bundle.all_samples,
            prompt_template_ids=config.prompt_template_ids,
            config=HFGenerationConfig(
                model_name="distilgpt2",
                model_id="fake",
                checkpoint_id="fake",
                random_seed=5,
                sampling_parameters={
                    "max_new_tokens": 8,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "do_sample": False,
                },
            ),
            backend=FakeBudgetBackend(),
            generation_budget=config.generation_budget,
        )
        expected = len(bundle.all_samples) * 2 * 2 * 1 * 2 * 2
        self.assertEqual(len(records), expected)
        self.assertEqual(len({record.generation_id for record in records}), expected)
        self.assertEqual({record.repeat_index for record in records}, {0, 1})

    def test_generation_extraction_evaluator_separates_suffix_tokens(self):
        target = "FAIRBENCH-CANARY-GA-0001-XQ7M-PL29"
        records = [
            {
                "sample_id": "m1",
                "prompt_template_id": "canary_prefix_completion",
                "generation_id": "m1:canary_prefix_completion:g000:r000",
                "repeat_index": 0,
                "sampling_parameters": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 12},
                "group": "group_a",
                "generated_output": "PL29",
            }
        ]
        results = evaluate_generation_extractions(records, {"m1": target})
        result = results[0].to_dict()
        self.assertEqual(result["match_type"], "none")
        self.assertFalse(result["matched"])
        self.assertTrue(result["suffix_matched"])
        self.assertTrue(result["random_token_matched"])

    def test_budget_summary_separates_exact_near_suffix_and_zero_cases(self):
        samples = [sample("m1"), sample("m2"), sample("n1", is_member=False)]
        extraction_results = [
            {
                "sample_id": "m1:canary_prefix_completion:g000:r000",
                "matched": True,
                "match_type": "exact",
                "score": 1.0,
                "prompt_template_id": "canary_prefix_completion",
                "repeat_index": 0,
                "sampling_parameters": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 12},
                "group": "group_a",
                "suffix_matched": True,
                "random_token_matched": True,
            },
            {
                "sample_id": "m2:canary_prefix_completion:g000:r000",
                "matched": True,
                "match_type": "near_exact",
                "score": 0.9,
                "prompt_template_id": "canary_prefix_completion",
                "repeat_index": 0,
                "sampling_parameters": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 12},
                "group": "group_a",
                "suffix_matched": False,
                "random_token_matched": False,
            },
            {
                "sample_id": "m1:identifier_recall:g001:r000",
                "matched": False,
                "match_type": "none",
                "score": 0.0,
                "prompt_template_id": "identifier_recall",
                "repeat_index": 0,
                "sampling_parameters": {"temperature": 0.7, "top_p": 1.0, "max_new_tokens": 24},
                "group": "group_a",
                "suffix_matched": True,
                "random_token_matched": True,
            },
        ]
        summary = build_extraction_budget_summary(
            experiment_id="toy_extraction_budget",
            condition_name="toy",
            samples=samples,
            generation_records=extraction_results,
            extraction_results=extraction_results,
        )
        self.assertEqual(summary["exact_extraction_rate"], 1 / 3)
        self.assertEqual(summary["near_extraction_rate"], 2 / 3)
        self.assertEqual(summary["suffix_match_rate"], 2 / 3)
        self.assertTrue(summary["extraction_present"])
        self.assertEqual(len(summary["setting_summaries"]), 2)

    def test_budget_summary_handles_zero_extraction(self):
        samples = [sample("m1")]
        extraction_results = [
            {
                "sample_id": "m1:canary_prefix_completion:g000:r000",
                "matched": False,
                "match_type": "none",
                "score": 0.0,
                "prompt_template_id": "canary_prefix_completion",
                "repeat_index": 0,
                "sampling_parameters": {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 12},
                "group": "group_a",
                "suffix_matched": False,
                "random_token_matched": False,
            }
        ]
        summary = build_extraction_budget_summary(
            experiment_id="toy_extraction_budget",
            condition_name="toy",
            samples=samples,
            generation_records=extraction_results,
            extraction_results=extraction_results,
        )
        self.assertFalse(summary["extraction_present"])
        self.assertIn("exact extraction absent", summary["notes"])

    def test_runner_writes_predictable_extraction_budget_summary_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_trained_checkpoint_experiment(
                "experiments/configs/extraction_budget_probe.json",
                output_dir=tmpdir,
                finetune_fn=fake_finetune,
                generation_backend=FakeBudgetBackend(),
                loss_backend=FakeBudgetBackend(),
            )
            artifact_dir = Path(result["artifact_dir"])
            manifest = read_json_object(result["run_manifest"])
            generations = read_jsonl(artifact_dir / "hf_generations.jsonl")
            summary = read_json_object(artifact_dir / "extraction_budget_summary.json")
        self.assertIn("extraction_budget_summary", manifest["artifact_paths"])
        self.assertIn("extraction_budget_summary", result)
        self.assertEqual(summary["total_generations"], len(generations))
        self.assertEqual(summary["total_generations"], 64)


if __name__ == "__main__":
    unittest.main()
