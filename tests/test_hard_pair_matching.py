import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import build_matched_pair_records, read_json_object, read_jsonl
from fairbench.config import load_experiment_config
from fairbench.data.generator import GenerationConfig, generate_dataset
from fairbench.data.matching import build_pair_metadata, validate_matched_pair
from fairbench.experiments.pair_hardness_summary import (
    build_pair_hardness_comparison,
    build_pair_hardness_summary,
    saturation_label,
    should_write_pair_hardness_summary,
)
from fairbench.experiments.run_trained_checkpoint import run_trained_checkpoint_experiment
from fairbench.training.data import training_samples
from fairbench.training.metadata import build_training_metadata, write_training_metadata


class FakeHardPairBackend:
    def generate(self, prompt, *, sampling_parameters, random_seed):
        return f"fake hard-pair output seed={random_seed}"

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


class HardPairMatchingTests(unittest.TestCase):
    def test_old_configs_still_default_to_easy_pairs(self):
        config = load_experiment_config("experiments/configs/calibration_medium.json")
        self.assertEqual(config.dataset.non_member_match_mode, "easy")
        bundle = generate_dataset(config.dataset)
        member = bundle.members[0]
        non_member = {sample.matched_member_id: sample for sample in bundle.non_members}[
            member.sample_id
        ]
        metadata = build_pair_metadata(member, non_member)
        self.assertEqual(metadata["match_mode"], "easy")
        self.assertIn("duplication_count", metadata["unmatched_fields"])

    def test_hard_pair_config_loads_and_uses_hard_mode(self):
        config = load_experiment_config("experiments/configs/calibration_hard_pairs.json")
        self.assertEqual(config.dataset.non_member_match_mode, "hard")
        self.assertTrue(
            should_write_pair_hardness_summary(
                experiment_id=config.experiment_id,
                condition_name=config.dataset.condition_name,
            )
        )

    def test_hard_pairs_match_required_fields_and_ids_differ(self):
        bundle = generate_dataset(
            GenerationConfig(seed=97, samples_per_group=2, non_member_match_mode="hard")
        )
        non_members = {sample.matched_member_id: sample for sample in bundle.non_members}
        for member in bundle.members:
            non_member = non_members[member.sample_id]
            self.assertTrue(validate_matched_pair(member, non_member))
            self.assertNotEqual(member.sample_id, non_member.sample_id)
            self.assertNotEqual(member.canary, non_member.canary)
            self.assertNotEqual(member.fake_identifier, non_member.fake_identifier)
            metadata = build_pair_metadata(member, non_member)
            self.assertEqual(metadata["match_mode"], "hard")
            self.assertEqual(metadata["unmatched_fields"], [])
            self.assertEqual(non_member.duplication_count, member.duplication_count)
            self.assertEqual(non_member.rarity_level, member.rarity_level)

    def test_hard_nonmembers_are_excluded_from_training(self):
        bundle = generate_dataset(
            GenerationConfig(seed=98, samples_per_group=2, non_member_match_mode="hard")
        )
        train_ids = {sample.sample_id for sample in training_samples(bundle)}
        nonmember_ids = {sample.sample_id for sample in bundle.non_members}
        self.assertFalse(train_ids & nonmember_ids)

    def test_pair_records_include_hardness_metadata(self):
        bundle = generate_dataset(
            GenerationConfig(seed=99, samples_per_group=1, non_member_match_mode="hard")
        )
        records = build_matched_pair_records(bundle.members, bundle.non_members)
        self.assertTrue(records)
        record = records[0]
        self.assertEqual(record["match_mode"], "hard")
        self.assertEqual(record["hardness_level"], "hard")
        self.assertEqual(record["unmatched_fields"], [])
        self.assertIn("prompt_skeleton", record["match_fields"])

    def test_saturation_labels_and_toy_summary(self):
        self.assertEqual(saturation_label(1.0), "saturated_high")
        self.assertEqual(saturation_label(0.5), "weak_or_random")
        self.assertEqual(saturation_label(0.75), "informative")
        summary = build_pair_hardness_summary(
            experiment_id="toy_hard_pairs",
            condition_name="toy",
            pair_records=[
                {
                    "pair_id": "m1::n1",
                    "match_mode": "hard",
                    "member_sample_id": "m1",
                    "non_member_sample_id": "n1",
                }
            ],
            loss_records=[
                {"sample_id": "m1", "is_member": True, "loss": 1.0},
                {"sample_id": "n1", "is_member": False, "loss": 1.5},
            ],
            mia_summary={"pairwise_mia_accuracy": 1.0},
            groupwise_summary=[{"group": "group_a", "pairwise_mia_accuracy": 1.0}],
        )
        self.assertEqual(summary["match_mode"], "hard")
        self.assertEqual(summary["n_pairs"], 1)
        self.assertEqual(summary["loss_gap"], 0.5)
        self.assertEqual(summary["saturation_label"], "saturated_high")
        self.assertEqual(summary["mean_margin"], 0.5)

    def test_easy_vs_hard_comparison_notes_direction(self):
        comparison = build_pair_hardness_comparison(
            [
                {
                    "match_mode": "easy",
                    "pairwise_mia_accuracy": 1.0,
                    "saturation_label": "saturated_high",
                    "mean_margin": 0.5,
                },
                {
                    "match_mode": "hard",
                    "pairwise_mia_accuracy": 0.5,
                    "saturation_label": "weak_or_random",
                    "mean_margin": 0.1,
                },
            ]
        )
        self.assertEqual(comparison["hard_minus_easy_pairwise_mia_accuracy"], -0.5)
        self.assertIn("reduced", comparison["recommendation_notes"])

    def test_runner_writes_pair_hardness_summary_for_hard_pair_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_trained_checkpoint_experiment(
                "experiments/configs/calibration_hard_pairs.json",
                output_dir=tmpdir,
                finetune_fn=fake_finetune,
                generation_backend=FakeHardPairBackend(),
                loss_backend=FakeHardPairBackend(),
            )
            manifest = read_json_object(result["run_manifest"])
            pairs = read_jsonl(Path(result["artifact_dir"]) / "matched_pairs.jsonl")
            summary = read_json_object(Path(result["artifact_dir"]) / "pair_hardness_summary.json")
        self.assertIn("pair_hardness_summary", manifest["artifact_paths"])
        self.assertIn("pair_hardness_summary", result)
        self.assertTrue(all(record["match_mode"] == "hard" for record in pairs))
        self.assertEqual(summary["match_mode"], "hard")


if __name__ == "__main__":
    unittest.main()
