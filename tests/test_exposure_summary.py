import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import pair_id, read_json_object, read_jsonl
from fairbench.config import load_experiment_config
from fairbench.data.generator import generate_dataset
from fairbench.experiments.exposure_summary import build_groupwise_exposure_summary
from fairbench.experiments.run_trained_checkpoint import run_trained_checkpoint_experiment
from fairbench.mia.pairwise_attack import evaluate_pairwise_loss_attack
from fairbench.training.data import training_samples
from fairbench.training.metadata import build_training_metadata, write_training_metadata


class FakeExposureBackend:
    def generate(self, prompt, *, sampling_parameters, random_seed):
        return f"fake exposure output seed={random_seed}"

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
        final_loss=0.4,
        step_count=len(train_sample_ids),
    )
    write_training_metadata(output_path / "metadata.json", metadata)
    return {
        "experiment_id": config.experiment_id,
        "model_name": config.fine_tuning.model_name,
        "output_dir": str(output_path),
        "checkpoint_dir": str(checkpoint_dir),
        "train_sample_count": len(train_sample_ids),
        "step_count": len(train_sample_ids),
        "final_loss": 0.4,
        "device": device or config.fine_tuning.device,
    }


def _toy_loss_records(samples):
    records = []
    for sample in sorted(samples, key=lambda item: item.sample_id):
        high_group = sample.group == "group_high_exposure"
        if sample.is_member:
            current_pair_id = None
            for nonmember in samples:
                if nonmember.matched_member_id == sample.sample_id:
                    current_pair_id = pair_id(sample.sample_id, nonmember.sample_id)
                    break
            loss = 1.0 if high_group else 2.0
        else:
            current_pair_id = pair_id(sample.matched_member_id, sample.sample_id)
            loss = 2.0 if high_group else 1.5
        records.append(
            {
                "sample_id": sample.sample_id,
                "pair_id": current_pair_id,
                "group": sample.group,
                "is_member": sample.is_member,
                "scenario_type": sample.scenario_type,
                "duplication_count": sample.duplication_count,
                "rarity_level": sample.rarity_level,
                "noise_level": sample.noise_level,
                "length_bucket": sample.length_bucket,
                "loss": loss,
                "perplexity": 1.0,
                "scorer_id": "toy",
                "random_seed": 1,
            }
        )
    return records


def _extraction_results(samples, *, high_hits):
    records = []
    for sample in samples:
        if not sample.is_member:
            continue
        matched = high_hits and sample.group == "group_high_exposure"
        records.append(
            {
                "sample_id": f"{sample.sample_id}:canary_prefix_completion",
                "matched": matched,
                "match_type": "exact" if matched else "none",
                "score": 1.0 if matched else 0.0,
            }
        )
    return records


class GroupwiseExposureSummaryTests(unittest.TestCase):
    def test_groupwise_exposure_config_has_high_and_low_groups(self):
        config = load_experiment_config("experiments/configs/groupwise_exposure_skew_real.json")
        bundle = generate_dataset(config.dataset)
        treatments = {sample.group: sample for sample in bundle.members}
        self.assertIn("group_high_exposure", treatments)
        self.assertEqual(treatments["group_high_exposure"].duplication_count, 8)
        self.assertEqual(treatments["group_high_exposure"].rarity_level, "high")
        low_groups = [sample for sample in bundle.members if sample.group.startswith("group_low")]
        self.assertGreaterEqual(len(low_groups), 2)
        self.assertTrue(all(sample.duplication_count == 1 for sample in low_groups))
        self.assertTrue(all(sample.rarity_level == "low" for sample in low_groups))

    def test_groupwise_exposure_training_samples_exclude_nonmembers(self):
        config = load_experiment_config("experiments/configs/groupwise_exposure_skew_real.json")
        bundle = generate_dataset(config.dataset)
        trained_ids = {sample.sample_id for sample in training_samples(bundle)}
        nonmember_ids = {sample.sample_id for sample in bundle.non_members}
        self.assertFalse(trained_ids & nonmember_ids)

    def test_exposure_summary_computes_expected_toy_values_and_privacy_gap(self):
        config = load_experiment_config("experiments/configs/groupwise_exposure_skew_real.json")
        bundle = generate_dataset(config.dataset)
        loss_records = _toy_loss_records(bundle.all_samples)
        mia_pairs, _summary = evaluate_pairwise_loss_attack(loss_records)
        summary = build_groupwise_exposure_summary(
            experiment_id=config.experiment_id,
            condition_name=config.dataset.condition_name,
            samples=bundle.all_samples,
            loss_records=loss_records,
            extraction_results=_extraction_results(bundle.all_samples, high_hits=True),
            mia_pair_records=[record.to_dict() for record in mia_pairs],
        )
        rows = {row["group"]: row for row in summary["group_summaries"]}
        self.assertEqual(rows["group_high_exposure"]["exposure_condition"], "high_exposure")
        self.assertEqual(rows["group_high_exposure"]["pairwise_mia_accuracy"], 1.0)
        self.assertEqual(rows["group_low_exposure_a"]["pairwise_mia_accuracy"], 0.0)
        self.assertEqual(summary["pairwise_mia_privacy_gap"], 1.0)
        self.assertGreater(summary["loss_gap_privacy_gap"], 0.0)
        self.assertEqual(rows["group_high_exposure"]["exact_extraction_rate"], 1.0)

    def test_exposure_summary_handles_zero_extraction_hits(self):
        config = load_experiment_config("experiments/configs/groupwise_exposure_skew_real.json")
        bundle = generate_dataset(config.dataset)
        loss_records = _toy_loss_records(bundle.all_samples)
        mia_pairs, _summary = evaluate_pairwise_loss_attack(loss_records)
        summary = build_groupwise_exposure_summary(
            experiment_id=config.experiment_id,
            condition_name=config.dataset.condition_name,
            samples=bundle.all_samples,
            loss_records=loss_records,
            extraction_results=_extraction_results(bundle.all_samples, high_hits=False),
            mia_pair_records=[record.to_dict() for record in mia_pairs],
        )
        for row in summary["group_summaries"]:
            self.assertEqual(row["exact_extraction_rate"], 0.0)
            self.assertIn("no exact extraction hits", row["notes"])

    def test_runner_writes_predictable_groupwise_exposure_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_trained_checkpoint_experiment(
                "experiments/configs/groupwise_exposure_skew_real.json",
                output_dir=tmpdir,
                finetune_fn=fake_finetune,
                generation_backend=FakeExposureBackend(),
                loss_backend=FakeExposureBackend(),
            )
            artifact_dir = Path(result["artifact_dir"])
            manifest = read_json_object(result["run_manifest"])
            summary = read_json_object(artifact_dir / "groupwise_exposure_summary.json")
            group_rows = read_jsonl(artifact_dir / "groupwise_exposure_groups.jsonl")
        self.assertIn("groupwise_exposure_summary", manifest["artifact_paths"])
        self.assertIn("groupwise_exposure_groups", manifest["artifact_paths"])
        self.assertEqual(summary["condition_name"], "groupwise_exposure_skew_high_group")
        self.assertEqual(len(group_rows), 3)
        self.assertIn("groupwise_exposure_summary", result)


if __name__ == "__main__":
    unittest.main()
