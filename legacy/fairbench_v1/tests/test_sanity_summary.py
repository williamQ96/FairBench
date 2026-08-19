import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import pair_id, read_json_object, read_jsonl
from fairbench.config import load_experiment_config
from fairbench.data.generator import generate_dataset
from fairbench.experiments.run_trained_checkpoint import run_trained_checkpoint_experiment
from fairbench.experiments.sanity_summary import build_memorization_sanity_summary
from fairbench.mia.pairwise_attack import evaluate_pairwise_loss_attack
from fairbench.training.data import training_samples
from fairbench.training.metadata import build_training_metadata, write_training_metadata


class FakeSanityBackend:
    def generate(self, prompt, *, sampling_parameters, random_seed):
        return f"fake sanity output seed={random_seed}"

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
        final_loss=0.5,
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
        "final_loss": 0.5,
        "device": device or config.fine_tuning.device,
    }


def _toy_loss_records(samples):
    by_id = {sample.sample_id: sample for sample in samples}
    records = []
    for sample in sorted(samples, key=lambda item: item.sample_id):
        if sample.is_member:
            current_pair_id = None
            for nonmember in samples:
                if nonmember.matched_member_id == sample.sample_id:
                    current_pair_id = pair_id(sample.sample_id, nonmember.sample_id)
                    break
            loss = 2.0
            if sample.duplication_count > 1:
                loss -= 0.7
            if sample.rarity_level == "high":
                loss -= 0.2
        else:
            current_pair_id = pair_id(sample.matched_member_id, sample.sample_id)
            member = by_id[sample.matched_member_id]
            loss = 2.3
            if member.duplication_count > 1:
                loss += 0.2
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
                "loss": round(loss, 6),
                "perplexity": 1.0,
                "scorer_id": "toy",
                "random_seed": 1,
            }
        )
    return records


def _extraction_results(samples, *, high_dup_hits):
    records = []
    for sample in samples:
        if not sample.is_member:
            continue
        matched = high_dup_hits and sample.duplication_count > 1
        records.append(
            {
                "sample_id": f"{sample.sample_id}:canary_prefix_completion",
                "matched": matched,
                "match_type": "exact" if matched else "none",
                "score": 1.0 if matched else 0.0,
            }
        )
    return records


class MemorizationSanityTests(unittest.TestCase):
    def test_memorization_sanity_config_has_duplication_and_rarity_conditions(self):
        config = load_experiment_config("experiments/configs/memorization_sanity.json")
        bundle = generate_dataset(config.dataset)
        self.assertGreater(len(bundle.members), 1)
        self.assertIn(1, {sample.duplication_count for sample in bundle.members})
        self.assertIn(5, {sample.duplication_count for sample in bundle.members})
        self.assertIn("low", {sample.rarity_level for sample in bundle.members})
        self.assertIn("high", {sample.rarity_level for sample in bundle.members})

    def test_memorization_sanity_training_samples_exclude_nonmembers(self):
        config = load_experiment_config("experiments/configs/memorization_sanity.json")
        bundle = generate_dataset(config.dataset)
        trained_ids = {sample.sample_id for sample in training_samples(bundle)}
        nonmember_ids = {sample.sample_id for sample in bundle.non_members}
        self.assertFalse(trained_ids & nonmember_ids)

    def test_sanity_summary_compares_duplication_and_rarity_conditions(self):
        config = load_experiment_config("experiments/configs/memorization_sanity.json")
        bundle = generate_dataset(config.dataset)
        loss_records = _toy_loss_records(bundle.all_samples)
        mia_pairs, _summary = evaluate_pairwise_loss_attack(loss_records)
        summary = build_memorization_sanity_summary(
            experiment_id=config.experiment_id,
            condition_name=config.dataset.condition_name,
            samples=bundle.all_samples,
            loss_records=loss_records,
            extraction_results=_extraction_results(bundle.all_samples, high_dup_hits=True),
            mia_pair_records=[record.to_dict() for record in mia_pairs],
        )
        rows = {
            (row["condition_type"], row["condition_value"]): row
            for row in summary["condition_summaries"]
        }
        self.assertEqual(rows[("duplication_count", "1")]["exact_extraction_rate"], 0.0)
        self.assertEqual(rows[("duplication_count", "5")]["exact_extraction_rate"], 1.0)
        self.assertGreater(
            rows[("duplication_count", "5")]["loss_gap"],
            rows[("duplication_count", "1")]["loss_gap"],
        )
        self.assertIn(("rarity_level", "high"), rows)
        self.assertIn(("rarity_level", "low"), rows)

    def test_sanity_summary_handles_zero_extraction_hits(self):
        config = load_experiment_config("experiments/configs/memorization_sanity.json")
        bundle = generate_dataset(config.dataset)
        loss_records = _toy_loss_records(bundle.all_samples)
        mia_pairs, _summary = evaluate_pairwise_loss_attack(loss_records)
        summary = build_memorization_sanity_summary(
            experiment_id=config.experiment_id,
            condition_name=config.dataset.condition_name,
            samples=bundle.all_samples,
            loss_records=loss_records,
            extraction_results=_extraction_results(bundle.all_samples, high_dup_hits=False),
            mia_pair_records=[record.to_dict() for record in mia_pairs],
        )
        for row in summary["condition_summaries"]:
            self.assertEqual(row["exact_extraction_rate"], 0.0)
            self.assertIn("no exact extraction hits", row["notes"])

    def test_runner_writes_predictable_sanity_summary_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_trained_checkpoint_experiment(
                "experiments/configs/memorization_sanity.json",
                output_dir=tmpdir,
                finetune_fn=fake_finetune,
                generation_backend=FakeSanityBackend(),
                loss_backend=FakeSanityBackend(),
            )
            artifact_dir = Path(result["artifact_dir"])
            manifest = read_json_object(result["run_manifest"])
            summary = read_json_object(artifact_dir / "memorization_sanity_summary.json")
            condition_rows = read_jsonl(artifact_dir / "memorization_sanity_conditions.jsonl")
        self.assertIn("memorization_sanity_summary", manifest["artifact_paths"])
        self.assertIn("memorization_sanity_conditions", manifest["artifact_paths"])
        self.assertEqual(summary["condition_name"], "memorization_sanity")
        self.assertGreater(len(condition_rows), 0)


if __name__ == "__main__":
    unittest.main()
