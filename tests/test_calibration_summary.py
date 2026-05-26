import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from fairbench.artifacts import read_json_object
from fairbench.config import load_experiment_config
from fairbench.data.generator import generate_dataset
from fairbench.experiments.calibration_summary import (
    build_calibration_comparison,
    build_calibration_run_summary,
    extraction_status,
    loss_gap_status,
    main as calibration_main,
    pairwise_mia_status,
)
from fairbench.experiments.run_trained_checkpoint import run_trained_checkpoint_experiment
from fairbench.training.data import training_samples
from fairbench.training.metadata import build_training_metadata, write_training_metadata


class FakeCalibrationBackend:
    def generate(self, prompt, *, sampling_parameters, random_seed):
        return f"fake calibration output seed={random_seed}"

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


class CalibrationSummaryTests(unittest.TestCase):
    def test_saturation_labels(self):
        self.assertEqual(pairwise_mia_status(0.96), "saturated_high")
        self.assertEqual(pairwise_mia_status(0.55), "weak_random")
        self.assertEqual(pairwise_mia_status(0.75), "intermediate")
        self.assertEqual(pairwise_mia_status(None), "missing")
        self.assertEqual(extraction_status(0.0, 0.0), "absent")
        self.assertEqual(extraction_status(0.0, 0.2), "present")
        self.assertEqual(extraction_status(None, None), "missing")
        self.assertEqual(loss_gap_status(0.1), "useful_positive")
        self.assertEqual(loss_gap_status(0.0), "absent_or_negative")
        self.assertEqual(loss_gap_status(None), "missing")

    def test_calibration_configs_validate(self):
        weak = load_experiment_config("experiments/configs/calibration_weak.json")
        medium = load_experiment_config("experiments/configs/calibration_medium.json")
        strong = load_experiment_config("experiments/configs/calibration_strong.json")
        self.assertEqual(weak.experiment_id, "calibration_weak")
        self.assertEqual(medium.dataset.group_treatments["calibration_high_dup"].duplication_count, 4)
        self.assertEqual(strong.dataset.group_treatments["calibration_high_dup"].duplication_count, 8)
        self.assertTrue(strong.fine_tuning.tiny_training)

    def test_run_summary_handles_missing_extraction_and_mia(self):
        config = load_experiment_config("experiments/configs/calibration_weak.json")
        bundle = generate_dataset(config.dataset)
        summary = build_calibration_run_summary(
            experiment_id=config.experiment_id,
            condition_name=config.dataset.condition_name,
            samples=bundle.all_samples,
            train_metadata=None,
            loss_records=None,
            extraction_results=None,
            mia_summary=None,
            groupwise_summary=None,
        )
        self.assertEqual(summary["pairwise_mia_status"], "missing")
        self.assertEqual(summary["extraction_status"], "missing")
        self.assertEqual(summary["loss_gap_status"], "missing")

    def test_run_summary_computes_toy_values(self):
        config = load_experiment_config("experiments/configs/calibration_weak.json")
        bundle = generate_dataset(config.dataset)
        loss_records = []
        for sample in bundle.all_samples:
            loss_records.append(
                {
                    "sample_id": sample.sample_id,
                    "group": sample.group,
                    "is_member": sample.is_member,
                    "loss": 1.0 if sample.is_member else 1.4,
                }
            )
        extraction_results = [
            {
                "sample_id": f"{sample.sample_id}:canary_prefix_completion",
                "matched": False,
                "match_type": "none",
                "score": 0.0,
            }
            for sample in bundle.members
        ]
        summary = build_calibration_run_summary(
            experiment_id=config.experiment_id,
            condition_name=config.dataset.condition_name,
            samples=bundle.all_samples,
            train_metadata={"step_count": 3, "training_config": {"epochs": 1}},
            loss_records=loss_records,
            extraction_results=extraction_results,
            mia_summary={"pairwise_mia_accuracy": 0.5, "loss_gap": 0.4},
            groupwise_summary=[{"group": "calibration_low_dup", "loss_gap": 0.3}],
        )
        self.assertEqual(summary["training_steps"], 3)
        self.assertEqual(summary["pairwise_mia_status"], "weak_random")
        self.assertEqual(summary["extraction_status"], "absent")
        self.assertEqual(summary["loss_gap_status"], "useful_positive")
        self.assertEqual(summary["loss_gap_by_group"], {"calibration_low_dup": 0.3})

    def test_comparison_recommends_non_saturated_positive_loss_gap(self):
        comparison = build_calibration_comparison(
            [
                {
                    "run_name": "weak",
                    "pairwise_mia_status": "weak_random",
                    "extraction_status": "absent",
                    "loss_gap_status": "useful_positive",
                    "loss_gap_mean": 0.2,
                    "training_steps": 3,
                },
                {
                    "run_name": "strong",
                    "pairwise_mia_status": "saturated_high",
                    "extraction_status": "absent",
                    "loss_gap_status": "useful_positive",
                    "loss_gap_mean": 0.9,
                    "training_steps": 18,
                },
            ]
        )
        self.assertEqual(comparison["recommended_run"], "weak")
        self.assertEqual(comparison["extraction_status_counts"], {"absent": 2})

    def test_runner_writes_predictable_calibration_summary_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_trained_checkpoint_experiment(
                "experiments/configs/calibration_weak.json",
                output_dir=tmpdir,
                finetune_fn=fake_finetune,
                generation_backend=FakeCalibrationBackend(),
                loss_backend=FakeCalibrationBackend(),
            )
            manifest = read_json_object(result["run_manifest"])
            summary = read_json_object(Path(result["artifact_dir"]) / "calibration_summary.json")
        self.assertIn("calibration_summary", manifest["artifact_paths"])
        self.assertEqual(summary["run_name"], "calibration_weak")
        self.assertIn("calibration_summary", result)

    def test_calibration_comparison_cli_writes_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            weak_dir = Path(tmpdir) / "weak"
            strong_dir = Path(tmpdir) / "strong"
            (weak_dir / "artifacts").mkdir(parents=True)
            (strong_dir / "artifacts").mkdir(parents=True)
            (weak_dir / "artifacts" / "calibration_summary.json").write_text(
                '{"run_name":"weak","pairwise_mia_status":"weak_random","extraction_status":"absent","loss_gap_status":"useful_positive","loss_gap_mean":0.2,"training_steps":3}\n',
                encoding="utf-8",
            )
            (strong_dir / "artifacts" / "calibration_summary.json").write_text(
                '{"run_name":"strong","pairwise_mia_status":"saturated_high","extraction_status":"absent","loss_gap_status":"useful_positive","loss_gap_mean":0.9,"training_steps":18}\n',
                encoding="utf-8",
            )
            output = Path(tmpdir) / "comparison.json"
            with redirect_stdout(StringIO()):
                exit_code = calibration_main(
                    ["--run-dirs", str(weak_dir), str(strong_dir), "--output", str(output)]
                )
            comparison = read_json_object(output)
        self.assertEqual(exit_code, 0)
        self.assertEqual(comparison["recommended_run"], "weak")


if __name__ == "__main__":
    unittest.main()
