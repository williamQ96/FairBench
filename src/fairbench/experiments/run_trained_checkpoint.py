"""End-to-end tiny trained-checkpoint experiment runner.

This runner intentionally stays small: it fine-tunes a local causal LM on
synthetic member samples, reloads the saved checkpoint through the existing
HuggingFace inference/loss interfaces, and writes the same JSON/JSONL artifact
schemas used by the smoke paths.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from fairbench.artifacts import (
    EXTRACTION_FIELDS,
    GENERATION_FIELDS,
    GROUP_SUMMARY_FIELDS,
    LOSS_SCORE_FIELDS,
    MATCHED_PAIR_FIELDS,
    MIA_PAIR_FIELDS,
    PROMPT_FIELDS,
    SAMPLE_FIELDS,
    build_matched_pair_records,
    read_json_object,
    write_json,
    write_jsonl,
)
from fairbench.config import ExperimentConfig, HFGenerationConfig, HFLossConfig, load_experiment_config
from fairbench.data.generator import generate_dataset
from fairbench.extraction.evaluator import evaluate_generation_extractions
from fairbench.experiments.calibration_summary import (
    build_calibration_run_summary,
    should_write_calibration_summary,
)
from fairbench.experiments.extraction_budget_summary import (
    build_extraction_budget_summary,
    should_write_extraction_budget_summary,
)
from fairbench.experiments.exposure_summary import (
    build_groupwise_exposure_summary,
    should_write_groupwise_exposure_summary,
)
from fairbench.experiments.pair_hardness_summary import (
    build_pair_hardness_summary,
    should_write_pair_hardness_summary,
)
from fairbench.experiments.sanity_summary import (
    build_memorization_sanity_summary,
    should_write_memorization_sanity,
)
from fairbench.metrics.groupwise import summarize_groupwise_privacy
from fairbench.metrics.privacy import privacy_gap
from fairbench.mia.hf_loss_scoring import score_samples_with_hf
from fairbench.mia.pairwise_attack import evaluate_pairwise_loss_attack
from fairbench.models.hf_backend import HFBackendError
from fairbench.prompting.hf_generation import run_hf_generation
from fairbench.prompting.hf_generation import effective_prompt_template_ids
from fairbench.prompting.templates import render_prompts
from fairbench.training.finetune_lm import run_finetune


DEFAULT_CONFIG = Path("experiments/configs/tiny_trained_checkpoint.json")
DEFAULT_OUTPUT_DIR = Path("experiments/runs/tiny_trained_checkpoint")
TRAIN_METADATA_FIELDS = {"train_sample_ids", "checkpoint_dir", "step_count", "final_loss"}

FinetuneFn = Callable[..., dict[str, object]]


def _effective_config(
    config: ExperimentConfig,
    *,
    training_output_dir: Path,
    device: str | None,
    model_name: str | None,
) -> ExperimentConfig:
    if config.fine_tuning is None:
        raise ValueError("Trained-checkpoint config must include a fine_tuning section")
    fine_tuning = replace(config.fine_tuning, output_dir=str(training_output_dir))
    if device is not None:
        fine_tuning = replace(fine_tuning, device=device)
    if model_name is not None:
        fine_tuning = replace(fine_tuning, model_name=model_name)
    return replace(config, fine_tuning=fine_tuning)


def _checkpoint_generation_config(
    config: ExperimentConfig,
    *,
    checkpoint_dir: str,
    device: str | None,
) -> HFGenerationConfig:
    source = config.hf_generation
    base = source or HFGenerationConfig(
        model_name=checkpoint_dir,
        model_id=f"{config.experiment_id}:checkpoint-final",
        checkpoint_id=checkpoint_dir,
        device=config.fine_tuning.device if config.fine_tuning else "cpu",
        random_seed=config.fine_tuning.seed if config.fine_tuning else 0,
    )
    return replace(
        base,
        model_name=checkpoint_dir,
        model_id=base.model_id or f"{config.experiment_id}:checkpoint-final",
        checkpoint_id=checkpoint_dir,
        device=device or base.device,
    )


def _checkpoint_loss_config(
    config: ExperimentConfig,
    *,
    checkpoint_dir: str,
    device: str | None,
) -> HFLossConfig:
    source = config.hf_loss
    base = source or HFLossConfig(
        model_name=checkpoint_dir,
        scorer_id=f"hf-loss:{config.experiment_id}:checkpoint-final",
        device=config.fine_tuning.device if config.fine_tuning else "cpu",
        random_seed=config.fine_tuning.seed if config.fine_tuning else 0,
    )
    return replace(
        base,
        model_name=checkpoint_dir,
        scorer_id=base.scorer_id or f"hf-loss:{config.experiment_id}:checkpoint-final",
        device=device or base.device,
    )


def _copy_train_metadata(training_output_dir: Path, artifact_dir: Path) -> dict[str, object]:
    source = training_output_dir / "metadata.json"
    destination = artifact_dir / "train_metadata.json"
    if not source.exists():
        raise FileNotFoundError(f"Training metadata was not written: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return read_json_object(destination, required_fields=TRAIN_METADATA_FIELDS)


def _validate_training_membership(train_metadata: dict[str, object], non_member_ids: set[str]) -> None:
    train_sample_ids = {str(sample_id) for sample_id in train_metadata.get("train_sample_ids", [])}
    leaked_controls = sorted(train_sample_ids & non_member_ids)
    if leaked_controls:
        raise ValueError(f"Training metadata includes matched non-member controls: {leaked_controls}")


def _artifact_paths(
    artifact_dir: Path,
    *,
    include_memorization_sanity: bool = False,
    include_groupwise_exposure: bool = False,
    include_calibration: bool = False,
    include_extraction_budget: bool = False,
    include_pair_hardness: bool = False,
) -> dict[str, str]:
    names = {
        "samples": "samples.jsonl",
        "matched_pairs": "matched_pairs.jsonl",
        "prompts": "prompts.jsonl",
        "experiment_config": "experiment_config.json",
        "train_metadata": "train_metadata.json",
        "checkpoint_metadata": "checkpoint_metadata.json",
        "hf_generations": "hf_generations.jsonl",
        "hf_loss_scores": "hf_loss_scores.jsonl",
        "extraction_results": "extraction_results.jsonl",
        "mia_pairs": "mia_pairs.jsonl",
        "mia_summary": "mia_summary.json",
        "groupwise_summary": "groupwise_summary.jsonl",
        "privacy_summary": "privacy_summary.json",
        "run_manifest": "run_manifest.json",
    }
    if include_memorization_sanity:
        names["memorization_sanity_summary"] = "memorization_sanity_summary.json"
        names["memorization_sanity_conditions"] = "memorization_sanity_conditions.jsonl"
    if include_groupwise_exposure:
        names["groupwise_exposure_summary"] = "groupwise_exposure_summary.json"
        names["groupwise_exposure_groups"] = "groupwise_exposure_groups.jsonl"
    if include_calibration:
        names["calibration_summary"] = "calibration_summary.json"
    if include_extraction_budget:
        names["extraction_budget_summary"] = "extraction_budget_summary.json"
    if include_pair_hardness:
        names["pair_hardness_summary"] = "pair_hardness_summary.json"
    return {key: str(artifact_dir / filename) for key, filename in names.items()}


def _write_manifest(
    *,
    manifest_path: Path,
    config_path: str | Path,
    config: ExperimentConfig,
    output_dir: Path,
    artifact_dir: Path,
    checkpoint_dir: str,
    artifact_paths: dict[str, str],
    counts: dict[str, int],
    pairwise_mia_accuracy: float,
) -> dict[str, object]:
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment_id": config.experiment_id,
        "source_config_path": str(config_path),
        "output_dir": str(output_dir),
        "artifact_dir": str(artifact_dir),
        "checkpoint_dir": checkpoint_dir,
        "base_model_name": config.fine_tuning.model_name if config.fine_tuning else None,
        "device": config.fine_tuning.device if config.fine_tuning else None,
        "counts": counts,
        "pairwise_mia_accuracy": pairwise_mia_accuracy,
        "artifact_paths": artifact_paths,
        "safety_boundaries": {
            "synthetic_data_only": True,
            "synthetic_groups_only": True,
            "real_pii": False,
            "closed_source_membership_claims": False,
        },
    }
    write_json(manifest_path, manifest)
    return manifest


def run_trained_checkpoint_experiment(
    config_path: str | Path = DEFAULT_CONFIG,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    device: str | None = None,
    model_name: str | None = None,
    finetune_fn: FinetuneFn = run_finetune,
    generation_backend: object | None = None,
    loss_backend: object | None = None,
) -> dict[str, object]:
    output_path = Path(output_dir)
    artifact_dir = output_path / "artifacts"
    training_output_dir = output_path / "training"
    config = _effective_config(
        load_experiment_config(config_path),
        training_output_dir=training_output_dir,
        device=device,
        model_name=model_name,
    )
    bundle = generate_dataset(config.dataset)
    config_marker = f"{config.experiment_id} {config.dataset.condition_name}".casefold()
    include_memorization_sanity = (
        "memorization_sanity" in config_marker
        and should_write_memorization_sanity(bundle.all_samples)
    )
    include_groupwise_exposure = should_write_groupwise_exposure_summary(
        experiment_id=config.experiment_id,
        condition_name=config.dataset.condition_name,
    )
    include_calibration = should_write_calibration_summary(
        experiment_id=config.experiment_id,
        condition_name=config.dataset.condition_name,
    )
    include_extraction_budget = should_write_extraction_budget_summary(
        experiment_id=config.experiment_id,
        condition_name=config.dataset.condition_name,
    )
    include_pair_hardness = should_write_pair_hardness_summary(
        experiment_id=config.experiment_id,
        condition_name=config.dataset.condition_name,
    )
    artifact_paths = _artifact_paths(
        artifact_dir,
        include_memorization_sanity=include_memorization_sanity,
        include_groupwise_exposure=include_groupwise_exposure,
        include_calibration=include_calibration,
        include_extraction_budget=include_extraction_budget,
        include_pair_hardness=include_pair_hardness,
    )
    pair_records = build_matched_pair_records(bundle.members, bundle.non_members)
    generation_prompt_template_ids = effective_prompt_template_ids(
        config.prompt_template_ids,
        config.generation_budget,
    )
    prompt_records = render_prompts(bundle.all_samples, generation_prompt_template_ids)

    write_jsonl(artifact_paths["samples"], bundle.all_samples, required_fields=SAMPLE_FIELDS)
    write_jsonl(artifact_paths["matched_pairs"], pair_records, required_fields=MATCHED_PAIR_FIELDS)
    write_jsonl(artifact_paths["prompts"], prompt_records, required_fields=PROMPT_FIELDS)
    write_json(artifact_paths["experiment_config"], asdict(config))

    training_result = finetune_fn(config, output_dir=training_output_dir, device=device)
    checkpoint_dir = str(training_result["checkpoint_dir"])
    train_metadata = _copy_train_metadata(training_output_dir, artifact_dir)
    _validate_training_membership(
        train_metadata,
        {sample.sample_id for sample in bundle.non_members},
    )
    write_json(
        artifact_paths["checkpoint_metadata"],
        {
            "checkpoint_dir": checkpoint_dir,
            "training_output_dir": str(training_output_dir),
            "base_model_name": config.fine_tuning.model_name,
            "train_sample_count": training_result.get("train_sample_count"),
            "step_count": training_result.get("step_count"),
            "final_loss": training_result.get("final_loss"),
        },
    )

    hf_generation_config = _checkpoint_generation_config(
        config,
        checkpoint_dir=checkpoint_dir,
        device=device,
    )
    hf_loss_config = _checkpoint_loss_config(config, checkpoint_dir=checkpoint_dir, device=device)
    generation_records = run_hf_generation(
        bundle.all_samples,
        prompt_template_ids=generation_prompt_template_ids,
        config=hf_generation_config,
        backend=generation_backend,
        generation_budget=config.generation_budget,
    )
    targets = {sample.sample_id: sample.canary for sample in bundle.all_samples}
    extraction_results = evaluate_generation_extractions(generation_records, targets)
    loss_records = score_samples_with_hf(
        bundle.all_samples,
        config=hf_loss_config,
        backend=loss_backend,
    )
    mia_pair_records, mia_summary = evaluate_pairwise_loss_attack(
        [record.to_dict() for record in loss_records]
    )
    group_summary = summarize_groupwise_privacy(
        [record.to_dict() for record in loss_records],
        [record.to_dict() for record in mia_pair_records],
        [record.to_dict() for record in extraction_results],
    )
    group_pairwise = {
        row.group: row.pairwise_mia_accuracy
        for row in group_summary
        if row.pairwise_mia_accuracy is not None
    }

    write_jsonl(artifact_paths["hf_generations"], generation_records, required_fields=GENERATION_FIELDS)
    write_jsonl(artifact_paths["hf_loss_scores"], loss_records, required_fields=LOSS_SCORE_FIELDS)
    write_jsonl(
        artifact_paths["extraction_results"],
        extraction_results,
        required_fields=EXTRACTION_FIELDS,
    )
    write_jsonl(artifact_paths["mia_pairs"], mia_pair_records, required_fields=MIA_PAIR_FIELDS)
    write_json(artifact_paths["mia_summary"], mia_summary.to_dict())
    write_jsonl(
        artifact_paths["groupwise_summary"],
        group_summary,
        required_fields=GROUP_SUMMARY_FIELDS,
    )
    privacy_summary = {
        "experiment_id": config.experiment_id,
        "base_model_name": config.fine_tuning.model_name,
        "checkpoint_dir": checkpoint_dir,
        "pairwise_mia_accuracy": mia_summary.pairwise_mia_accuracy,
        "pairwise_mia_privacy_gap": privacy_gap(group_pairwise) if group_pairwise else 0.0,
        "group_count": len(group_summary),
    }
    write_json(artifact_paths["privacy_summary"], privacy_summary)
    memorization_sanity_summary: dict[str, object] | None = None
    if include_memorization_sanity:
        memorization_sanity_summary = build_memorization_sanity_summary(
            experiment_id=config.experiment_id,
            condition_name=config.dataset.condition_name,
            samples=bundle.all_samples,
            loss_records=[record.to_dict() for record in loss_records],
            extraction_results=[record.to_dict() for record in extraction_results],
            mia_pair_records=[record.to_dict() for record in mia_pair_records],
        )
        write_json(artifact_paths["memorization_sanity_summary"], memorization_sanity_summary)
        write_jsonl(
            artifact_paths["memorization_sanity_conditions"],
            memorization_sanity_summary["condition_summaries"],
            sort_records=False,
        )
    groupwise_exposure_summary: dict[str, object] | None = None
    if include_groupwise_exposure:
        groupwise_exposure_summary = build_groupwise_exposure_summary(
            experiment_id=config.experiment_id,
            condition_name=config.dataset.condition_name,
            samples=bundle.all_samples,
            loss_records=[record.to_dict() for record in loss_records],
            extraction_results=[record.to_dict() for record in extraction_results],
            mia_pair_records=[record.to_dict() for record in mia_pair_records],
        )
        write_json(artifact_paths["groupwise_exposure_summary"], groupwise_exposure_summary)
        write_jsonl(
            artifact_paths["groupwise_exposure_groups"],
            groupwise_exposure_summary["group_summaries"],
            sort_records=False,
        )
    calibration_summary: dict[str, object] | None = None
    if include_calibration:
        calibration_summary = build_calibration_run_summary(
            experiment_id=config.experiment_id,
            condition_name=config.dataset.condition_name,
            samples=bundle.all_samples,
            train_metadata=train_metadata,
            loss_records=[record.to_dict() for record in loss_records],
            extraction_results=[record.to_dict() for record in extraction_results],
            mia_summary=mia_summary.to_dict(),
            groupwise_summary=[record.to_dict() for record in group_summary],
        )
        write_json(artifact_paths["calibration_summary"], calibration_summary)
    extraction_budget_summary: dict[str, object] | None = None
    if include_extraction_budget:
        extraction_budget_summary = build_extraction_budget_summary(
            experiment_id=config.experiment_id,
            condition_name=config.dataset.condition_name,
            samples=bundle.all_samples,
            generation_records=[record.to_dict() for record in generation_records],
            extraction_results=[record.to_dict() for record in extraction_results],
        )
        write_json(artifact_paths["extraction_budget_summary"], extraction_budget_summary)
    pair_hardness_summary: dict[str, object] | None = None
    if include_pair_hardness:
        pair_hardness_summary = build_pair_hardness_summary(
            experiment_id=config.experiment_id,
            condition_name=config.dataset.condition_name,
            pair_records=pair_records,
            loss_records=[record.to_dict() for record in loss_records],
            mia_pair_records=[record.to_dict() for record in mia_pair_records],
            mia_summary=mia_summary.to_dict(),
            groupwise_summary=[record.to_dict() for record in group_summary],
        )
        write_json(artifact_paths["pair_hardness_summary"], pair_hardness_summary)

    counts = {
        "members": len(bundle.members),
        "non_members": len(bundle.non_members),
        "prompts": len(prompt_records),
        "generations": len(generation_records),
        "loss_scores": len(loss_records),
        "extraction_results": len(extraction_results),
        "mia_pairs": len(mia_pair_records),
        "groups": len(group_summary),
    }
    manifest = _write_manifest(
        manifest_path=Path(artifact_paths["run_manifest"]),
        config_path=config_path,
        config=config,
        output_dir=output_path,
        artifact_dir=artifact_dir,
        checkpoint_dir=checkpoint_dir,
        artifact_paths=artifact_paths,
        counts=counts,
        pairwise_mia_accuracy=mia_summary.pairwise_mia_accuracy,
    )

    result = {
        "experiment_id": config.experiment_id,
        "base_model_name": config.fine_tuning.model_name,
        "checkpoint_dir": checkpoint_dir,
        "artifact_dir": str(artifact_dir),
        "run_manifest": artifact_paths["run_manifest"],
        "generation_count": len(generation_records),
        "loss_score_count": len(loss_records),
        "pairwise_mia_accuracy": mia_summary.pairwise_mia_accuracy,
        "privacy_gap": privacy_summary["pairwise_mia_privacy_gap"],
        "manifest": manifest,
    }
    if memorization_sanity_summary is not None:
        result["memorization_sanity_summary"] = artifact_paths["memorization_sanity_summary"]
    if groupwise_exposure_summary is not None:
        result["groupwise_exposure_summary"] = artifact_paths["groupwise_exposure_summary"]
    if calibration_summary is not None:
        result["calibration_summary"] = artifact_paths["calibration_summary"]
    if extraction_budget_summary is not None:
        result["extraction_budget_summary"] = artifact_paths["extraction_budget_summary"]
    if pair_hardness_summary is not None:
        result["pair_hardness_summary"] = artifact_paths["pair_hardness_summary"]
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a tiny trained-checkpoint FairBench experiment.")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Experiment JSON config with fine_tuning settings.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for checkpoint and evaluation artifacts.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default=None,
        help="Override training, generation, and loss-scoring device.",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Override the base model used for local fine-tuning.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run_trained_checkpoint_experiment(
            args.config,
            output_dir=args.output_dir,
            device=args.device,
            model_name=args.model_name,
        )
    except HFBackendError as exc:
        print(f"Trained-checkpoint experiment skipped: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
