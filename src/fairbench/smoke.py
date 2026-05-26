"""Tiny no-training smoke test for the FairBench scaffolding pipeline."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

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
    read_jsonl,
    samples_from_records,
    write_json,
    write_jsonl,
)
from fairbench.config import ExperimentConfig, load_experiment_config
from fairbench.data.generator import GenerationConfig, generate_dataset
from fairbench.extraction.evaluator import evaluate_extractions
from fairbench.metrics.groupwise import summarize_groupwise_privacy
from fairbench.metrics.privacy import privacy_gap
from fairbench.mia.evaluator import evaluate_pairwise_mia
from fairbench.mia.loss_scoring import MockLossScoringConfig, score_samples
from fairbench.mia.pairwise_attack import evaluate_pairwise_loss_attack
from fairbench.prompting.templates import render_prompts
from fairbench.prompting.run_generation import run_mock_generation


DEFAULT_SMOKE_CONFIG = Path("experiments/configs/tiny_smoke.json")


def _load_default_config() -> ExperimentConfig:
    return load_experiment_config(DEFAULT_SMOKE_CONFIG)


def run_smoke(
    config: GenerationConfig | ExperimentConfig | None = None,
    *,
    output_dir: str | Path | None = None,
) -> dict[str, object]:
    if config is None:
        experiment_config = _load_default_config()
        dataset_config = experiment_config.dataset
        prompt_template_ids = experiment_config.prompt_template_ids
        mock_generation_config = experiment_config.mock_generation
    elif isinstance(config, ExperimentConfig):
        experiment_config = config
        dataset_config = config.dataset
        prompt_template_ids = config.prompt_template_ids
        mock_generation_config = config.mock_generation
    else:
        experiment_config = None
        dataset_config = config
        prompt_template_ids = ("canary_prefix_completion",)
        from fairbench.config import MockGenerationConfig

        mock_generation_config = MockGenerationConfig(
            mode="controlled_leak",
            random_seed=dataset_config.seed,
            leak_sample_ids=("FB-G1-M-000000",),
        )

    if output_dir is None:
        with tempfile.TemporaryDirectory(prefix="fairbench-smoke-") as tmpdir:
            return _run_smoke_in_dir(
                experiment_config=experiment_config,
                dataset_config=dataset_config,
                prompt_template_ids=prompt_template_ids,
                mock_generation_config=mock_generation_config,
                output_dir=Path(tmpdir),
                report_artifact_dir=False,
            )
    return _run_smoke_in_dir(
        experiment_config=experiment_config,
        dataset_config=dataset_config,
        prompt_template_ids=prompt_template_ids,
        mock_generation_config=mock_generation_config,
        output_dir=Path(output_dir),
        report_artifact_dir=True,
    )


def _run_smoke_in_dir(
    *,
    experiment_config: ExperimentConfig | None,
    dataset_config: GenerationConfig,
    prompt_template_ids: tuple[str, ...],
    mock_generation_config: object,
    output_dir: Path,
    report_artifact_dir: bool,
) -> dict[str, object]:
    bundle = generate_dataset(dataset_config)
    prompt_records = render_prompts(bundle.all_samples, prompt_template_ids)
    generation_records = run_mock_generation(
        bundle.all_samples,
        prompt_template_ids=prompt_template_ids,
        config=mock_generation_config,  # type: ignore[arg-type]
    )
    canary_records = [
        record
        for record in generation_records
        if record.prompt_template_id == "canary_prefix_completion"
    ]
    generations = {
        f"{record.sample_id}:{record.prompt_template_id}": record.generated_output
        for record in canary_records
    }
    targets = {
        f"{sample.sample_id}:canary_prefix_completion": sample.canary
        for sample in bundle.all_samples
    }
    extraction_results = evaluate_extractions(generations, targets)

    artifact_dir = output_dir / "artifacts"
    sample_path = artifact_dir / "samples.jsonl"
    pairs_path = artifact_dir / "matched_pairs.jsonl"
    prompt_path = artifact_dir / "prompts.jsonl"
    generation_path = artifact_dir / "generations.jsonl"
    extraction_path = artifact_dir / "extraction_results.jsonl"
    loss_path = artifact_dir / "loss_scores.jsonl"
    mia_pairs_path = artifact_dir / "mia_pairs.jsonl"
    mia_summary_path = artifact_dir / "mia_summary.json"
    group_summary_path = artifact_dir / "groupwise_summary.jsonl"
    privacy_summary_path = artifact_dir / "privacy_summary.json"

    pair_records = build_matched_pair_records(bundle.members, bundle.non_members)
    write_jsonl(sample_path, bundle.all_samples, required_fields=SAMPLE_FIELDS)
    write_jsonl(pairs_path, pair_records, required_fields=MATCHED_PAIR_FIELDS)
    write_jsonl(prompt_path, prompt_records, required_fields=PROMPT_FIELDS)
    write_jsonl(generation_path, generation_records, required_fields=GENERATION_FIELDS)
    write_jsonl(extraction_path, extraction_results, required_fields=EXTRACTION_FIELDS)

    samples_from_disk = samples_from_records(read_jsonl(sample_path, required_fields=SAMPLE_FIELDS))
    loss_records = score_samples(
        samples_from_disk,
        config=MockLossScoringConfig(
            mode="controlled_member_signal",
            scorer_id="smoke-mock-loss",
            random_seed=dataset_config.seed,
            signal_conditions={"is_member": True},
        ),
    )
    write_jsonl(loss_path, loss_records, required_fields=LOSS_SCORE_FIELDS)
    loss_records_from_disk = read_jsonl(loss_path, required_fields=LOSS_SCORE_FIELDS)
    mia_pair_records, mia_summary = evaluate_pairwise_loss_attack(loss_records_from_disk)
    write_jsonl(mia_pairs_path, mia_pair_records, required_fields=MIA_PAIR_FIELDS)
    write_json(mia_summary_path, mia_summary.to_dict())
    mia_pair_records_from_disk = read_jsonl(mia_pairs_path, required_fields=MIA_PAIR_FIELDS)
    extraction_results_from_disk = read_jsonl(extraction_path, required_fields=EXTRACTION_FIELDS)
    group_summary_records = summarize_groupwise_privacy(
        loss_records_from_disk,
        mia_pair_records_from_disk,
        extraction_results_from_disk,
    )
    write_jsonl(group_summary_path, group_summary_records, required_fields=GROUP_SUMMARY_FIELDS)
    group_summary_from_disk = read_jsonl(group_summary_path, required_fields=GROUP_SUMMARY_FIELDS)
    group_pairwise = {
        str(row["group"]): float(row["pairwise_mia_accuracy"])
        for row in group_summary_from_disk
        if row["pairwise_mia_accuracy"] is not None
    }

    scores = {sample.sample_id: 0.75 for sample in bundle.members}
    scores.update({sample.sample_id: 0.25 for sample in bundle.non_members})
    mia_result = evaluate_pairwise_mia(bundle.members, bundle.non_members, scores)
    legacy_gap = privacy_gap(mia_result.group_accuracy)
    groupwise_gap = privacy_gap(group_pairwise) if group_pairwise else 0.0
    privacy_summary = {
        "experiment_id": experiment_config.experiment_id if experiment_config else "ad_hoc",
        "pairwise_mia_accuracy": mia_summary.pairwise_mia_accuracy,
        "pairwise_mia_privacy_gap": groupwise_gap,
        "group_count": len(group_summary_from_disk),
    }
    write_json(privacy_summary_path, privacy_summary)
    read_json_object(privacy_summary_path, required_fields={"pairwise_mia_accuracy"})

    result = {
        "experiment_id": experiment_config.experiment_id if experiment_config else "ad_hoc",
        "member_count": len(bundle.members),
        "non_member_count": len(bundle.non_members),
        "prompt_count": len(generation_records),
        "exact_or_near_extractions": sum(result.matched for result in extraction_results),
        "pairwise_mia_accuracy": mia_result.accuracy,
        "privacy_gap": legacy_gap,
        "loss_pairwise_mia_accuracy": mia_summary.pairwise_mia_accuracy,
        "loss_privacy_gap": groupwise_gap,
        "artifact_count": 10,
    }
    if report_artifact_dir:
        result["artifact_dir"] = str(artifact_dir)
    return result


def main() -> None:
    result = run_smoke()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
