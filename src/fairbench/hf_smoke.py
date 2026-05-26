"""Optional HuggingFace inference-only smoke command.

This command is not part of the default smoke path. It exists so a local
environment with `torch` and `transformers` installed can validate that the HF
generation/loss interfaces produce the same artifact schemas as mock backends.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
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
    write_json,
    write_jsonl,
)
from fairbench.config import load_experiment_config
from fairbench.data.generator import generate_dataset
from fairbench.extraction.evaluator import evaluate_generation_extractions
from fairbench.metrics.groupwise import summarize_groupwise_privacy
from fairbench.metrics.privacy import privacy_gap
from fairbench.mia.hf_loss_scoring import score_samples_with_hf
from fairbench.mia.pairwise_attack import evaluate_pairwise_loss_attack
from fairbench.models.hf_backend import HFBackendError
from fairbench.prompting.templates import render_prompts
from fairbench.prompting.hf_generation import run_hf_generation


DEFAULT_HF_CONFIG = Path("experiments/configs/hf_inference_smoke.json")
DEFAULT_OUTPUT_DIR = Path("experiments/runs/hf_smoke")


def run_hf_smoke(
    config_path: str | Path = DEFAULT_HF_CONFIG,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    device: str | None = None,
) -> dict[str, object]:
    config = load_experiment_config(config_path)
    if config.hf_generation is None or config.hf_loss is None:
        raise ValueError("HF smoke config must include hf_generation and hf_loss sections")
    hf_generation_config = config.hf_generation
    hf_loss_config = config.hf_loss
    if device is not None:
        hf_generation_config = replace(hf_generation_config, device=device)
        hf_loss_config = replace(hf_loss_config, device=device)
    bundle = generate_dataset(config.dataset)
    prompt_records = render_prompts(bundle.all_samples, config.prompt_template_ids)
    generation_records = run_hf_generation(
        bundle.all_samples,
        prompt_template_ids=config.prompt_template_ids,
        config=hf_generation_config,
    )
    targets = {sample.sample_id: sample.canary for sample in bundle.all_samples}
    extraction_results = evaluate_generation_extractions(generation_records, targets)
    loss_records = score_samples_with_hf(bundle.all_samples, config=hf_loss_config)
    pair_records = build_matched_pair_records(bundle.members, bundle.non_members)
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
    artifact_dir = Path(output_dir) / "artifacts"
    write_jsonl(artifact_dir / "samples.jsonl", bundle.all_samples, required_fields=SAMPLE_FIELDS)
    write_jsonl(
        artifact_dir / "matched_pairs.jsonl",
        pair_records,
        required_fields=MATCHED_PAIR_FIELDS,
    )
    write_jsonl(artifact_dir / "prompts.jsonl", prompt_records, required_fields=PROMPT_FIELDS)
    write_jsonl(
        artifact_dir / "hf_generations.jsonl",
        generation_records,
        required_fields=GENERATION_FIELDS,
    )
    write_jsonl(
        artifact_dir / "extraction_results.jsonl",
        extraction_results,
        required_fields=EXTRACTION_FIELDS,
    )
    write_jsonl(
        artifact_dir / "hf_loss_scores.jsonl",
        loss_records,
        required_fields=LOSS_SCORE_FIELDS,
    )
    write_jsonl(artifact_dir / "mia_pairs.jsonl", mia_pair_records, required_fields=MIA_PAIR_FIELDS)
    write_json(artifact_dir / "mia_summary.json", mia_summary.to_dict())
    write_jsonl(
        artifact_dir / "groupwise_summary.jsonl",
        group_summary,
        required_fields=GROUP_SUMMARY_FIELDS,
    )
    write_json(
        artifact_dir / "privacy_summary.json",
        {
            "experiment_id": config.experiment_id,
            "model_name": hf_generation_config.model_name,
            "pairwise_mia_accuracy": mia_summary.pairwise_mia_accuracy,
            "pairwise_mia_privacy_gap": privacy_gap(group_pairwise) if group_pairwise else 0.0,
            "group_count": len(group_summary),
        },
    )
    return {
        "experiment_id": config.experiment_id,
        "model_name": hf_generation_config.model_name,
        "generation_count": len(generation_records),
        "loss_score_count": len(loss_records),
        "extraction_result_count": len(extraction_results),
        "pairwise_mia_accuracy": mia_summary.pairwise_mia_accuracy,
        "artifact_dir": str(artifact_dir),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run optional HuggingFace inference smoke.")
    parser.add_argument("--config", default=str(DEFAULT_HF_CONFIG), help="HF smoke JSON config path.")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for generated HF smoke artifacts.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default=None,
        help="Override config device for both generation and loss scoring.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run_hf_smoke(args.config, output_dir=args.output_dir, device=args.device)
    except HFBackendError as exc:
        print(f"HF smoke skipped: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
