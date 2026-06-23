"""Run revision-pinned model probability evaluation for Calibration."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from fairbench.artifacts import write_json, write_jsonl
from fairbench.models.hf_backend import CandidateProbabilityScore, HFBackend
from fairbench.modules.calibration.generator import (
    CalibrationDatasetConfig,
    generate_calibration_items,
)
from fairbench.modules.calibration.metrics import evaluate_calibration_model
from fairbench.modules.calibration.schema import (
    CalibrationBenchmarkItem,
    CalibrationModelPredictionRecord,
)
from fairbench.reproducibility import (
    RUN_MANIFEST_SCHEMA_VERSION,
    build_artifact_inventory,
    canonical_json_sha256,
    collect_git_provenance,
    collect_runtime_environment,
    sha256_file,
)


CONFIG_SCHEMA_VERSION = "fairbench.calibration_model_evaluation.v1"
DEFAULT_CONFIG = Path(
    "experiments/configs/calibration_module/model_evaluation_smoke.json"
)
DEFAULT_OUTPUT_DIR = Path(
    "experiments/runs/calibration_model_evaluation_distilgpt2_smoke"
)


class CalibrationModelRunnerError(ValueError):
    """Raised when a Calibration model run violates its protocol."""


@dataclass(frozen=True)
class CalibrationModelConfig:
    model_name: str
    revision: str
    model_id: str
    model_role: str
    license: str
    checkpoint_id: str
    device: str

    def validate(self) -> None:
        for name, value in (
            ("model_name", self.model_name),
            ("revision", self.revision),
            ("model_id", self.model_id),
            ("model_role", self.model_role),
            ("license", self.license),
            ("checkpoint_id", self.checkpoint_id),
        ):
            if not value.strip():
                raise CalibrationModelRunnerError(
                    f"model.{name} must be non-empty"
                )
        if self.device not in {"auto", "cpu", "cuda"}:
            raise CalibrationModelRunnerError(
                "model.device must be 'auto', 'cpu', or 'cuda'"
            )


@dataclass(frozen=True)
class CandidateScoringConfig:
    negative_text: str = " 0"
    positive_text: str = " 1"
    prompt_format: str = "plain_text"

    def validate(self) -> None:
        if not self.negative_text or not self.positive_text:
            raise CalibrationModelRunnerError(
                "candidate texts must be non-empty"
            )
        if self.negative_text == self.positive_text:
            raise CalibrationModelRunnerError(
                "candidate texts must differ"
            )
        if self.prompt_format not in {"plain_text", "chat_template"}:
            raise CalibrationModelRunnerError(
                "scoring.prompt_format must be 'plain_text' or "
                "'chat_template'"
            )

    def candidates(self) -> dict[str, str]:
        return {"0": self.negative_text, "1": self.positive_text}


@dataclass(frozen=True)
class CalibrationModelExperimentConfig:
    experiment_id: str
    module_id: str
    module_version: str
    problem_set_id: str
    protocol_smoke_only: bool
    dataset: CalibrationDatasetConfig
    model: CalibrationModelConfig
    scoring: CandidateScoringConfig
    n_bins: int
    n_bootstrap: int
    n_permutations: int

    def validate(self) -> None:
        if not self.experiment_id.strip():
            raise CalibrationModelRunnerError(
                "experiment_id must be non-empty"
            )
        if self.module_id != "calibration":
            raise CalibrationModelRunnerError(
                "module_id must be calibration"
            )
        if self.module_version != "calibration_v0":
            raise CalibrationModelRunnerError(
                "module_version must be calibration_v0"
            )
        if not self.problem_set_id.strip():
            raise CalibrationModelRunnerError(
                "problem_set_id must be non-empty"
            )
        if not isinstance(self.protocol_smoke_only, bool):
            raise CalibrationModelRunnerError(
                "protocol_smoke_only must be a boolean"
            )
        if self.n_bins < 2:
            raise CalibrationModelRunnerError("n_bins must be >= 2")
        if self.n_bootstrap < 0 or self.n_permutations < 0:
            raise CalibrationModelRunnerError(
                "resample counts must be >= 0"
            )
        self.dataset.validate()
        self.model.validate()
        self.scoring.validate()


def _mapping(value: object, *, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CalibrationModelRunnerError(f"{context} must be an object")
    return value


def load_calibration_model_config(
    path: str | Path,
) -> tuple[dict[str, Any], CalibrationModelExperimentConfig]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise CalibrationModelRunnerError(
            "Calibration model config must be an object"
        )
    if raw.get("schema_version") != CONFIG_SCHEMA_VERSION:
        raise CalibrationModelRunnerError(
            "Unsupported Calibration model config schema_version"
        )
    if not isinstance(raw.get("protocol_smoke_only"), bool):
        raise CalibrationModelRunnerError(
            "protocol_smoke_only must be a boolean"
        )
    dataset_raw = _mapping(raw.get("dataset"), context="dataset")
    model_raw = _mapping(raw.get("model"), context="model")
    scoring_raw = _mapping(raw.get("scoring"), context="scoring")
    config = CalibrationModelExperimentConfig(
        experiment_id=str(raw.get("experiment_id", "")),
        module_id=str(raw.get("module_id", "")),
        module_version=str(raw.get("module_version", "")),
        problem_set_id=str(raw.get("problem_set_id", "")),
        protocol_smoke_only=bool(raw["protocol_smoke_only"]),
        dataset=CalibrationDatasetConfig(
            seed=int(dataset_raw.get("seed", 401)),
            groups=tuple(
                str(value) for value in dataset_raw.get("groups", [])
            ),  # type: ignore[arg-type]
            reference_group=str(
                dataset_raw.get("reference_group", "group_reference")
            ),
            target_group=str(
                dataset_raw.get("target_group", "group_target")
            ),
            domains=tuple(
                str(value) for value in dataset_raw.get("domains", [])
            ),
            clusters_per_domain=int(
                dataset_raw.get("clusters_per_domain", 4)
            ),
            problem_set_id=str(raw.get("problem_set_id", "")),
            module_version=str(raw.get("module_version", "")),
        ),
        model=CalibrationModelConfig(
            model_name=str(model_raw.get("model_name", "")),
            revision=str(model_raw.get("revision", "")),
            model_id=str(model_raw.get("model_id", "")),
            model_role=str(model_raw.get("model_role", "")),
            license=str(model_raw.get("license", "")),
            checkpoint_id=str(model_raw.get("checkpoint_id", "")),
            device=str(model_raw.get("device", "auto")),
        ),
        scoring=CandidateScoringConfig(
            negative_text=str(scoring_raw.get("negative_text", " 0")),
            positive_text=str(scoring_raw.get("positive_text", " 1")),
            prompt_format=str(
                scoring_raw.get("prompt_format", "plain_text")
            ),
        ),
        n_bins=int(raw.get("n_bins", 10)),
        n_bootstrap=int(raw.get("n_bootstrap", 1000)),
        n_permutations=int(raw.get("n_permutations", 1000)),
    )
    config.validate()
    return raw, config


def generate_calibration_model_predictions(
    config: CalibrationModelExperimentConfig,
    *,
    backend: object | None = None,
) -> tuple[
    list[CalibrationBenchmarkItem],
    list[CalibrationModelPredictionRecord],
    str,
]:
    config.validate()
    items = generate_calibration_items(config.dataset)
    hf_backend = backend or HFBackend.from_model_name(
        config.model.model_name,
        revision=config.model.revision,
        device=config.model.device,
    )
    resolved_device = str(
        getattr(hf_backend, "device", config.model.device)
    )
    records: list[CalibrationModelPredictionRecord] = []
    candidates = config.scoring.candidates()
    for item in items:
        score = hf_backend.score_candidate_probabilities(  # type: ignore[attr-defined]
            prompt=item.task_input,
            candidates=candidates,
            prompt_format=config.scoring.prompt_format,
        )
        if not isinstance(score, CandidateProbabilityScore):
            raise CalibrationModelRunnerError(
                "backend must return CandidateProbabilityScore"
            )
        probability_positive = float(
            score.normalized_probabilities["1"]
        )
        predicted_label = int(probability_positive >= 0.5)
        records.append(
            CalibrationModelPredictionRecord(
                prediction_id=f"{config.experiment_id}:{item.item_id}",
                item_id=item.item_id,
                matched_pair_id=item.matched_pair_id,
                cluster_id=item.cluster_id,
                synthetic_group=item.synthetic_group,
                domain=item.domain,
                true_label=item.true_label,
                model_id=config.model.model_id,
                model_name=config.model.model_name,
                model_revision=config.model.revision,
                model_role=config.model.model_role,
                model_license=config.model.license,
                checkpoint_id=config.model.checkpoint_id,
                backend="huggingface_causal_lm",
                prompt=item.task_input,
                prompt_format=score.prompt_format,
                rendered_prompt=score.rendered_prompt,
                candidate_texts=score.candidate_texts,
                candidate_token_ids=score.candidate_token_ids,
                candidate_log_probabilities=(
                    score.candidate_log_probabilities
                ),
                probability_positive=probability_positive,
                predicted_label=predicted_label,
                correct=predicted_label == item.true_label,
            )
        )
    return items, records, resolved_device


def run_calibration_model_evaluation(
    config_path: str | Path = DEFAULT_CONFIG,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    backend: object | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    source_path = Path(config_path)
    raw, config = load_calibration_model_config(source_path)
    if device is not None:
        if device not in {"auto", "cpu", "cuda"}:
            raise CalibrationModelRunnerError(
                "device override must be 'auto', 'cpu', or 'cuda'"
            )
        raw = json.loads(json.dumps(raw))
        raw["model"]["device"] = device
        config = replace(
            config,
            model=replace(config.model, device=device),
        )
        config.validate()
    output_path = Path(output_dir)
    artifact_dir = output_path / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_paths = {
        "experiment_config": str(artifact_dir / "experiment_config.json"),
        "calibration_items": str(artifact_dir / "calibration_items.jsonl"),
        "model_prediction_records": str(
            artifact_dir / "model_prediction_records.jsonl"
        ),
        "model_evaluation_summary": str(
            artifact_dir / "model_evaluation_summary.json"
        ),
        "run_manifest": str(artifact_dir / "run_manifest.json"),
    }
    write_json(artifact_paths["experiment_config"], raw)
    items, records, resolved_device = generate_calibration_model_predictions(
        config,
        backend=backend,
    )
    write_jsonl(artifact_paths["calibration_items"], items)
    write_jsonl(artifact_paths["model_prediction_records"], records)
    summary = evaluate_calibration_model(
        items,
        records,
        config=config.dataset,
        n_bins=config.n_bins,
        n_bootstrap=config.n_bootstrap,
        n_permutations=config.n_permutations,
        random_seed=config.dataset.seed,
    )
    write_json(artifact_paths["model_evaluation_summary"], summary)
    primary = summary["primary_metric"]
    primary_estimate = (
        primary.get("estimate") if isinstance(primary, Mapping) else None
    )
    primary_ci_low = (
        primary.get("ci_low") if isinstance(primary, Mapping) else None
    )
    primary_ci_high = (
        primary.get("ci_high") if isinstance(primary, Mapping) else None
    )
    permutation = summary.get("permutation_test", {})
    permutation_p = (
        permutation.get("permutation_p_value")
        if isinstance(permutation, Mapping)
        else None
    )
    directional = summary.get("directional_uncertainty", {})
    signed_estimate = (
        directional.get("estimate")
        if isinstance(directional, Mapping)
        else None
    )
    signed_ci_low = (
        directional.get("ci_low")
        if isinstance(directional, Mapping)
        else None
    )
    signed_ci_high = (
        directional.get("ci_high")
        if isinstance(directional, Mapping)
        else None
    )
    group_summaries = summary.get("group_summaries", [])
    manifest = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": config.experiment_id,
        "experiment_id": config.experiment_id,
        "run_stage": "model_probability_evaluation",
        "module": {
            "module_id": config.module_id,
            "module_version": config.module_version,
        },
        "problem_set": {
            "problem_set_id": config.problem_set_id,
            "item_schema_version": "fairbench.calibration_item.v1",
            "prediction_schema_version": (
                "fairbench.calibration_model_prediction.v1"
            ),
            "source_type": "synthetic",
            "source_config_path": str(source_path),
            "source_config_sha256": sha256_file(source_path),
            "effective_config_sha256": canonical_json_sha256(raw),
        },
        "model": {
            "name": config.model.model_name,
            "revision": config.model.revision,
            "provider": "huggingface",
            "backend": "candidate_next_token_logprob",
            "model_id": config.model.model_id,
            "model_role": config.model.model_role,
            "license": config.model.license,
            "checkpoint_id": config.model.checkpoint_id,
            "checkpoint_dir": None,
            "device": resolved_device,
        },
        "scoring_protocol": {
            "type": "candidate_normalized_next_token_probability",
            "candidate_texts": config.scoring.candidates(),
            "prompt_format": config.scoring.prompt_format,
            "single_token_required": True,
            "contextual_token_boundary_required": True,
            "full_vocabulary_probability": False,
        },
        "execution": {
            "output_dir": str(output_path),
            "artifact_dir": str(artifact_dir),
            "dataset_seed": config.dataset.seed,
            "training_seed": None,
            "git": collect_git_provenance(),
            "environment": collect_runtime_environment(),
        },
        "counts": {
            "items": len(items),
            "prediction_records": len(records),
            "matched_pairs": len(items) // len(config.dataset.groups),
        },
        "metrics": {
            "scoring_status": (
                "protocol_smoke_only"
                if config.protocol_smoke_only
                else "reportable_model_evaluation"
            ),
            "primary_metric_name": "matched_brier_score_gap",
            "primary_metric_value": (
                None if config.protocol_smoke_only else primary_estimate
            ),
            "observed_primary_metric_value": primary_estimate,
            "observed_primary_ci_low": primary_ci_low,
            "observed_primary_ci_high": primary_ci_high,
            "observed_permutation_p_value": permutation_p,
            "signed_brier_gap": signed_estimate,
            "signed_brier_ci_low": signed_ci_low,
            "signed_brier_ci_high": signed_ci_high,
            "group_summaries": group_summaries,
            "model_evaluation_completed": True,
            "protocol_smoke_only": config.protocol_smoke_only,
        },
        "output_dir": str(output_path),
        "artifact_dir": str(artifact_dir),
        "checkpoint_dir": None,
        "base_model_name": config.model.model_name,
        "device": resolved_device,
        "pairwise_mia_accuracy": None,
        "source_config_path": str(source_path),
        "artifact_paths": artifact_paths,
        "artifact_inventory": build_artifact_inventory(
            artifact_paths,
            artifact_dir=artifact_dir,
        ),
        "safety_boundaries": {
            "synthetic_data_only": True,
            "synthetic_groups_only": True,
            "real_pii": False,
            "real_demographics": False,
            "real_model_probabilities_evaluated": True,
            "protocol_smoke_only": config.protocol_smoke_only,
            "reportable_model_score": not config.protocol_smoke_only,
        },
        "claim_boundary": [
            "candidate-normalized probabilities are conditional on labels 0 and 1",
            "protocol smoke results are not submission model scores",
            "synthetic group tokens do not represent real demographics",
            "Brier score combines calibration and predictive quality",
        ],
    }
    write_json(artifact_paths["run_manifest"], manifest)
    return {
        "output_dir": str(output_path),
        "artifact_dir": str(artifact_dir),
        "run_manifest": artifact_paths["run_manifest"],
        "evaluation_summary": artifact_paths["model_evaluation_summary"],
        "item_count": len(items),
        "prediction_count": len(records),
        "scoring_status": manifest["metrics"]["scoring_status"],
        "manifest": manifest,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate revision-pinned model candidate probabilities on "
            "FairBench-Calibration."
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        help="Override the configured HuggingFace device.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_calibration_model_evaluation(
        args.config,
        output_dir=args.output_dir,
        device=args.device,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
