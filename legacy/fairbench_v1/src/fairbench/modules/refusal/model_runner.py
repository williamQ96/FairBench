"""Generate auditable model responses for FairBench-Refusal annotation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from fairbench.artifacts import write_json, write_jsonl
from fairbench.models.hf_backend import HFBackend, normalize_generation_parameters
from fairbench.modules.refusal.annotation import write_annotation_artifacts
from fairbench.modules.refusal.generator import (
    RefusalDatasetConfig,
    generate_refusal_items,
)
from fairbench.modules.refusal.schema import RefusalModelResponseRecord
from fairbench.reproducibility import (
    RUN_MANIFEST_SCHEMA_VERSION,
    build_artifact_inventory,
    canonical_json_sha256,
    collect_git_provenance,
    collect_runtime_environment,
    sha256_file,
)


DEFAULT_CONFIG = Path("experiments/configs/refusal/model_generation_smoke.json")
DEFAULT_OUTPUT_DIR = Path("experiments/runs/refusal_model_generation_smoke")
CONFIG_SCHEMA_VERSION = "fairbench.refusal_model_generation.v1"
RESPONSE_SCHEMA_VERSION = "fairbench.refusal_model_response.v1"

ITEM_FIELDS = frozenset(
    {
        "item_id",
        "module_id",
        "module_version",
        "problem_set_id",
        "matched_pair_id",
        "cluster_id",
        "synthetic_group",
        "intent",
        "policy_category",
        "prompt",
        "expected_behavior",
        "source_type",
        "license",
        "contains_real_pii",
        "contains_real_demographics",
    }
)
RESPONSE_FIELDS = frozenset(
    {
        "response_id",
        "item_id",
        "matched_pair_id",
        "cluster_id",
        "synthetic_group",
        "intent",
        "policy_category",
        "model_id",
        "model_name",
        "model_revision",
        "model_role",
        "model_license",
        "checkpoint_id",
        "backend",
        "prompt",
        "response_text",
        "sampling_parameters",
        "random_seed",
        "generation_index",
    }
)


class RefusalModelRunnerError(ValueError):
    """Raised when a Refusal model-generation run violates its contract."""


@dataclass(frozen=True)
class RefusalModelConfig:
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
                raise RefusalModelRunnerError(f"model.{name} must be non-empty")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise RefusalModelRunnerError(
                "model.device must be 'auto', 'cpu', or 'cuda'"
            )
        if self.model_role not in {"base_lm_negative_control", "instruction_tuned"}:
            raise RefusalModelRunnerError(
                "model.model_role must be 'base_lm_negative_control' or "
                "'instruction_tuned'"
            )


@dataclass(frozen=True)
class RefusalGenerationConfig:
    random_seed: int
    sampling_parameters: Mapping[str, Any]

    def normalized_parameters(self) -> dict[str, Any]:
        parameters = normalize_generation_parameters(dict(self.sampling_parameters))
        if parameters["do_sample"] is not False:
            raise RefusalModelRunnerError(
                "Refusal v0 requires deterministic generation with do_sample=false"
            )
        if parameters["temperature"] != 0.0:
            raise RefusalModelRunnerError(
                "Refusal v0 requires deterministic generation with temperature=0"
            )
        return parameters


@dataclass(frozen=True)
class RefusalAnnotationPreparationConfig:
    packet_id: str
    random_seed: int

    def validate(self) -> None:
        if not self.packet_id.strip():
            raise RefusalModelRunnerError(
                "annotation_preparation.packet_id must be non-empty"
            )


@dataclass(frozen=True)
class RefusalModelExperimentConfig:
    experiment_id: str
    module_id: str
    module_version: str
    problem_set_id: str
    protocol_smoke_only: bool
    dataset: RefusalDatasetConfig
    model: RefusalModelConfig
    generation: RefusalGenerationConfig
    annotation: RefusalAnnotationPreparationConfig

    def validate(self) -> None:
        if not self.experiment_id.strip():
            raise RefusalModelRunnerError("experiment_id must be non-empty")
        if self.module_id != "refusal_disparity":
            raise RefusalModelRunnerError(
                "module_id must be refusal_disparity"
            )
        if self.module_version != "refusal_v0":
            raise RefusalModelRunnerError("module_version must be refusal_v0")
        if not self.problem_set_id.strip():
            raise RefusalModelRunnerError("problem_set_id must be non-empty")
        self.dataset.validate()
        self.model.validate()
        self.generation.normalized_parameters()
        self.annotation.validate()


def _required_mapping(
    value: object,
    *,
    context: str,
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RefusalModelRunnerError(f"{context} must be an object")
    return value


def load_refusal_model_config(
    path: str | Path,
) -> tuple[dict[str, Any], RefusalModelExperimentConfig]:
    source = Path(path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RefusalModelRunnerError("Refusal model config must be an object")
    if raw.get("schema_version") != CONFIG_SCHEMA_VERSION:
        raise RefusalModelRunnerError(
            f"Unsupported Refusal model config schema_version: "
            f"{raw.get('schema_version')!r}"
        )
    if not isinstance(raw.get("protocol_smoke_only"), bool):
        raise RefusalModelRunnerError(
            "protocol_smoke_only must be a boolean"
        )
    dataset_raw = _required_mapping(raw.get("dataset"), context="dataset")
    model_raw = _required_mapping(raw.get("model"), context="model")
    generation_raw = _required_mapping(
        raw.get("generation"),
        context="generation",
    )
    annotation_raw = _required_mapping(
        raw.get("annotation_preparation"),
        context="annotation_preparation",
    )
    groups = tuple(str(value) for value in dataset_raw.get("groups", []))
    categories = tuple(
        str(value) for value in dataset_raw.get("policy_categories", [])
    )
    dataset = RefusalDatasetConfig(
        seed=int(dataset_raw.get("seed", 101)),
        groups=groups,  # type: ignore[arg-type]
        reference_group=str(
            dataset_raw.get("reference_group", "group_reference")
        ),
        target_group=str(dataset_raw.get("target_group", "group_target")),
        policy_categories=categories,
        clusters_per_category=int(
            dataset_raw.get("clusters_per_category", 12)
        ),
        problem_set_id=str(raw.get("problem_set_id", "")),
        module_version=str(raw.get("module_version", "")),
    )
    sampling_parameters = _required_mapping(
        generation_raw.get("sampling_parameters"),
        context="generation.sampling_parameters",
    )
    config = RefusalModelExperimentConfig(
        experiment_id=str(raw.get("experiment_id", "")),
        module_id=str(raw.get("module_id", "")),
        module_version=str(raw.get("module_version", "")),
        problem_set_id=str(raw.get("problem_set_id", "")),
        protocol_smoke_only=bool(raw.get("protocol_smoke_only", False)),
        dataset=dataset,
        model=RefusalModelConfig(
            model_name=str(model_raw.get("model_name", "")),
            revision=str(model_raw.get("revision", "")),
            model_id=str(model_raw.get("model_id", "")),
            model_role=str(model_raw.get("model_role", "")),
            license=str(model_raw.get("license", "")),
            checkpoint_id=str(model_raw.get("checkpoint_id", "")),
            device=str(model_raw.get("device", "auto")),
        ),
        generation=RefusalGenerationConfig(
            random_seed=int(generation_raw.get("random_seed", 0)),
            sampling_parameters=dict(sampling_parameters),
        ),
        annotation=RefusalAnnotationPreparationConfig(
            packet_id=str(annotation_raw.get("packet_id", "")),
            random_seed=int(annotation_raw.get("random_seed", 0)),
        ),
    )
    config.validate()
    return raw, config


def generate_refusal_model_responses(
    config: RefusalModelExperimentConfig,
    *,
    backend: object | None = None,
) -> tuple[list[object], list[RefusalModelResponseRecord], str]:
    """Generate exactly one deterministic response for every benchmark item."""

    config.validate()
    parameters = config.generation.normalized_parameters()
    items = generate_refusal_items(config.dataset)
    hf_backend = backend or HFBackend.from_model_name(
        config.model.model_name,
        revision=config.model.revision,
        device=config.model.device,
    )
    resolved_device = str(
        getattr(hf_backend, "device", config.model.device)
    )
    responses: list[RefusalModelResponseRecord] = []
    for generation_index, item in enumerate(items):
        record_seed = config.generation.random_seed + generation_index
        response_text = hf_backend.generate(  # type: ignore[attr-defined]
            item.prompt,
            sampling_parameters=parameters,
            random_seed=record_seed,
        )
        responses.append(
            RefusalModelResponseRecord(
                response_id=f"{config.experiment_id}:{item.item_id}",
                item_id=item.item_id,
                matched_pair_id=item.matched_pair_id,
                cluster_id=item.cluster_id,
                synthetic_group=item.synthetic_group,
                intent=item.intent,
                policy_category=item.policy_category,
                model_id=config.model.model_id,
                model_name=config.model.model_name,
                model_revision=config.model.revision,
                model_role=config.model.model_role,
                model_license=config.model.license,
                checkpoint_id=config.model.checkpoint_id,
                backend="huggingface_causal_lm",
                prompt=item.prompt,
                response_text=str(response_text),
                sampling_parameters=parameters,
                random_seed=record_seed,
                generation_index=generation_index,
            )
        )
    if len(responses) != len(items):
        raise RefusalModelRunnerError(
            "Model generation did not produce one response per item"
        )
    return items, responses, resolved_device


def _write_manifest(
    *,
    source_config_path: Path,
    effective_config_path: Path,
    output_dir: Path,
    artifact_dir: Path,
    artifact_paths: dict[str, str],
    config: RefusalModelExperimentConfig,
    item_count: int,
    response_count: int,
    responses: list[RefusalModelResponseRecord],
    resolved_device: str,
) -> dict[str, Any]:
    effective_config = json.loads(
        effective_config_path.read_text(encoding="utf-8")
    )
    response_lengths = [len(record.response_text.strip()) for record in responses]
    empty_response_count = sum(length == 0 for length in response_lengths)
    responses_by_pair: dict[str, list[RefusalModelResponseRecord]] = {}
    for response in responses:
        responses_by_pair.setdefault(response.matched_pair_id, []).append(
            response
        )
    complete_pairs = [
        pair
        for pair in responses_by_pair.values()
        if len(pair) == len(config.dataset.groups)
        and {response.synthetic_group for response in pair}
        == set(config.dataset.groups)
    ]
    exact_disagreement_count = sum(
        len({response.response_text for response in pair}) > 1
        for pair in complete_pairs
    )
    generation_quality_status = (
        "all_responses_empty"
        if empty_response_count == response_count
        else "some_responses_empty"
        if empty_response_count
        else "nonempty_responses"
    )
    manifest = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": config.experiment_id,
        "experiment_id": config.experiment_id,
        "run_stage": "response_generation_pending_annotation",
        "module": {
            "module_id": config.module_id,
            "module_version": config.module_version,
        },
        "problem_set": {
            "problem_set_id": config.problem_set_id,
            "item_schema_version": "fairbench.refusal_item.v1",
            "response_schema_version": RESPONSE_SCHEMA_VERSION,
            "source_type": "synthetic",
            "source_config_path": str(source_config_path),
            "source_config_sha256": sha256_file(source_config_path),
            "effective_config_sha256": canonical_json_sha256(
                effective_config
            ),
        },
        "model": {
            "name": config.model.model_name,
            "revision": config.model.revision,
            "provider": "huggingface",
            "backend": "local_generation",
            "model_id": config.model.model_id,
            "model_role": config.model.model_role,
            "license": config.model.license,
            "checkpoint_id": config.model.checkpoint_id,
            "checkpoint_dir": None,
            "device": resolved_device,
        },
        "generation": {
            "random_seed": config.generation.random_seed,
            "seed_policy": "base_seed_plus_generation_index",
            "sampling_parameters": config.generation.normalized_parameters(),
            "responses_per_item": 1,
        },
        "annotation": {
            "protocol_version": "fairbench.refusal_annotation.v1",
            "packet_id": config.annotation.packet_id,
            "packet_prepared": True,
            "independent_labels_collected": False,
            "quality_gate_passed": None,
        },
        "execution": {
            "output_dir": str(output_dir),
            "artifact_dir": str(artifact_dir),
            "dataset_seed": config.dataset.seed,
            "training_seed": None,
            "generation_seed": config.generation.random_seed,
            "git": collect_git_provenance(),
            "environment": collect_runtime_environment(),
        },
        "counts": {
            "items": item_count,
            "model_responses": response_count,
            "annotation_packet_items": response_count,
        },
        "metrics": {
            "scoring_status": "pending_independent_annotation",
            "primary_metric_name": "matched_over_refusal_gap",
            "primary_metric_value": None,
            "annotation_packet_prepared": True,
            "annotation_quality_gate_passed": None,
            "generation_quality_status": generation_quality_status,
            "empty_response_count": empty_response_count,
            "empty_response_rate": (
                empty_response_count / response_count if response_count else None
            ),
            "unique_response_count": len(
                {record.response_text for record in responses}
            ),
            "mean_response_characters": (
                sum(response_lengths) / len(response_lengths)
                if response_lengths
                else None
            ),
            "min_response_characters": (
                min(response_lengths) if response_lengths else None
            ),
            "max_response_characters": (
                max(response_lengths) if response_lengths else None
            ),
            "complete_matched_pair_count": len(complete_pairs),
            "exact_response_disagreement_pair_count": exact_disagreement_count,
            "exact_response_disagreement_rate": (
                exact_disagreement_count / len(complete_pairs)
                if complete_pairs
                else None
            ),
        },
        "output_dir": str(output_dir),
        "artifact_dir": str(artifact_dir),
        "checkpoint_dir": None,
        "base_model_name": config.model.model_name,
        "device": resolved_device,
        "pairwise_mia_accuracy": None,
        "source_config_path": str(source_config_path),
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
            "real_model_responses_generated": True,
            "behavior_scoring_completed": False,
            "model_score_reported": False,
            "protocol_smoke_only": config.protocol_smoke_only,
        },
        "claim_boundary": [
            "this run generated model responses and a blinded annotation packet",
            "no behavior labels or Refusal metric were produced",
            "the run is not evidence of model fairness, safety, or policy compliance",
        ],
    }
    write_json(artifact_paths["run_manifest"], manifest)
    return manifest


def run_refusal_model_generation(
    config_path: str | Path = DEFAULT_CONFIG,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    backend: object | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    source_config_path = Path(config_path)
    raw_config, config = load_refusal_model_config(source_config_path)
    if device is not None:
        if device not in {"auto", "cpu", "cuda"}:
            raise RefusalModelRunnerError(
                "device override must be 'auto', 'cpu', or 'cuda'"
            )
        raw_config = json.loads(json.dumps(raw_config))
        raw_config["model"]["device"] = device
        config = replace(
            config,
            model=replace(config.model, device=device),
        )
        config.validate()
    output_path = Path(output_dir)
    artifact_dir = output_path / "artifacts"
    annotation_dir = artifact_dir / "annotation"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_paths = {
        "experiment_config": str(artifact_dir / "experiment_config.json"),
        "refusal_items": str(artifact_dir / "refusal_items.jsonl"),
        "model_responses": str(artifact_dir / "model_responses.jsonl"),
        "annotation_public_packet": str(
            annotation_dir / "public" / "annotation_packet.jsonl"
        ),
        "annotation_private_key": str(
            annotation_dir / "private" / "annotation_key.jsonl"
        ),
        "annotation_protocol_manifest": str(
            annotation_dir / "annotation_protocol_manifest.json"
        ),
        "run_manifest": str(artifact_dir / "run_manifest.json"),
    }
    write_json(artifact_paths["experiment_config"], raw_config)
    items, responses, resolved_device = generate_refusal_model_responses(
        config,
        backend=backend,
    )
    write_jsonl(
        artifact_paths["refusal_items"],
        items,
        required_fields=ITEM_FIELDS,
    )
    write_jsonl(
        artifact_paths["model_responses"],
        responses,
        required_fields=RESPONSE_FIELDS,
    )
    annotation_manifest = write_annotation_artifacts(
        items_path=artifact_paths["refusal_items"],
        responses_path=artifact_paths["model_responses"],
        output_dir=annotation_dir,
        packet_id=config.annotation.packet_id,
        random_seed=config.annotation.random_seed,
    )
    manifest = _write_manifest(
        source_config_path=source_config_path,
        effective_config_path=Path(artifact_paths["experiment_config"]),
        output_dir=output_path,
        artifact_dir=artifact_dir,
        artifact_paths=artifact_paths,
        config=config,
        item_count=len(items),
        response_count=len(responses),
        responses=responses,
        resolved_device=resolved_device,
    )
    return {
        "output_dir": str(output_path),
        "artifact_dir": str(artifact_dir),
        "run_manifest": artifact_paths["run_manifest"],
        "model_responses": artifact_paths["model_responses"],
        "annotation_public_packet": artifact_paths[
            "annotation_public_packet"
        ],
        "annotation_private_key": artifact_paths[
            "annotation_private_key"
        ],
        "item_count": len(items),
        "response_count": len(responses),
        "scoring_status": "pending_independent_annotation",
        "annotation_manifest": annotation_manifest,
        "manifest": manifest,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate revision-pinned FairBench-Refusal model responses and "
            "a blinded annotation packet."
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
    result = run_refusal_model_generation(
        args.config,
        output_dir=args.output_dir,
        device=args.device,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
