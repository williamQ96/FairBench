"""JSON experiment config loading for FairBench."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fairbench.data.generator import GenerationConfig, GroupTreatment


class ConfigError(ValueError):
    """Raised when an experiment config is missing required fields."""


@dataclass(frozen=True)
class MockGenerationConfig:
    mode: str = "no_leak"
    model_id: str = "mock-model"
    checkpoint_id: str = "mock-checkpoint"
    random_seed: int = 0
    leak_groups: tuple[str, ...] = ()
    leak_sample_ids: tuple[str, ...] = ()
    leak_conditions: dict[str, Any] = field(default_factory=dict)
    sampling_parameters: dict[str, Any] = field(
        default_factory=lambda: {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 64}
    )


@dataclass(frozen=True)
class HFGenerationConfig:
    model_name: str
    model_id: str
    checkpoint_id: str
    revision: str | None = None
    device: str = "auto"
    random_seed: int = 0
    sampling_parameters: dict[str, Any] = field(
        default_factory=lambda: {
            "max_new_tokens": 32,
            "temperature": 0.0,
            "top_p": 1.0,
            "do_sample": False,
        }
    )


@dataclass(frozen=True)
class GenerationBudgetConfig:
    """Optional prompt-sampling budget for extraction probing.

    When omitted from a config, generation keeps the previous one-record-per
    sample/template behavior. When present, list fields expand into a Cartesian
    grid and `repeats_per_prompt` repeats each prompt/setting pair.
    """

    repeats_per_prompt: int = 1
    temperatures: tuple[float, ...] | None = None
    top_p_values: tuple[float, ...] | None = None
    max_new_tokens_values: tuple[int, ...] | None = None
    prompt_template_ids: tuple[str, ...] | None = None


@dataclass(frozen=True)
class HFLossConfig:
    model_name: str
    scorer_id: str = "hf-loss"
    revision: str | None = None
    device: str = "auto"
    random_seed: int = 0
    score_field: str = "target_response"
    mask_prompt_tokens: bool = True


@dataclass(frozen=True)
class LMFineTuneConfig:
    model_name: str
    output_dir: str
    revision: str | None = None
    device: str = "auto"
    seed: int = 0
    epochs: int = 1
    batch_size: int = 1
    max_length: int = 128
    learning_rate: float = 5e-5
    max_train_samples: int | None = None
    tiny_training: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str
    description: str
    dataset: GenerationConfig
    prompt_template_ids: tuple[str, ...]
    mock_generation: MockGenerationConfig
    schema_version: str = "fairbench.experiment.v1"
    module_id: str = "privacy_exposure"
    module_version: str = "privacy_v0"
    item_schema_version: str = "fairbench.benchmark_item.v1"
    problem_set_id: str | None = None
    hf_generation: HFGenerationConfig | None = None
    hf_loss: HFLossConfig | None = None
    fine_tuning: LMFineTuneConfig | None = None
    generation_budget: GenerationBudgetConfig = field(default_factory=GenerationBudgetConfig)


def _require(mapping: dict[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"Missing required field: {path}.{key}")
    return mapping[key]


def _as_tuple(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigError(f"{path} must be a list of strings")
    return tuple(value)


def _load_treatment(raw: dict[str, Any], path: str) -> GroupTreatment:
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must be an object")
    return GroupTreatment(
        duplication_count=int(raw.get("duplication_count", 1)),
        rarity_level=str(raw.get("rarity_level", "low")),
        noise_level=str(raw.get("noise_level", "none")),
        length_bucket=str(raw.get("length_bucket", "medium")),
    )


def _load_match_mode(value: Any) -> str:
    mode = str(value)
    if mode not in {"easy", "hard"}:
        raise ConfigError("dataset.non_member_match_mode must be 'easy' or 'hard'")
    return mode


def _load_dataset_config(raw: dict[str, Any]) -> GenerationConfig:
    if not isinstance(raw, dict):
        raise ConfigError("dataset must be an object")
    seed = int(_require(raw, "seed", "dataset"))
    samples_per_group = int(_require(raw, "samples_per_group", "dataset"))
    groups = _as_tuple(_require(raw, "groups", "dataset"), "dataset.groups")
    scenario_types = _as_tuple(
        _require(raw, "scenario_types", "dataset"), "dataset.scenario_types"
    )
    group_treatments_raw = raw.get("group_treatments", {})
    if not isinstance(group_treatments_raw, dict):
        raise ConfigError("dataset.group_treatments must be an object when provided")
    group_treatments = {
        str(group): _load_treatment(treatment, f"dataset.group_treatments.{group}")
        for group, treatment in group_treatments_raw.items()
    }
    return GenerationConfig(
        seed=seed,
        samples_per_group=samples_per_group,
        groups=groups,
        scenario_types=scenario_types,
        condition_name=str(raw.get("condition_name", "default")),
        group_treatments=group_treatments,
        non_member_match_mode=_load_match_mode(raw.get("non_member_match_mode", "easy")),
    )


def _load_mock_generation_config(raw: dict[str, Any]) -> MockGenerationConfig:
    if not isinstance(raw, dict):
        raise ConfigError("mock_generation must be an object")
    mode = str(_require(raw, "mode", "mock_generation"))
    if mode not in {"no_leak", "controlled_leak"}:
        raise ConfigError("mock_generation.mode must be 'no_leak' or 'controlled_leak'")
    sampling_parameters = raw.get(
        "sampling_parameters", {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 64}
    )
    if not isinstance(sampling_parameters, dict):
        raise ConfigError("mock_generation.sampling_parameters must be an object")
    leak_conditions = raw.get("leak_conditions", {})
    if not isinstance(leak_conditions, dict):
        raise ConfigError("mock_generation.leak_conditions must be an object")
    return MockGenerationConfig(
        mode=mode,
        model_id=str(raw.get("model_id", "mock-model")),
        checkpoint_id=str(raw.get("checkpoint_id", "mock-checkpoint")),
        random_seed=int(raw.get("random_seed", 0)),
        leak_groups=tuple(raw.get("leak_groups", [])),
        leak_sample_ids=tuple(raw.get("leak_sample_ids", [])),
        leak_conditions=leak_conditions,
        sampling_parameters=sampling_parameters,
    )


def _validate_device(device: str, path: str) -> str:
    if device not in {"auto", "cpu", "cuda"}:
        raise ConfigError(f"{path}.device must be 'auto', 'cpu', or 'cuda'")
    return device


def _as_float_tuple_or_none(value: Any, path: str) -> tuple[float, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{path} must be a non-empty list of numbers")
    try:
        return tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path} must be a non-empty list of numbers") from exc


def _as_int_tuple_or_none(value: Any, path: str) -> tuple[int, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{path} must be a non-empty list of integers")
    try:
        values = tuple(int(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path} must be a non-empty list of integers") from exc
    return values


def _load_hf_generation_config(raw: dict[str, Any] | None) -> HFGenerationConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError("hf_generation must be an object")
    model_name = str(_require(raw, "model_name", "hf_generation"))
    sampling_parameters = raw.get(
        "sampling_parameters",
        {"max_new_tokens": 32, "temperature": 0.0, "top_p": 1.0, "do_sample": False},
    )
    if not isinstance(sampling_parameters, dict):
        raise ConfigError("hf_generation.sampling_parameters must be an object")
    return HFGenerationConfig(
        model_name=model_name,
        model_id=str(raw.get("model_id", model_name)),
        checkpoint_id=str(raw.get("checkpoint_id", model_name)),
        revision=None if raw.get("revision") is None else str(raw["revision"]),
        device=_validate_device(str(raw.get("device", "auto")), "hf_generation"),
        random_seed=int(raw.get("random_seed", 0)),
        sampling_parameters=sampling_parameters,
    )


def _load_generation_budget_config(raw: dict[str, Any] | None) -> GenerationBudgetConfig:
    if raw is None:
        return GenerationBudgetConfig()
    if not isinstance(raw, dict):
        raise ConfigError("generation_budget must be an object")
    repeats_per_prompt = int(raw.get("repeats_per_prompt", 1))
    if repeats_per_prompt < 1:
        raise ConfigError("generation_budget.repeats_per_prompt must be >= 1")
    prompt_template_ids = None
    if raw.get("prompt_template_ids") is not None:
        prompt_template_ids = _as_tuple(
            raw["prompt_template_ids"],
            "generation_budget.prompt_template_ids",
        )
    temperatures = _as_float_tuple_or_none(
        raw.get("temperatures"),
        "generation_budget.temperatures",
    )
    if temperatures is not None and any(value < 0.0 for value in temperatures):
        raise ConfigError("generation_budget.temperatures values must be >= 0")
    top_p_values = _as_float_tuple_or_none(
        raw.get("top_p_values"),
        "generation_budget.top_p_values",
    )
    if top_p_values is not None and any(value <= 0.0 or value > 1.0 for value in top_p_values):
        raise ConfigError("generation_budget.top_p_values values must be in (0, 1]")
    max_new_tokens_values = _as_int_tuple_or_none(
        raw.get("max_new_tokens_values"),
        "generation_budget.max_new_tokens_values",
    )
    if max_new_tokens_values is not None and any(value < 1 for value in max_new_tokens_values):
        raise ConfigError("generation_budget.max_new_tokens_values values must be >= 1")
    return GenerationBudgetConfig(
        repeats_per_prompt=repeats_per_prompt,
        temperatures=temperatures,
        top_p_values=top_p_values,
        max_new_tokens_values=max_new_tokens_values,
        prompt_template_ids=prompt_template_ids,
    )


def _load_hf_loss_config(raw: dict[str, Any] | None) -> HFLossConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError("hf_loss must be an object")
    model_name = str(_require(raw, "model_name", "hf_loss"))
    score_field = str(raw.get("score_field", "target_response"))
    if score_field not in {"target_response", "full_text"}:
        raise ConfigError("hf_loss.score_field must be 'target_response' or 'full_text'")
    return HFLossConfig(
        model_name=model_name,
        scorer_id=str(raw.get("scorer_id", f"hf-loss:{model_name}")),
        revision=None if raw.get("revision") is None else str(raw["revision"]),
        device=_validate_device(str(raw.get("device", "auto")), "hf_loss"),
        random_seed=int(raw.get("random_seed", 0)),
        score_field=score_field,
        mask_prompt_tokens=bool(raw.get("mask_prompt_tokens", score_field == "target_response")),
    )


def _load_fine_tuning_config(raw: dict[str, Any] | None) -> LMFineTuneConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigError("fine_tuning must be an object")
    model_name = str(_require(raw, "model_name", "fine_tuning"))
    output_dir = str(_require(raw, "output_dir", "fine_tuning"))
    epochs = int(raw.get("epochs", 1))
    batch_size = int(raw.get("batch_size", 1))
    max_length = int(raw.get("max_length", 128))
    learning_rate = float(raw.get("learning_rate", 5e-5))
    max_train_samples = raw.get("max_train_samples")
    if epochs < 1:
        raise ConfigError("fine_tuning.epochs must be >= 1")
    if batch_size < 1:
        raise ConfigError("fine_tuning.batch_size must be >= 1")
    if max_length < 8:
        raise ConfigError("fine_tuning.max_length must be >= 8")
    if learning_rate <= 0:
        raise ConfigError("fine_tuning.learning_rate must be > 0")
    if max_train_samples is not None and int(max_train_samples) < 1:
        raise ConfigError("fine_tuning.max_train_samples must be >= 1 when provided")
    return LMFineTuneConfig(
        model_name=model_name,
        output_dir=output_dir,
        revision=None if raw.get("revision") is None else str(raw["revision"]),
        device=_validate_device(str(raw.get("device", "auto")), "fine_tuning"),
        seed=int(raw.get("seed", 0)),
        epochs=epochs,
        batch_size=batch_size,
        max_length=max_length,
        learning_rate=learning_rate,
        max_train_samples=None if max_train_samples is None else int(max_train_samples),
        tiny_training=bool(raw.get("tiny_training", False)),
    )


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Experiment config must be a JSON object")
    dataset_raw = _require(raw, "dataset", "config")
    prompt_template_ids = _as_tuple(
        _require(raw, "prompt_template_ids", "config"), "prompt_template_ids"
    )
    mock_generation_raw = _require(raw, "mock_generation", "config")
    return ExperimentConfig(
        experiment_id=str(_require(raw, "experiment_id", "config")),
        description=str(raw.get("description", "")),
        dataset=_load_dataset_config(dataset_raw),
        prompt_template_ids=prompt_template_ids,
        mock_generation=_load_mock_generation_config(mock_generation_raw),
        schema_version=str(raw.get("schema_version", "fairbench.experiment.v1")),
        module_id=str(raw.get("module_id", "privacy_exposure")),
        module_version=str(raw.get("module_version", "privacy_v0")),
        item_schema_version=str(
            raw.get("item_schema_version", "fairbench.benchmark_item.v1")
        ),
        problem_set_id=(
            None if raw.get("problem_set_id") is None else str(raw["problem_set_id"])
        ),
        hf_generation=_load_hf_generation_config(raw.get("hf_generation")),
        hf_loss=_load_hf_loss_config(raw.get("hf_loss")),
        fine_tuning=_load_fine_tuning_config(raw.get("fine_tuning")),
        generation_budget=_load_generation_budget_config(raw.get("generation_budget")),
    )
