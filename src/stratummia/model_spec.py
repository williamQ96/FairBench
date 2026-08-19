"""Pinned model/training specifications for reproducible experimental runs."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping


MODEL_SPEC_SCHEMA_VERSION = "stratummia.model_run.v1"
_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")


class ModelSpecError(ValueError):
    """Raised when a model run is floating, ambiguous, or internally invalid."""


@dataclass(frozen=True)
class ModelRunSpec:
    schema_version: str
    model_spec_id: str
    study_id: str
    role: str
    base_model_id: str
    base_model_revision: str
    tokenizer_id: str
    tokenizer_revision: str
    device: str
    dtype: str
    training_seed: int
    epochs: int
    batch_size: int
    learning_rate: float
    max_sequence_tokens: int
    checkpoint_each_epoch: bool
    checkpoint_epochs: tuple[int, ...] = ()
    gradient_accumulation_steps: int = 1
    max_repeats_per_item: int | None = None
    replace_dropped_repeats_with_decoys: bool = False

    def validate(self, *, require_commit_pin: bool = True) -> None:
        if self.schema_version != MODEL_SPEC_SCHEMA_VERSION:
            raise ModelSpecError(
                f"schema_version must be {MODEL_SPEC_SCHEMA_VERSION!r}"
            )
        for field_name in (
            "model_spec_id",
            "study_id",
            "role",
            "base_model_id",
            "base_model_revision",
            "tokenizer_id",
            "tokenizer_revision",
        ):
            if not str(getattr(self, field_name)).strip():
                raise ModelSpecError(f"{field_name} must be non-empty")
        if self.role not in {"smoke", "positive_control", "pilot", "confirmatory"}:
            raise ModelSpecError(
                "role must be smoke, positive_control, pilot, or confirmatory"
            )
        if require_commit_pin:
            if not _COMMIT_PATTERN.fullmatch(self.base_model_revision):
                raise ModelSpecError("base_model_revision must be a 40-character commit hash")
            if not _COMMIT_PATTERN.fullmatch(self.tokenizer_revision):
                raise ModelSpecError("tokenizer_revision must be a 40-character commit hash")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ModelSpecError("device must be auto, cpu, or cuda")
        if self.dtype not in {"float32", "float16", "bfloat16"}:
            raise ModelSpecError("dtype must be float32, float16, or bfloat16")
        if self.device == "cpu" and self.dtype == "float16":
            raise ModelSpecError("float16 training is not supported by the CPU runner")
        if self.epochs < 1:
            raise ModelSpecError("epochs must be >= 1")
        if self.batch_size < 1:
            raise ModelSpecError("batch_size must be >= 1")
        if self.gradient_accumulation_steps < 1:
            raise ModelSpecError("gradient_accumulation_steps must be >= 1")
        if not 0.0 < self.learning_rate < 1.0:
            raise ModelSpecError("learning_rate must be in (0, 1)")
        if self.max_sequence_tokens < 32:
            raise ModelSpecError("max_sequence_tokens must be >= 32")
        if self.max_repeats_per_item is not None and self.max_repeats_per_item < 1:
            raise ModelSpecError("max_repeats_per_item must be >= 1 when provided")
        if self.replace_dropped_repeats_with_decoys and self.max_repeats_per_item is None:
            raise ModelSpecError(
                "decoy replacement requires max_repeats_per_item"
            )
        if any(epoch < 1 or epoch > self.epochs for epoch in self.checkpoint_epochs):
            raise ModelSpecError("checkpoint_epochs must be between 1 and epochs")
        if len(set(self.checkpoint_epochs)) != len(self.checkpoint_epochs):
            raise ModelSpecError("checkpoint_epochs must be unique")
        if tuple(sorted(self.checkpoint_epochs)) != self.checkpoint_epochs:
            raise ModelSpecError("checkpoint_epochs must be sorted")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _required(raw: Mapping[str, Any], key: str) -> Any:
    if key not in raw:
        raise ModelSpecError(f"missing required model field: {key}")
    return raw[key]


def model_spec_from_mapping(raw: Mapping[str, Any]) -> ModelRunSpec:
    checkpoint_each_epoch = _required(raw, "checkpoint_each_epoch")
    if not isinstance(checkpoint_each_epoch, bool):
        raise ModelSpecError("checkpoint_each_epoch must be a JSON boolean")
    replace_with_decoys = raw.get("replace_dropped_repeats_with_decoys", False)
    if not isinstance(replace_with_decoys, bool):
        raise ModelSpecError(
            "replace_dropped_repeats_with_decoys must be a JSON boolean"
        )
    try:
        spec = ModelRunSpec(
            schema_version=str(_required(raw, "schema_version")),
            model_spec_id=str(_required(raw, "model_spec_id")),
            study_id=str(_required(raw, "study_id")),
            role=str(_required(raw, "role")),
            base_model_id=str(_required(raw, "base_model_id")),
            base_model_revision=str(_required(raw, "base_model_revision")),
            tokenizer_id=str(_required(raw, "tokenizer_id")),
            tokenizer_revision=str(_required(raw, "tokenizer_revision")),
            device=str(_required(raw, "device")),
            dtype=str(_required(raw, "dtype")),
            training_seed=int(_required(raw, "training_seed")),
            epochs=int(_required(raw, "epochs")),
            batch_size=int(_required(raw, "batch_size")),
            learning_rate=float(_required(raw, "learning_rate")),
            max_sequence_tokens=int(_required(raw, "max_sequence_tokens")),
            checkpoint_each_epoch=checkpoint_each_epoch,
            checkpoint_epochs=tuple(int(value) for value in raw.get("checkpoint_epochs", [])),
            gradient_accumulation_steps=int(raw.get("gradient_accumulation_steps", 1)),
            max_repeats_per_item=(
                None
                if raw.get("max_repeats_per_item") is None
                else int(raw["max_repeats_per_item"])
            ),
            replace_dropped_repeats_with_decoys=replace_with_decoys,
        )
    except (TypeError, ValueError) as exc:
        raise ModelSpecError(f"invalid model specification: {exc}") from exc
    spec.validate()
    return spec


def load_model_spec(path: str | Path) -> ModelRunSpec:
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelSpecError(f"invalid JSON in {source}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ModelSpecError("model specification must be a JSON object")
    return model_spec_from_mapping(raw)
