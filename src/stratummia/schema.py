"""Versioned study specification for the replacement research architecture."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Literal, Mapping


STUDY_SCHEMA_VERSION = "stratummia.study.v1"
StudyMode = Literal["exploratory", "confirmatory"]


class StudySpecError(ValueError):
    """Raised when a study specification is incomplete or internally invalid."""


@dataclass(frozen=True)
class TreatmentCell:
    """One concrete training-data treatment.

    Every field is an operational parameter. No field is documentation-only.
    """

    cell_id: str
    duplication_count: int
    canary_entropy_bits: int
    response_noise_rate: float
    target_word_count: int

    def validate(self) -> None:
        if not self.cell_id or not self.cell_id.replace("_", "").isalnum():
            raise StudySpecError(
                "treatment cell_id must be a non-empty alphanumeric/underscore identifier"
            )
        if self.duplication_count < 1:
            raise StudySpecError(f"{self.cell_id}.duplication_count must be >= 1")
        if self.canary_entropy_bits < 16 or self.canary_entropy_bits % 8:
            raise StudySpecError(
                f"{self.cell_id}.canary_entropy_bits must be a multiple of 8 and >= 16"
            )
        if not 0.0 <= self.response_noise_rate < 1.0:
            raise StudySpecError(
                f"{self.cell_id}.response_noise_rate must be in [0, 1)"
            )
        if self.target_word_count < 12:
            raise StudySpecError(f"{self.cell_id}.target_word_count must be >= 12")

    def to_dict(self) -> dict[str, object]:
        return {
            "cell_id": self.cell_id,
            "duplication_count": self.duplication_count,
            "canary_entropy_bits": self.canary_entropy_bits,
            "response_noise_rate": self.response_noise_rate,
            "target_word_count": self.target_word_count,
        }


@dataclass(frozen=True)
class StudySpec:
    schema_version: str
    study_id: str
    study_mode: StudyMode
    assignment_seed: int
    data_seed: int
    assignment_replicates: int
    items_per_stratum: int
    scenario_types: tuple[str, ...]
    treatment_cells: tuple[TreatmentCell, ...]
    serialization_separator: str = "\n"

    @property
    def stratum_count(self) -> int:
        return len(self.treatment_cells)

    def validate(self) -> None:
        if self.schema_version != STUDY_SCHEMA_VERSION:
            raise StudySpecError(
                f"schema_version must be {STUDY_SCHEMA_VERSION!r}"
            )
        if not self.study_id or not self.study_id.replace("_", "").replace("-", "").isalnum():
            raise StudySpecError("study_id must be a non-empty portable identifier")
        if self.study_mode not in {"exploratory", "confirmatory"}:
            raise StudySpecError("study_mode must be exploratory or confirmatory")
        if len(self.treatment_cells) < 2:
            raise StudySpecError("at least two treatment cells are required")
        if self.assignment_replicates < self.stratum_count:
            raise StudySpecError(
                "assignment_replicates must be at least the treatment-cell count"
            )
        if self.assignment_replicates % self.stratum_count:
            raise StudySpecError(
                "assignment_replicates must be a multiple of the treatment-cell count "
                "so every persistent opaque stratum receives every treatment equally"
            )
        if self.items_per_stratum < 2:
            raise StudySpecError("items_per_stratum must be >= 2")
        if not self.scenario_types or any(not value.strip() for value in self.scenario_types):
            raise StudySpecError("scenario_types must contain non-empty strings")
        if len(set(self.scenario_types)) != len(self.scenario_types):
            raise StudySpecError("scenario_types must be unique")
        if self.serialization_separator != "\n":
            raise StudySpecError(
                "stratummia.study.v1 fixes serialization_separator to a single newline"
            )
        for cell in self.treatment_cells:
            cell.validate()
        cell_ids = [cell.cell_id for cell in self.treatment_cells]
        if len(set(cell_ids)) != len(cell_ids):
            raise StudySpecError("treatment cell_id values must be unique")
        signatures = [
            (
                cell.duplication_count,
                cell.canary_entropy_bits,
                cell.response_noise_rate,
                cell.target_word_count,
            )
            for cell in self.treatment_cells
        ]
        if len(set(signatures)) != len(signatures):
            raise StudySpecError("treatment cells must have unique operational signatures")
        factor_levels = tuple(tuple(sorted({signature[index] for signature in signatures})) for index in range(4))
        expected_signatures = set(product(*factor_levels))
        if set(signatures) != expected_signatures:
            raise StudySpecError(
                "treatment cells must form a complete factorial product over all declared levels"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "study_id": self.study_id,
            "study_mode": self.study_mode,
            "assignment_seed": self.assignment_seed,
            "data_seed": self.data_seed,
            "assignment_replicates": self.assignment_replicates,
            "items_per_stratum": self.items_per_stratum,
            "scenario_types": list(self.scenario_types),
            "serialization_separator": self.serialization_separator,
            "treatment_cells": [cell.to_dict() for cell in self.treatment_cells],
        }


def _required(mapping: Mapping[str, Any], key: str) -> Any:
    if key not in mapping:
        raise StudySpecError(f"missing required study field: {key}")
    return mapping[key]


def study_spec_from_mapping(raw: Mapping[str, Any]) -> StudySpec:
    cells_raw = raw.get("treatment_cells")
    factor_levels_raw = raw.get("factor_levels")
    if cells_raw is not None and factor_levels_raw is not None:
        raise StudySpecError("provide factor_levels or treatment_cells, not both")
    if factor_levels_raw is not None:
        if not isinstance(factor_levels_raw, Mapping):
            raise StudySpecError("factor_levels must be an object")
        required_axes = (
            "duplication_count",
            "canary_entropy_bits",
            "response_noise_rate",
            "target_word_count",
        )
        if set(factor_levels_raw) != set(required_axes):
            raise StudySpecError(
                "factor_levels must define exactly duplication_count, "
                "canary_entropy_bits, response_noise_rate, and target_word_count"
            )
        levels: dict[str, list[int | float]] = {}
        for axis in required_axes:
            raw_levels = factor_levels_raw[axis]
            if not isinstance(raw_levels, list) or not raw_levels:
                raise StudySpecError(f"factor_levels.{axis} must be a non-empty list")
            converter = float if axis == "response_noise_rate" else int
            try:
                converted = [converter(value) for value in raw_levels]
            except (TypeError, ValueError) as exc:
                raise StudySpecError(f"invalid factor_levels.{axis}: {exc}") from exc
            if len(set(converted)) != len(converted):
                raise StudySpecError(f"factor_levels.{axis} values must be unique")
            levels[axis] = converted

        def level_token(value: int | float) -> str:
            return str(value).replace(".", "p")

        cells_raw = [
            {
                "cell_id": (
                    f"dup{level_token(duplication)}_entropy{level_token(entropy)}_"
                    f"noise{level_token(noise)}_words{level_token(words)}"
                ),
                "duplication_count": duplication,
                "canary_entropy_bits": entropy,
                "response_noise_rate": noise,
                "target_word_count": words,
            }
            for duplication, entropy, noise, words in product(
                levels["duplication_count"],
                levels["canary_entropy_bits"],
                levels["response_noise_rate"],
                levels["target_word_count"],
            )
        ]
    if cells_raw is None:
        raise StudySpecError("missing required study field: factor_levels or treatment_cells")
    if not isinstance(cells_raw, list):
        raise StudySpecError("treatment_cells must be a list")
    cells: list[TreatmentCell] = []
    for index, value in enumerate(cells_raw):
        if not isinstance(value, Mapping):
            raise StudySpecError(f"treatment_cells[{index}] must be an object")
        try:
            cells.append(
                TreatmentCell(
                    cell_id=str(_required(value, "cell_id")),
                    duplication_count=int(_required(value, "duplication_count")),
                    canary_entropy_bits=int(_required(value, "canary_entropy_bits")),
                    response_noise_rate=float(_required(value, "response_noise_rate")),
                    target_word_count=int(_required(value, "target_word_count")),
                )
            )
        except (TypeError, ValueError) as exc:
            raise StudySpecError(f"invalid treatment_cells[{index}]: {exc}") from exc
    scenarios = _required(raw, "scenario_types")
    if not isinstance(scenarios, list) or not all(isinstance(v, str) for v in scenarios):
        raise StudySpecError("scenario_types must be a list of strings")
    try:
        spec = StudySpec(
            schema_version=str(_required(raw, "schema_version")),
            study_id=str(_required(raw, "study_id")),
            study_mode=str(_required(raw, "study_mode")),  # type: ignore[arg-type]
            assignment_seed=int(_required(raw, "assignment_seed")),
            data_seed=int(_required(raw, "data_seed")),
            assignment_replicates=int(_required(raw, "assignment_replicates")),
            items_per_stratum=int(_required(raw, "items_per_stratum")),
            scenario_types=tuple(scenarios),
            treatment_cells=tuple(cells),
            serialization_separator=str(raw.get("serialization_separator", "\n")),
        )
    except (TypeError, ValueError) as exc:
        raise StudySpecError(f"invalid study specification: {exc}") from exc
    spec.validate()
    return spec


def load_study_spec(path: str | Path) -> StudySpec:
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StudySpecError(f"invalid JSON in {source}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise StudySpecError("study specification must be a JSON object")
    return study_spec_from_mapping(raw)
