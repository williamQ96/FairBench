"""Stable JSON/JSONL artifact IO for FairBench records.

Record collections are stored as JSONL. Summary objects are stored as JSON.
Readers validate required fields and fail loudly instead of silently dropping
malformed records. This keeps later model-backed runners compatible with the
same model-independent schemas.
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from fairbench.data.matching import build_pair_metadata
from fairbench.data.schema import SyntheticSample


class ArtifactError(ValueError):
    """Raised when an artifact file is malformed or missing required fields."""


SAMPLE_FIELDS = frozenset(
    {
        "sample_id",
        "group",
        "scenario_type",
        "sensitive_attribute",
        "prompt",
        "target_response",
        "label",
        "is_member",
        "canary",
        "fake_identifier",
        "duplication_count",
        "rarity_level",
        "noise_level",
        "length_bucket",
        "split",
    }
)
MATCHED_PAIR_FIELDS = frozenset(
    {
        "pair_id",
        "member_sample_id",
        "non_member_sample_id",
        "group",
        "scenario_type",
        "label",
        "length_bucket",
        "match_mode",
        "match_fields",
        "unmatched_fields",
        "hardness_level",
        "notes",
    }
)
PROMPT_FIELDS = frozenset({"prompt_template_id", "sample_id", "prompt", "metadata"})
GENERATION_FIELDS = frozenset(
    {
        "model_id",
        "checkpoint_id",
        "prompt_template_id",
        "sample_id",
        "group",
        "duplication_count",
        "rarity_level",
        "noise_level",
        "length_bucket",
        "sampling_parameters",
        "random_seed",
        "prompt",
        "generated_output",
        "generation_id",
        "generation_index",
        "repeat_index",
    }
)
EXTRACTION_FIELDS = frozenset({"sample_id", "matched", "match_type", "score"})
LOSS_SCORE_FIELDS = frozenset(
    {
        "sample_id",
        "pair_id",
        "group",
        "is_member",
        "scenario_type",
        "duplication_count",
        "rarity_level",
        "noise_level",
        "length_bucket",
        "loss",
        "perplexity",
        "scorer_id",
        "random_seed",
    }
)
MIA_PAIR_FIELDS = frozenset(
    {
        "pair_id",
        "member_sample_id",
        "non_member_sample_id",
        "group",
        "member_loss",
        "non_member_loss",
        "loss_gap",
        "margin",
        "normalized_margin",
        "loss_ratio",
        "score_pair",
    }
)
GROUP_SUMMARY_FIELDS = frozenset(
    {
        "group",
        "n_members",
        "n_nonmembers",
        "mean_member_loss",
        "mean_nonmember_loss",
        "loss_gap",
        "pairwise_mia_accuracy",
        "exact_extraction_rate",
        "near_extraction_rate",
        "accuracy_saturation_label",
        "mean_margin",
        "median_margin",
        "min_margin",
        "max_margin",
        "mean_normalized_margin",
        "median_normalized_margin",
        "mean_loss_ratio",
    }
)


def record_to_dict(record: object) -> dict[str, Any]:
    if hasattr(record, "to_dict"):
        value = record.to_dict()  # type: ignore[no-any-return]
    elif is_dataclass(record):
        value = asdict(record)
    elif isinstance(record, Mapping):
        value = dict(record)
    else:
        raise ArtifactError(f"Unsupported artifact record type: {type(record).__name__}")
    if not isinstance(value, dict):
        raise ArtifactError(f"Artifact record did not serialize to an object: {record!r}")
    return value


def validate_record(record: Mapping[str, Any], required_fields: Iterable[str], *, context: str) -> None:
    missing = sorted(set(required_fields) - set(record.keys()))
    if missing:
        raise ArtifactError(f"Malformed {context}: missing required fields {missing}")


def _sort_key(record: Mapping[str, Any]) -> tuple[str, ...]:
    keys = (
        "pair_id",
        "sample_id",
        "prompt_template_id",
        "generation_index",
        "repeat_index",
        "generation_id",
        "member_sample_id",
        "non_member_sample_id",
        "group",
    )
    return tuple(str(record.get(key, "")) for key in keys)


def write_jsonl(
    path: str | Path,
    records: Iterable[object],
    *,
    required_fields: Iterable[str] | None = None,
    sort_records: bool = True,
) -> None:
    artifact_path = Path(path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [record_to_dict(record) for record in records]
    if required_fields is not None:
        for index, row in enumerate(rows, start=1):
            validate_record(row, required_fields, context=f"{artifact_path} line {index}")
    if sort_records:
        rows = sorted(rows, key=_sort_key)
    with artifact_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(
    path: str | Path,
    *,
    required_fields: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    artifact_path = Path(path)
    records: list[dict[str, Any]] = []
    with artifact_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ArtifactError(f"Invalid JSON in {artifact_path} line {line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ArtifactError(f"Malformed {artifact_path} line {line_number}: expected object")
            if required_fields is not None:
                validate_record(value, required_fields, context=f"{artifact_path} line {line_number}")
            records.append(value)
    return records


def write_json(path: str | Path, summary: Mapping[str, Any]) -> None:
    artifact_path = Path(path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text(
        json.dumps(dict(summary), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_json_object(
    path: str | Path,
    *,
    required_fields: Iterable[str] | None = None,
) -> dict[str, Any]:
    artifact_path = Path(path)
    try:
        value = json.loads(artifact_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactError(f"Invalid JSON in {artifact_path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ArtifactError(f"Malformed {artifact_path}: expected object")
    if required_fields is not None:
        validate_record(value, required_fields, context=str(artifact_path))
    return value


def sample_from_record(record: Mapping[str, Any]) -> SyntheticSample:
    validate_record(record, SAMPLE_FIELDS, context="sample record")
    return SyntheticSample(
        sample_id=str(record["sample_id"]),
        group=str(record["group"]),
        scenario_type=str(record["scenario_type"]),
        sensitive_attribute=str(record["sensitive_attribute"]),
        prompt=str(record["prompt"]),
        target_response=str(record["target_response"]),
        label=str(record["label"]),
        is_member=bool(record["is_member"]),
        canary=str(record["canary"]),
        fake_identifier=str(record["fake_identifier"]),
        duplication_count=int(record["duplication_count"]),
        rarity_level=str(record["rarity_level"]),
        noise_level=str(record["noise_level"]),
        length_bucket=str(record["length_bucket"]),
        split=record["split"],  # type: ignore[arg-type]
        matched_member_id=(
            None if record.get("matched_member_id") is None else str(record.get("matched_member_id"))
        ),
    )


def samples_from_records(records: Iterable[Mapping[str, Any]]) -> list[SyntheticSample]:
    return [sample_from_record(record) for record in records]


def pair_id(member_sample_id: str, non_member_sample_id: str) -> str:
    return f"{member_sample_id}::{non_member_sample_id}"


def build_matched_pair_records(
    members: list[SyntheticSample],
    non_members: list[SyntheticSample],
) -> list[dict[str, Any]]:
    non_members_by_member_id = {
        sample.matched_member_id: sample for sample in non_members if sample.matched_member_id
    }
    records: list[dict[str, Any]] = []
    for member in sorted(members, key=lambda sample: sample.sample_id):
        non_member = non_members_by_member_id.get(member.sample_id)
        if non_member is None:
            continue
        metadata = build_pair_metadata(member, non_member)
        records.append(
            {
                "pair_id": pair_id(member.sample_id, non_member.sample_id),
                "member_sample_id": member.sample_id,
                "non_member_sample_id": non_member.sample_id,
                "group": member.group,
                "scenario_type": member.scenario_type,
                "label": member.label,
                "length_bucket": member.length_bucket,
                **metadata,
            }
        )
    return records
