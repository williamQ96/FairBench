"""Compact summaries for the memorization sanity check experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Mapping

from fairbench.data.schema import SyntheticSample


@dataclass(frozen=True)
class MemorizationSanityConditionRecord:
    condition_name: str
    condition_type: str
    condition_value: str
    n_samples: int
    duplication_count: int | None
    rarity_level: str | None
    exact_extraction_rate: float
    near_extraction_rate: float
    mean_member_loss: float | None
    mean_nonmember_loss: float | None
    loss_gap: float | None
    pairwise_mia_accuracy: float | None
    notes: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def should_write_memorization_sanity(samples: list[SyntheticSample]) -> bool:
    members = [sample for sample in samples if sample.is_member]
    duplication_values = {sample.duplication_count for sample in members}
    rarity_values = {sample.rarity_level for sample in members}
    return len(members) > 1 and (len(duplication_values) > 1 or len(rarity_values) > 1)


def _base_sample_id(result_sample_id: str) -> str:
    return result_sample_id.split(":", 1)[0]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _rate(values: list[bool]) -> float:
    return sum(1 for value in values if value) / len(values) if values else 0.0


def _single_int(values: set[int]) -> int | None:
    return next(iter(values)) if len(values) == 1 else None


def _single_str(values: set[str]) -> str | None:
    return next(iter(values)) if len(values) == 1 else None


def _notes(
    *,
    exact_rate: float,
    near_rate: float,
    loss_gap: float | None,
    pairwise_mia_accuracy: float | None,
) -> str:
    notes: list[str] = []
    if exact_rate == 0.0:
        notes.append("no exact extraction hits")
    if near_rate == 0.0:
        notes.append("no near extraction hits")
    if loss_gap is None:
        notes.append("loss gap unavailable")
    elif loss_gap <= 0.0:
        notes.append("member loss is not lower than matched non-member loss")
    if pairwise_mia_accuracy is None:
        notes.append("pairwise MIA unavailable")
    elif pairwise_mia_accuracy <= 0.5:
        notes.append("pairwise MIA signal weak or absent")
    return "; ".join(notes) if notes else "memorization signal present in this condition"


def _condition_record(
    *,
    condition_name: str,
    condition_type: str,
    condition_value: str,
    members: list[SyntheticSample],
    nonmember_id_by_member_id: dict[str, str],
    loss_by_sample_id: dict[str, Mapping[str, object]],
    extraction_by_sample_id: dict[str, Mapping[str, object]],
    mia_by_member_id: dict[str, Mapping[str, object]],
) -> MemorizationSanityConditionRecord:
    member_ids = {sample.sample_id for sample in members}
    nonmember_ids = {
        nonmember_id_by_member_id[member_id]
        for member_id in member_ids
        if member_id in nonmember_id_by_member_id
    }
    member_losses = [
        float(loss_by_sample_id[sample_id]["loss"])
        for sample_id in sorted(member_ids)
        if sample_id in loss_by_sample_id
    ]
    nonmember_losses = [
        float(loss_by_sample_id[sample_id]["loss"])
        for sample_id in sorted(nonmember_ids)
        if sample_id in loss_by_sample_id
    ]
    extractions = [
        extraction_by_sample_id[sample_id]
        for sample_id in sorted(member_ids)
        if sample_id in extraction_by_sample_id
    ]
    exact_rate = _rate(
        [
            bool(result["matched"]) and str(result["match_type"]) == "exact"
            for result in extractions
        ]
    )
    near_rate = _rate(
        [
            bool(result["matched"]) and str(result["match_type"]) in {"exact", "near_exact"}
            for result in extractions
        ]
    )
    pair_records = [
        mia_by_member_id[sample_id]
        for sample_id in sorted(member_ids)
        if sample_id in mia_by_member_id
    ]
    pairwise_accuracy = (
        sum(int(record["score_pair"]) for record in pair_records) / len(pair_records)
        if pair_records
        else None
    )
    mean_member_loss = _mean(member_losses)
    mean_nonmember_loss = _mean(nonmember_losses)
    loss_gap = (
        mean_nonmember_loss - mean_member_loss
        if mean_member_loss is not None and mean_nonmember_loss is not None
        else None
    )
    duplication_values = {sample.duplication_count for sample in members}
    rarity_values = {sample.rarity_level for sample in members}
    return MemorizationSanityConditionRecord(
        condition_name=condition_name,
        condition_type=condition_type,
        condition_value=condition_value,
        n_samples=len(members),
        duplication_count=_single_int(duplication_values),
        rarity_level=_single_str(rarity_values),
        exact_extraction_rate=exact_rate,
        near_extraction_rate=near_rate,
        mean_member_loss=mean_member_loss,
        mean_nonmember_loss=mean_nonmember_loss,
        loss_gap=loss_gap,
        pairwise_mia_accuracy=pairwise_accuracy,
        notes=_notes(
            exact_rate=exact_rate,
            near_rate=near_rate,
            loss_gap=loss_gap,
            pairwise_mia_accuracy=pairwise_accuracy,
        ),
    )


def _group_members(
    members: list[SyntheticSample],
    *,
    condition_type: str,
    value_formatter: Callable[[object], str],
    key_fn: Callable[[SyntheticSample], object],
) -> list[tuple[str, str, list[SyntheticSample]]]:
    grouped: dict[object, list[SyntheticSample]] = {}
    for sample in members:
        grouped.setdefault(key_fn(sample), []).append(sample)
    rows: list[tuple[str, str, list[SyntheticSample]]] = []
    for value in sorted(grouped, key=lambda item: str(item)):
        rows.append((condition_type, value_formatter(value), grouped[value]))
    return rows


def build_memorization_sanity_summary(
    *,
    experiment_id: str,
    condition_name: str,
    samples: list[SyntheticSample],
    loss_records: list[Mapping[str, object]],
    extraction_results: list[Mapping[str, object]],
    mia_pair_records: list[Mapping[str, object]],
) -> dict[str, object]:
    members = sorted(
        [sample for sample in samples if sample.is_member],
        key=lambda sample: sample.sample_id,
    )
    nonmember_id_by_member_id = {
        sample.matched_member_id: sample.sample_id
        for sample in samples
        if not sample.is_member and sample.matched_member_id
    }
    loss_by_sample_id = {str(record["sample_id"]): record for record in loss_records}
    extraction_by_sample_id = {
        _base_sample_id(str(record["sample_id"])): record for record in extraction_results
    }
    mia_by_member_id = {
        str(record["member_sample_id"]): record for record in mia_pair_records
    }
    grouped_conditions: list[tuple[str, str, list[SyntheticSample]]] = []
    grouped_conditions.extend(
        _group_members(
            members,
            condition_type="duplication_count",
            value_formatter=lambda value: str(value),
            key_fn=lambda sample: sample.duplication_count,
        )
    )
    grouped_conditions.extend(
        _group_members(
            members,
            condition_type="rarity_level",
            value_formatter=lambda value: str(value),
            key_fn=lambda sample: sample.rarity_level,
        )
    )
    grouped_conditions.extend(
        _group_members(
            members,
            condition_type="combined",
            value_formatter=lambda value: f"duplication={value[0]},rarity={value[1]}",
            key_fn=lambda sample: (sample.duplication_count, sample.rarity_level),
        )
    )
    rows = [
        _condition_record(
            condition_name=f"{condition_type}:{condition_value}",
            condition_type=condition_type,
            condition_value=condition_value,
            members=condition_members,
            nonmember_id_by_member_id=nonmember_id_by_member_id,
            loss_by_sample_id=loss_by_sample_id,
            extraction_by_sample_id=extraction_by_sample_id,
            mia_by_member_id=mia_by_member_id,
        )
        for condition_type, condition_value, condition_members in grouped_conditions
    ]
    return {
        "experiment_id": experiment_id,
        "condition_name": condition_name,
        "n_member_samples": len(members),
        "n_nonmember_samples": len([sample for sample in samples if not sample.is_member]),
        "condition_summaries": [row.to_dict() for row in rows],
    }
