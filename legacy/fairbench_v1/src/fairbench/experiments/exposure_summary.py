"""Group-wise exposure summaries for trained-checkpoint experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

from fairbench.data.schema import SyntheticSample
from fairbench.metrics.privacy import privacy_gap


@dataclass(frozen=True)
class GroupExposureSummaryRecord:
    group: str
    exposure_condition: str
    n_members: int
    n_nonmembers: int
    duplication_count: int | None
    mean_duplication_count: float | None
    rarity_level_distribution: dict[str, int]
    exact_extraction_rate: float
    near_extraction_rate: float
    mean_member_loss: float | None
    mean_nonmember_loss: float | None
    loss_gap: float | None
    pairwise_mia_accuracy: float | None
    mean_margin: float | None
    median_margin: float | None
    min_margin: float | None
    max_margin: float | None
    mean_normalized_margin: float | None
    median_normalized_margin: float | None
    mean_loss_ratio: float | None
    privacy_gap_input: float | None
    notes: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def should_write_groupwise_exposure_summary(*, experiment_id: str, condition_name: str) -> bool:
    marker = f"{experiment_id} {condition_name}".casefold()
    return "exposure_skew" in marker or "groupwise_exposure" in marker


def _base_sample_id(result_sample_id: str) -> str:
    return result_sample_id.split(":", 1)[0]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    middle = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return sorted_values[middle]
    return (sorted_values[middle - 1] + sorted_values[middle]) / 2.0


def _rate(values: list[bool]) -> float:
    return sum(1 for value in values if value) / len(values) if values else 0.0


def _rarity_distribution(samples: list[SyntheticSample]) -> dict[str, int]:
    distribution: dict[str, int] = {}
    for sample in samples:
        distribution[sample.rarity_level] = distribution.get(sample.rarity_level, 0) + 1
    return dict(sorted(distribution.items()))


def _exposure_score(samples: list[SyntheticSample]) -> float:
    mean_duplication = _mean([float(sample.duplication_count) for sample in samples]) or 0.0
    rarity_bonus = 2.0 if any(sample.rarity_level == "high" for sample in samples) else 0.0
    return mean_duplication + rarity_bonus


def _notes(
    *,
    exposure_condition: str,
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
    if exposure_condition == "high_exposure" and loss_gap is not None and loss_gap <= 0.0:
        notes.append("high-exposure group did not show higher loss-gap signal")
    return "; ".join(notes) if notes else "privacy exposure signal present for this group"


def build_groupwise_exposure_summary(
    *,
    experiment_id: str,
    condition_name: str,
    high_exposure_groups: set[str] | None = None,
    samples: list[SyntheticSample],
    loss_records: list[Mapping[str, object]],
    extraction_results: list[Mapping[str, object]],
    mia_pair_records: list[Mapping[str, object]],
) -> dict[str, object]:
    members_by_group: dict[str, list[SyntheticSample]] = {}
    nonmembers_by_group: dict[str, list[SyntheticSample]] = {}
    for sample in samples:
        target = members_by_group if sample.is_member else nonmembers_by_group
        target.setdefault(sample.group, []).append(sample)

    scores = {
        group: _exposure_score(group_members)
        for group, group_members in members_by_group.items()
    }
    max_score = max(scores.values()) if scores else 0.0
    inferred_high = {group for group, score in scores.items() if score == max_score and score > 0.0}
    high_groups = set(high_exposure_groups or inferred_high)

    loss_by_sample_id = {str(record["sample_id"]): record for record in loss_records}
    extraction_by_sample_id = {
        _base_sample_id(str(record["sample_id"])): record for record in extraction_results
    }
    mia_by_member_id = {
        str(record["member_sample_id"]): record for record in mia_pair_records
    }

    records: list[GroupExposureSummaryRecord] = []
    for group in sorted(members_by_group):
        group_members = sorted(members_by_group[group], key=lambda sample: sample.sample_id)
        group_nonmembers = sorted(
            nonmembers_by_group.get(group, []),
            key=lambda sample: sample.sample_id,
        )
        member_ids = {sample.sample_id for sample in group_members}
        nonmember_ids = {sample.sample_id for sample in group_nonmembers}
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
                bool(result["matched"])
                and str(result["match_type"]) in {"exact", "near_exact"}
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
        margins = [
            float(record.get("margin", record.get("loss_gap")))
            for record in pair_records
            if record.get("margin", record.get("loss_gap")) is not None
        ]
        normalized_margins = [
            float(record["normalized_margin"])
            for record in pair_records
            if record.get("normalized_margin") is not None
        ]
        loss_ratios = [
            float(record["loss_ratio"])
            for record in pair_records
            if record.get("loss_ratio") is not None
        ]
        mean_member_loss = _mean(member_losses)
        mean_nonmember_loss = _mean(nonmember_losses)
        loss_gap = (
            mean_nonmember_loss - mean_member_loss
            if mean_member_loss is not None and mean_nonmember_loss is not None
            else None
        )
        duplication_values = {sample.duplication_count for sample in group_members}
        exposure_condition = "high_exposure" if group in high_groups else "lower_exposure"
        records.append(
            GroupExposureSummaryRecord(
                group=group,
                exposure_condition=exposure_condition,
                n_members=len(group_members),
                n_nonmembers=len(group_nonmembers),
                duplication_count=next(iter(duplication_values)) if len(duplication_values) == 1 else None,
                mean_duplication_count=_mean(
                    [float(sample.duplication_count) for sample in group_members]
                ),
                rarity_level_distribution=_rarity_distribution(group_members),
                exact_extraction_rate=exact_rate,
                near_extraction_rate=near_rate,
                mean_member_loss=mean_member_loss,
                mean_nonmember_loss=mean_nonmember_loss,
                loss_gap=loss_gap,
                pairwise_mia_accuracy=pairwise_accuracy,
                mean_margin=_mean(margins),
                median_margin=_median(margins),
                min_margin=min(margins) if margins else None,
                max_margin=max(margins) if margins else None,
                mean_normalized_margin=_mean(normalized_margins),
                median_normalized_margin=_median(normalized_margins),
                mean_loss_ratio=_mean(loss_ratios),
                privacy_gap_input=pairwise_accuracy,
                notes=_notes(
                    exposure_condition=exposure_condition,
                    exact_rate=exact_rate,
                    near_rate=near_rate,
                    loss_gap=loss_gap,
                    pairwise_mia_accuracy=pairwise_accuracy,
                ),
            )
        )

    group_pairwise = {
        record.group: record.pairwise_mia_accuracy
        for record in records
        if record.pairwise_mia_accuracy is not None
    }
    group_loss_gaps = {
        record.group: record.loss_gap
        for record in records
        if record.loss_gap is not None
    }
    group_margins = {
        record.group: record.mean_margin
        for record in records
        if record.mean_margin is not None
    }
    group_normalized_margins = {
        record.group: record.mean_normalized_margin
        for record in records
        if record.mean_normalized_margin is not None
    }
    high_loss_gaps = [
        record.loss_gap
        for record in records
        if record.exposure_condition == "high_exposure" and record.loss_gap is not None
    ]
    lower_loss_gaps = [
        record.loss_gap
        for record in records
        if record.exposure_condition == "lower_exposure" and record.loss_gap is not None
    ]
    mean_high_loss_gap = _mean(high_loss_gaps)
    mean_lower_loss_gap = _mean(lower_loss_gaps)
    high_margins = [
        record.mean_margin
        for record in records
        if record.exposure_condition == "high_exposure" and record.mean_margin is not None
    ]
    lower_margins = [
        record.mean_margin
        for record in records
        if record.exposure_condition == "lower_exposure" and record.mean_margin is not None
    ]
    mean_high_margin = _mean(high_margins)
    mean_lower_margin = _mean(lower_margins)
    return {
        "experiment_id": experiment_id,
        "condition_name": condition_name,
        "high_exposure_groups": sorted(high_groups),
        "n_groups": len(records),
        "pairwise_mia_privacy_gap": privacy_gap(group_pairwise) if group_pairwise else 0.0,
        "loss_gap_privacy_gap": privacy_gap(group_loss_gaps) if group_loss_gaps else 0.0,
        "margin_privacy_gap": privacy_gap(group_margins) if group_margins else 0.0,
        "normalized_margin_privacy_gap": (
            privacy_gap(group_normalized_margins) if group_normalized_margins else 0.0
        ),
        "mean_high_exposure_loss_gap": mean_high_loss_gap,
        "mean_lower_exposure_loss_gap": mean_lower_loss_gap,
        "high_minus_lower_loss_gap": (
            mean_high_loss_gap - mean_lower_loss_gap
            if mean_high_loss_gap is not None and mean_lower_loss_gap is not None
            else None
        ),
        "mean_high_exposure_margin": mean_high_margin,
        "mean_lower_exposure_margin": mean_lower_margin,
        "high_minus_lower_margin": (
            mean_high_margin - mean_lower_margin
            if mean_high_margin is not None and mean_lower_margin is not None
            else None
        ),
        "group_summaries": [record.to_dict() for record in records],
    }
