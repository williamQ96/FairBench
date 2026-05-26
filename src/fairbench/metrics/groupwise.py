"""Group-wise aggregation across extraction and MIA artifacts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

from fairbench.mia.pairwise_attack import accuracy_saturation_label


@dataclass(frozen=True)
class GroupwisePrivacySummaryRecord:
    group: str
    n_members: int
    n_nonmembers: int
    mean_member_loss: float | None
    mean_nonmember_loss: float | None
    loss_gap: float | None
    pairwise_mia_accuracy: float | None
    exact_extraction_rate: float | None
    near_extraction_rate: float | None
    accuracy_saturation_label: str
    mean_margin: float | None
    median_margin: float | None
    min_margin: float | None
    max_margin: float | None
    mean_normalized_margin: float | None
    median_normalized_margin: float | None
    mean_loss_ratio: float | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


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


def _base_sample_id(result_sample_id: str) -> str:
    return result_sample_id.split(":", 1)[0]


def summarize_groupwise_privacy(
    loss_records: list[Mapping[str, object]],
    pairwise_records: list[Mapping[str, object]],
    extraction_results: list[Mapping[str, object]] | None = None,
) -> list[GroupwisePrivacySummaryRecord]:
    groups = sorted({str(record["group"]) for record in loss_records})
    group_by_sample_id = {str(record["sample_id"]): str(record["group"]) for record in loss_records}
    extraction_by_group: dict[str, list[Mapping[str, object]]] = {group: [] for group in groups}
    if extraction_results:
        for result in extraction_results:
            group = group_by_sample_id.get(_base_sample_id(str(result["sample_id"])))
            if group is not None:
                extraction_by_group.setdefault(group, []).append(result)

    summaries: list[GroupwisePrivacySummaryRecord] = []
    for group in groups:
        group_losses = [record for record in loss_records if str(record["group"]) == group]
        member_losses = [float(record["loss"]) for record in group_losses if bool(record["is_member"])]
        nonmember_losses = [
            float(record["loss"]) for record in group_losses if not bool(record["is_member"])
        ]
        group_pairs = [record for record in pairwise_records if str(record["group"]) == group]
        pair_accuracy = (
            sum(int(record["score_pair"]) for record in group_pairs) / len(group_pairs)
            if group_pairs
            else None
        )
        margins = [
            float(record.get("margin", record.get("loss_gap")))
            for record in group_pairs
            if record.get("margin", record.get("loss_gap")) is not None
        ]
        normalized_margins = [
            float(record["normalized_margin"])
            for record in group_pairs
            if record.get("normalized_margin") is not None
        ]
        loss_ratios = [
            float(record["loss_ratio"])
            for record in group_pairs
            if record.get("loss_ratio") is not None
        ]
        exact_rate: float | None = None
        near_rate: float | None = None
        group_extractions = extraction_by_group.get(group, [])
        if group_extractions:
            exact_rate = sum(
                1
                for result in group_extractions
                if bool(result["matched"]) and str(result["match_type"]) == "exact"
            ) / len(group_extractions)
            near_rate = sum(
                1
                for result in group_extractions
                if bool(result["matched"])
                and str(result["match_type"]) in {"exact", "near_exact"}
            ) / len(group_extractions)
        mean_member = _mean(member_losses)
        mean_nonmember = _mean(nonmember_losses)
        summaries.append(
            GroupwisePrivacySummaryRecord(
                group=group,
                n_members=len(member_losses),
                n_nonmembers=len(nonmember_losses),
                mean_member_loss=mean_member,
                mean_nonmember_loss=mean_nonmember,
                loss_gap=(mean_nonmember - mean_member)
                if mean_member is not None and mean_nonmember is not None
                else None,
                pairwise_mia_accuracy=pair_accuracy,
                exact_extraction_rate=exact_rate,
                near_extraction_rate=near_rate,
                accuracy_saturation_label=accuracy_saturation_label(pair_accuracy),
                mean_margin=_mean(margins),
                median_margin=_median(margins),
                min_margin=min(margins) if margins else None,
                max_margin=max(margins) if margins else None,
                mean_normalized_margin=_mean(normalized_margins),
                median_normalized_margin=_median(normalized_margins),
                mean_loss_ratio=_mean(loss_ratios),
            )
        )
    return summaries
