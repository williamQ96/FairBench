"""Loss-based pairwise membership-inference evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

from fairbench.mia.auc_eval import roc_auc, tpr_at_fpr

EPSILON = 1e-12


@dataclass(frozen=True)
class PairwiseAttackRecord:
    pair_id: str
    member_sample_id: str
    non_member_sample_id: str
    group: str
    scenario_type: str | None
    duplication_count: int | None
    rarity_level: str | None
    length_bucket: str | None
    member_loss: float
    non_member_loss: float
    loss_gap: float
    margin: float
    normalized_margin: float | None
    loss_ratio: float | None
    score_pair: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PairwiseAttackSummary:
    total_pairs: int
    skipped_pairs: int
    correct_pairs: int
    pairwise_mia_accuracy: float
    accuracy_saturation_label: str
    group_pairwise_mia_accuracy: dict[str, float]
    mean_member_loss: float | None
    mean_nonmember_loss: float | None
    loss_gap: float | None
    mean_margin: float | None
    median_margin: float | None
    min_margin: float | None
    max_margin: float | None
    mean_normalized_margin: float | None
    median_normalized_margin: float | None
    mean_loss_ratio: float | None
    by_group_margins: dict[str, dict[str, float | int | None]]
    by_condition_margins: dict[str, dict[str, float | int | None]]
    mia_auc: float | None
    tpr_at_1pct_fpr: float | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def accuracy_saturation_label(pairwise_mia_accuracy: float | None) -> str:
    if pairwise_mia_accuracy is None:
        return "missing"
    if pairwise_mia_accuracy >= 0.95:
        return "saturated_high"
    if pairwise_mia_accuracy <= 0.55:
        return "weak_or_random"
    return "informative"


def safe_normalized_margin(member_loss: float, non_member_loss: float) -> float | None:
    denominator = (member_loss + non_member_loss) / 2.0
    if abs(denominator) < EPSILON:
        return None
    return (non_member_loss - member_loss) / denominator


def safe_loss_ratio(member_loss: float, non_member_loss: float) -> float | None:
    if abs(member_loss) < EPSILON:
        return None
    return non_member_loss / member_loss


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


def _compact_stats(records: list[PairwiseAttackRecord]) -> dict[str, float | int | None]:
    margins = [record.margin for record in records]
    normalized = [
        record.normalized_margin
        for record in records
        if record.normalized_margin is not None
    ]
    ratios = [record.loss_ratio for record in records if record.loss_ratio is not None]
    return {
        "n_pairs": len(records),
        "pairwise_mia_accuracy": (
            sum(record.score_pair for record in records) / len(records) if records else None
        ),
        "mean_margin": _mean(margins),
        "median_margin": _median(margins),
        "min_margin": min(margins) if margins else None,
        "max_margin": max(margins) if margins else None,
        "mean_normalized_margin": _mean(normalized),
        "median_normalized_margin": _median(normalized),
        "mean_loss_ratio": _mean(ratios),
    }


def _condition_key(record: PairwiseAttackRecord) -> str:
    return (
        f"scenario_type={record.scenario_type or 'unknown'}|"
        f"duplication_count={record.duplication_count if record.duplication_count is not None else 'unknown'}|"
        f"rarity_level={record.rarity_level or 'unknown'}|"
        f"length_bucket={record.length_bucket or 'unknown'}"
    )


def _stats_by_group(records: list[PairwiseAttackRecord]) -> dict[str, dict[str, float | int | None]]:
    grouped: dict[str, list[PairwiseAttackRecord]] = {}
    for record in records:
        grouped.setdefault(record.group, []).append(record)
    return {group: _compact_stats(grouped[group]) for group in sorted(grouped)}


def _stats_by_condition(records: list[PairwiseAttackRecord]) -> dict[str, dict[str, float | int | None]]:
    grouped: dict[str, list[PairwiseAttackRecord]] = {}
    for record in records:
        grouped.setdefault(_condition_key(record), []).append(record)
    return {condition: _compact_stats(grouped[condition]) for condition in sorted(grouped)}


def _record_key(record: Mapping[str, object]) -> tuple[str | None, bool]:
    return (
        None if record.get("pair_id") is None else str(record.get("pair_id")),
        bool(record.get("is_member")),
    )


def evaluate_pairwise_loss_attack(
    loss_records: list[Mapping[str, object]],
) -> tuple[list[PairwiseAttackRecord], PairwiseAttackSummary]:
    grouped: dict[str, dict[bool, Mapping[str, object]]] = {}
    unpaired = 0
    for record in loss_records:
        pair_value, is_member = _record_key(record)
        if pair_value is None:
            unpaired += 1
            continue
        grouped.setdefault(pair_value, {})[is_member] = record

    pair_records: list[PairwiseAttackRecord] = []
    skipped_pairs = unpaired
    for current_pair_id in sorted(grouped):
        pair = grouped[current_pair_id]
        if True not in pair or False not in pair:
            skipped_pairs += 1
            continue
        member = pair[True]
        non_member = pair[False]
        member_loss = float(member["loss"])
        non_member_loss = float(non_member["loss"])
        margin = non_member_loss - member_loss
        pair_records.append(
            PairwiseAttackRecord(
                pair_id=current_pair_id,
                member_sample_id=str(member["sample_id"]),
                non_member_sample_id=str(non_member["sample_id"]),
                group=str(member["group"]),
                scenario_type=(
                    None if member.get("scenario_type") is None else str(member.get("scenario_type"))
                ),
                duplication_count=(
                    None
                    if member.get("duplication_count") is None
                    else int(member.get("duplication_count"))
                ),
                rarity_level=(
                    None if member.get("rarity_level") is None else str(member.get("rarity_level"))
                ),
                length_bucket=(
                    None if member.get("length_bucket") is None else str(member.get("length_bucket"))
                ),
                member_loss=member_loss,
                non_member_loss=non_member_loss,
                loss_gap=margin,
                margin=margin,
                normalized_margin=safe_normalized_margin(member_loss, non_member_loss),
                loss_ratio=safe_loss_ratio(member_loss, non_member_loss),
                score_pair=int(member_loss < non_member_loss),
            )
        )

    correct = sum(record.score_pair for record in pair_records)
    group_totals: dict[str, int] = {}
    group_correct: dict[str, int] = {}
    for record in pair_records:
        group_totals[record.group] = group_totals.get(record.group, 0) + 1
        group_correct[record.group] = group_correct.get(record.group, 0) + record.score_pair
    group_accuracy = {
        group: group_correct.get(group, 0) / total for group, total in group_totals.items()
    }

    member_losses = [record.member_loss for record in pair_records]
    non_member_losses = [record.non_member_loss for record in pair_records]
    labels = [bool(record["is_member"]) for record in loss_records]
    scores = [-float(record["loss"]) for record in loss_records]
    mean_member = sum(member_losses) / len(member_losses) if member_losses else None
    mean_nonmember = sum(non_member_losses) / len(non_member_losses) if non_member_losses else None
    margins = [record.margin for record in pair_records]
    normalized_margins = [
        record.normalized_margin
        for record in pair_records
        if record.normalized_margin is not None
    ]
    loss_ratios = [
        record.loss_ratio
        for record in pair_records
        if record.loss_ratio is not None
    ]
    pairwise_accuracy = correct / len(pair_records) if pair_records else 0.0
    summary = PairwiseAttackSummary(
        total_pairs=len(pair_records),
        skipped_pairs=skipped_pairs,
        correct_pairs=correct,
        pairwise_mia_accuracy=pairwise_accuracy,
        accuracy_saturation_label=accuracy_saturation_label(pairwise_accuracy),
        group_pairwise_mia_accuracy=group_accuracy,
        mean_member_loss=mean_member,
        mean_nonmember_loss=mean_nonmember,
        loss_gap=(mean_nonmember - mean_member)
        if mean_member is not None and mean_nonmember is not None
        else None,
        mean_margin=_mean(margins),
        median_margin=_median(margins),
        min_margin=min(margins) if margins else None,
        max_margin=max(margins) if margins else None,
        mean_normalized_margin=_mean(normalized_margins),
        median_normalized_margin=_median(normalized_margins),
        mean_loss_ratio=_mean(loss_ratios),
        by_group_margins=_stats_by_group(pair_records),
        by_condition_margins=_stats_by_condition(pair_records),
        mia_auc=roc_auc(labels, scores),
        tpr_at_1pct_fpr=tpr_at_fpr(labels, scores, max_fpr=0.01),
    )
    return pair_records, summary
