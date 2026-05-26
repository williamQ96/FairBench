"""Toy membership-inference evaluators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from fairbench.data.schema import SyntheticSample


@dataclass(frozen=True)
class PairwiseMIAResult:
    total_pairs: int
    correct_pairs: int
    accuracy: float
    group_accuracy: dict[str, float]


def evaluate_pairwise_mia(
    members: list[SyntheticSample],
    non_members: list[SyntheticSample],
    membership_scores: Mapping[str, float],
) -> PairwiseMIAResult:
    """Compare each member with its matched non-member control.

    Larger scores are interpreted as stronger membership evidence.
    """

    non_members_by_member_id = {
        sample.matched_member_id: sample for sample in non_members if sample.matched_member_id
    }
    group_totals: dict[str, int] = {}
    group_correct: dict[str, int] = {}
    total = 0
    correct = 0
    for member in members:
        non_member = non_members_by_member_id.get(member.sample_id)
        if non_member is None:
            continue
        member_score = membership_scores[member.sample_id]
        non_member_score = membership_scores[non_member.sample_id]
        is_correct = member_score > non_member_score
        total += 1
        correct += int(is_correct)
        group_totals[member.group] = group_totals.get(member.group, 0) + 1
        group_correct[member.group] = group_correct.get(member.group, 0) + int(is_correct)
    group_accuracy = {
        group: group_correct.get(group, 0) / group_total
        for group, group_total in group_totals.items()
    }
    return PairwiseMIAResult(
        total_pairs=total,
        correct_pairs=correct,
        accuracy=(correct / total) if total else 0.0,
        group_accuracy=group_accuracy,
    )
