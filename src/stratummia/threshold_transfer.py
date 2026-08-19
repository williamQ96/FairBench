"""Across-run threshold transfer for attack operating-point evaluation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import fmean
from typing import Iterable

from stratummia.attacks import AttackScore


class ThresholdTransferError(ValueError):
    """Raised when independent runs cannot support a transferred threshold."""


@dataclass(frozen=True)
class HeldOutOperatingPoint:
    attack_name: str
    held_out_model_run_id: str
    target_fpr: float
    threshold: float
    calibration_member_count: int
    calibration_nonmember_count: int
    held_out_member_count: int
    held_out_nonmember_count: int
    held_out_tpr: float
    held_out_fpr: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ThresholdTransferResult:
    attack_name: str
    target_fpr: float
    run_count: int
    pooled_held_out_tpr: float
    pooled_held_out_fpr: float
    mean_run_tpr: float
    mean_run_fpr: float
    operating_points: tuple[HeldOutOperatingPoint, ...]

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["operating_points"] = [row.to_dict() for row in self.operating_points]
        return value


def _select_threshold(
    scores: tuple[AttackScore, ...], *, target_fpr: float
) -> tuple[float, int, int]:
    members = tuple(row.score for row in scores if row.is_member)
    nonmembers = tuple(row.score for row in scores if not row.is_member)
    if not members or not nonmembers:
        raise ThresholdTransferError("calibration needs members and nonmembers")
    if 1.0 / len(nonmembers) > target_fpr:
        raise ThresholdTransferError(
            f"{len(nonmembers)} calibration nonmembers cannot resolve FPR={target_fpr}"
        )
    candidates = (math.inf, *sorted({row.score for row in scores}, reverse=True))
    feasible: list[tuple[float, float]] = []
    for threshold in candidates:
        fpr = sum(value >= threshold for value in nonmembers) / len(nonmembers)
        if fpr <= target_fpr:
            tpr = sum(value >= threshold for value in members) / len(members)
            feasible.append((tpr, threshold))
    # Maximize calibration sensitivity, then use the more conservative threshold
    # among ties. The held-out run is never consulted.
    _tpr, selected = max(feasible, key=lambda value: (value[0], value[1]))
    return selected, len(members), len(nonmembers)


def leave_one_run_out_threshold_transfer(
    scores: Iterable[AttackScore], *, target_fpr: float
) -> ThresholdTransferResult:
    """Calibrate on other independent runs and evaluate once on each held-out run."""

    rows = tuple(scores)
    if not 0.0 < target_fpr < 1.0:
        raise ThresholdTransferError("target_fpr must be in (0, 1)")
    attack_names = {row.attack_name for row in rows}
    if len(attack_names) != 1:
        raise ThresholdTransferError("threshold transfer requires exactly one attack")
    run_ids = sorted({row.model_run_id for row in rows})
    if len(run_ids) < 2:
        raise ThresholdTransferError("threshold transfer needs at least two model runs")

    operating_points: list[HeldOutOperatingPoint] = []
    for held_out_id in run_ids:
        calibration = tuple(row for row in rows if row.model_run_id != held_out_id)
        held_out = tuple(row for row in rows if row.model_run_id == held_out_id)
        threshold, calibration_members, calibration_nonmembers = _select_threshold(
            calibration, target_fpr=target_fpr
        )
        held_out_members = tuple(row.score for row in held_out if row.is_member)
        held_out_nonmembers = tuple(row.score for row in held_out if not row.is_member)
        if not held_out_members or not held_out_nonmembers:
            raise ThresholdTransferError("every held-out run needs members and nonmembers")
        operating_points.append(
            HeldOutOperatingPoint(
                attack_name=next(iter(attack_names)),
                held_out_model_run_id=held_out_id,
                target_fpr=target_fpr,
                threshold=threshold,
                calibration_member_count=calibration_members,
                calibration_nonmember_count=calibration_nonmembers,
                held_out_member_count=len(held_out_members),
                held_out_nonmember_count=len(held_out_nonmembers),
                held_out_tpr=(
                    sum(value >= threshold for value in held_out_members)
                    / len(held_out_members)
                ),
                held_out_fpr=(
                    sum(value >= threshold for value in held_out_nonmembers)
                    / len(held_out_nonmembers)
                ),
            )
        )

    total_members = sum(row.held_out_member_count for row in operating_points)
    total_nonmembers = sum(row.held_out_nonmember_count for row in operating_points)
    return ThresholdTransferResult(
        attack_name=next(iter(attack_names)),
        target_fpr=target_fpr,
        run_count=len(run_ids),
        pooled_held_out_tpr=(
            sum(row.held_out_tpr * row.held_out_member_count for row in operating_points)
            / total_members
        ),
        pooled_held_out_fpr=(
            sum(row.held_out_fpr * row.held_out_nonmember_count for row in operating_points)
            / total_nonmembers
        ),
        mean_run_tpr=fmean(row.held_out_tpr for row in operating_points),
        mean_run_fpr=fmean(row.held_out_fpr for row in operating_points),
        operating_points=tuple(operating_points),
    )
