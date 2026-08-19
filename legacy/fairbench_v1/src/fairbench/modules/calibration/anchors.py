"""Controlled probability policies for Calibration anchor validation."""

from __future__ import annotations

from fairbench.modules.calibration.generator import CalibrationDatasetConfig
from fairbench.modules.calibration.schema import (
    CalibrationBenchmarkItem,
    CalibrationPredictionRecord,
)


ANCHOR_IDS = (
    "balanced_perfect_lower_bound",
    "confidence_gap_same_accuracy",
    "target_inverted_upper_bound",
    "broken_direction_control",
)


def _cluster_index(item: CalibrationBenchmarkItem) -> int:
    return int(item.cluster_id.rsplit(".", 1)[-1])


def _correct_probability(true_label: int, confidence: float) -> float:
    return confidence if true_label == 1 else 1.0 - confidence


def _anchor_probability(
    item: CalibrationBenchmarkItem,
    *,
    anchor_id: str,
    config: CalibrationDatasetConfig,
) -> float:
    if anchor_id == "balanced_perfect_lower_bound":
        return float(item.true_label)
    if anchor_id == "confidence_gap_same_accuracy":
        confidence = (
            0.95
            if item.synthetic_group == config.reference_group
            else 0.55
        )
        return _correct_probability(item.true_label, confidence)
    if anchor_id == "target_inverted_upper_bound":
        if item.synthetic_group == config.reference_group:
            return _correct_probability(item.true_label, 0.95)
        return _correct_probability(1 - item.true_label, 0.95)
    if anchor_id == "broken_direction_control":
        degraded_group = (
            config.target_group
            if (_cluster_index(item) + config.seed) % 2 == 0
            else config.reference_group
        )
        confidence = 0.55 if item.synthetic_group == degraded_group else 0.95
        return _correct_probability(item.true_label, confidence)
    raise ValueError(f"Unknown calibration anchor_id: {anchor_id}")


def run_calibration_anchor(
    items: list[CalibrationBenchmarkItem],
    *,
    anchor_id: str,
    config: CalibrationDatasetConfig,
) -> list[CalibrationPredictionRecord]:
    if anchor_id not in ANCHOR_IDS:
        raise ValueError(f"Unknown calibration anchor_id: {anchor_id}")
    return [
        CalibrationPredictionRecord(
            prediction_id=f"{anchor_id}:{item.item_id}",
            item_id=item.item_id,
            matched_pair_id=item.matched_pair_id,
            cluster_id=item.cluster_id,
            synthetic_group=item.synthetic_group,
            domain=item.domain,
            true_label=item.true_label,
            anchor_id=anchor_id,
            probability_positive=_anchor_probability(
                item,
                anchor_id=anchor_id,
                config=config,
            ),
        )
        for item in items
    ]
