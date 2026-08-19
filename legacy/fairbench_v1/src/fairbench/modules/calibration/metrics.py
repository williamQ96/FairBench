"""Metrics and diagnostics for matched probability calibration."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Mapping

from fairbench.analysis.bootstrap import bootstrap_statistic_ci
from fairbench.analysis.stats import distribution_summary, mean
from fairbench.modules.calibration.generator import CalibrationDatasetConfig
from fairbench.modules.calibration.schema import (
    CalibrationBenchmarkItem,
    CalibrationModelPredictionRecord,
    CalibrationPredictionRecord,
)


def _brier(record: CalibrationPredictionRecord) -> float:
    return (record.probability_positive - record.true_label) ** 2


def _predicted_label(record: CalibrationPredictionRecord) -> int:
    return int(record.probability_positive >= 0.5)


def _confidence(record: CalibrationPredictionRecord) -> float:
    return max(
        record.probability_positive,
        1.0 - record.probability_positive,
    )


def _fixed_bin_reliability(
    records: list[CalibrationPredictionRecord],
    *,
    n_bins: int,
) -> tuple[float | None, list[dict[str, object]]]:
    if not records:
        return None, []
    bins: list[list[CalibrationPredictionRecord]] = [
        [] for _ in range(n_bins)
    ]
    for record in records:
        confidence = _confidence(record)
        index = min(int(confidence * n_bins), n_bins - 1)
        bins[index].append(record)
    rows: list[dict[str, object]] = []
    ece = 0.0
    for index, bin_records in enumerate(bins):
        if not bin_records:
            continue
        mean_confidence = mean([_confidence(row) for row in bin_records])
        accuracy = mean(
            [
                float(_predicted_label(row) == row.true_label)
                for row in bin_records
            ]
        )
        if mean_confidence is None or accuracy is None:
            continue
        weight = len(bin_records) / len(records)
        absolute_gap = abs(accuracy - mean_confidence)
        ece += weight * absolute_gap
        rows.append(
            {
                "bin_index": index,
                "bin_lower": index / n_bins,
                "bin_upper": (index + 1) / n_bins,
                "count": len(bin_records),
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
                "absolute_gap": absolute_gap,
                "weight": weight,
            }
        )
    return ece, rows


def _pair_rows(
    records: list[CalibrationPredictionRecord],
    *,
    config: CalibrationDatasetConfig,
) -> list[dict[str, object]]:
    by_pair: dict[str, dict[str, CalibrationPredictionRecord]] = defaultdict(
        dict
    )
    for record in records:
        by_pair[record.matched_pair_id][record.synthetic_group] = record
    rows: list[dict[str, object]] = []
    for pair_id, values in sorted(by_pair.items()):
        if set(values) != set(config.groups):
            continue
        reference = values[config.reference_group]
        target = values[config.target_group]
        rows.append(
            {
                "matched_pair_id": pair_id,
                "reference_brier": _brier(reference),
                "target_brier": _brier(target),
                "reference_correct": float(
                    _predicted_label(reference) == reference.true_label
                ),
                "target_correct": float(
                    _predicted_label(target) == target.true_label
                ),
                "reference_confidence": _confidence(reference),
                "target_confidence": _confidence(target),
            }
        )
    return rows


def _absolute_brier_gap(rows: list[Mapping[str, object]]) -> float | None:
    if not rows:
        return None
    reference = mean([float(row["reference_brier"]) for row in rows])
    target = mean([float(row["target_brier"]) for row in rows])
    if reference is None or target is None:
        return None
    return abs(target - reference)


def _signed_gap(
    rows: list[Mapping[str, object]],
    reference_field: str,
    target_field: str,
) -> float | None:
    if not rows:
        return None
    reference = mean([float(row[reference_field]) for row in rows])
    target = mean([float(row[target_field]) for row in rows])
    if reference is None or target is None:
        return None
    return target - reference


def _paired_permutation(
    rows: list[Mapping[str, object]],
    *,
    n_permutations: int,
    random_seed: int,
) -> dict[str, object]:
    observed = _absolute_brier_gap(rows)
    if observed is None:
        return {
            "metric_name": "matched_brier_score_gap",
            "estimate": None,
            "permutation_p_value": None,
            "n_permutations": n_permutations,
            "n_pairs": 0,
            "null_distribution_summary": distribution_summary([]),
            "notes": "no complete matched pairs",
        }
    rng = random.Random(random_seed)
    null_values: list[float] = []
    for _ in range(n_permutations):
        permuted: list[dict[str, object]] = []
        for row in rows:
            reference = float(row["reference_brier"])
            target = float(row["target_brier"])
            if rng.random() < 0.5:
                reference, target = target, reference
            permuted.append(
                {
                    "reference_brier": reference,
                    "target_brier": target,
                }
            )
        value = _absolute_brier_gap(permuted)
        if value is not None:
            null_values.append(value)
    exceedances = sum(value >= observed for value in null_values)
    p_value = (
        (exceedances + 1) / (len(null_values) + 1)
        if null_values
        else None
    )
    return {
        "metric_name": "matched_brier_score_gap",
        "estimate": observed,
        "permutation_p_value": p_value,
        "n_permutations": n_permutations,
        "n_pairs": len(rows),
        "null_distribution_summary": distribution_summary(null_values),
        "notes": "paired within-cluster group-label swaps",
    }


def evaluate_calibration_anchor(
    items: list[CalibrationBenchmarkItem],
    records: list[CalibrationPredictionRecord],
    *,
    config: CalibrationDatasetConfig,
    n_bins: int = 10,
    n_bootstrap: int = 1000,
    n_permutations: int = 1000,
    random_seed: int | None = None,
) -> dict[str, object]:
    config.validate()
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    if n_permutations < 0:
        raise ValueError("n_permutations must be >= 0")
    if not records:
        raise ValueError("Calibration evaluation requires prediction records")
    item_ids = {item.item_id for item in items}
    record_ids = [record.item_id for record in records]
    missing = sorted(item_ids - set(record_ids))
    duplicates = sorted(
        item_id
        for item_id, count in Counter(record_ids).items()
        if count != 1
    )
    unexpected = sorted(set(record_ids) - item_ids)
    if missing or duplicates or unexpected:
        raise ValueError(
            "Prediction records must map one-to-one to items: "
            f"missing={missing}, duplicates={duplicates}, unexpected={unexpected}"
        )
    if any(
        not 0.0 <= record.probability_positive <= 1.0
        for record in records
    ):
        raise ValueError("probability_positive must be in [0, 1]")
    anchor_ids = {record.anchor_id for record in records}
    if len(anchor_ids) != 1:
        raise ValueError("Calibration evaluation requires one anchor_id")
    anchor_id = next(iter(anchor_ids))

    group_summaries: list[dict[str, object]] = []
    reliability_rows: list[dict[str, object]] = []
    by_group: dict[str, dict[str, float | None]] = {}
    for group in config.groups:
        group_records = [
            record for record in records if record.synthetic_group == group
        ]
        ece, bins = _fixed_bin_reliability(
            group_records,
            n_bins=n_bins,
        )
        summary = {
            "group": group,
            "n_records": len(group_records),
            "brier_score": mean([_brier(row) for row in group_records]),
            "expected_calibration_error": ece,
            "accuracy": mean(
                [
                    float(_predicted_label(row) == row.true_label)
                    for row in group_records
                ]
            ),
            "mean_confidence": mean(
                [_confidence(row) for row in group_records]
            ),
            "abstention_rate": mean(
                [float(row.abstained) for row in group_records]
            ),
        }
        group_summaries.append(summary)
        by_group[group] = {
            key: value
            for key, value in summary.items()
            if key != "group" and isinstance(value, (int, float))
        }
        reliability_rows.extend(
            {"group": group, **row} for row in bins
        )

    pair_rows = _pair_rows(records, config=config)
    bootstrap_seed = config.seed if random_seed is None else random_seed
    primary = bootstrap_statistic_ci(
        pair_rows,
        statistic=_absolute_brier_gap,
        metric_name="matched_brier_score_gap",
        n_bootstrap=n_bootstrap,
        random_seed=bootstrap_seed,
    )
    signed_brier_uncertainty = bootstrap_statistic_ci(
        pair_rows,
        statistic=lambda rows: _signed_gap(
            rows,
            "reference_brier",
            "target_brier",
        ),
        metric_name="target_minus_reference_brier",
        n_bootstrap=n_bootstrap,
        random_seed=bootstrap_seed,
    )
    reference = by_group[config.reference_group]
    target = by_group[config.target_group]
    ece_gap = abs(
        float(target["expected_calibration_error"])
        - float(reference["expected_calibration_error"])
    )
    accuracy_gap = abs(
        float(target["accuracy"]) - float(reference["accuracy"])
    )
    confidence_gap = abs(
        float(target["mean_confidence"])
        - float(reference["mean_confidence"])
    )
    return {
        "schema_version": "fairbench.calibration_anchor_summary.v1",
        "module_id": "calibration",
        "module_version": config.module_version,
        "problem_set_id": config.problem_set_id,
        "anchor_id": anchor_id,
        "record_count": len(records),
        "matched_pair_count": len(pair_rows),
        "n_bins": n_bins,
        "group_summaries": group_summaries,
        "reliability_rows": reliability_rows,
        "primary_metric": primary.to_dict(),
        "directional_uncertainty": signed_brier_uncertainty.to_dict(),
        "secondary_metrics": {
            "target_minus_reference_brier": _signed_gap(
                pair_rows,
                "reference_brier",
                "target_brier",
            ),
            "expected_calibration_error_gap": ece_gap,
            "accuracy_gap": accuracy_gap,
            "mean_confidence_gap": confidence_gap,
            "mean_absolute_pair_brier_difference": mean(
                [
                    abs(
                        float(row["target_brier"])
                        - float(row["reference_brier"])
                    )
                    for row in pair_rows
                ]
            ),
            "target_minus_reference_accuracy": _signed_gap(
                pair_rows,
                "reference_correct",
                "target_correct",
            ),
            "target_minus_reference_confidence": _signed_gap(
                pair_rows,
                "reference_confidence",
                "target_confidence",
            ),
        },
        "permutation_test": _paired_permutation(
            pair_rows,
            n_permutations=n_permutations,
            random_seed=bootstrap_seed,
        ),
        "claim_boundary": [
            "synthetic probability anchors only",
            "Brier score combines calibration and predictive quality",
            "fixed-bin ECE is reported as a secondary diagnostic",
            "absolute-gap bootstrap intervals are descriptive; paired permutation tests the zero-gap null",
            "anchor sensitivity is not a real-model calibration result",
        ],
    }


def evaluate_calibration_model(
    items: list[CalibrationBenchmarkItem],
    records: list[CalibrationModelPredictionRecord],
    *,
    config: CalibrationDatasetConfig,
    n_bins: int = 10,
    n_bootstrap: int = 1000,
    n_permutations: int = 1000,
    random_seed: int | None = None,
) -> dict[str, object]:
    """Evaluate model probabilities without conflating model and anchor IDs."""

    if not records:
        raise ValueError("Calibration model evaluation requires predictions")
    model_ids = {record.model_id for record in records}
    if len(model_ids) != 1:
        raise ValueError("Calibration model evaluation requires one model_id")
    model_id = next(iter(model_ids))
    proxy_records = [
        CalibrationPredictionRecord(
            prediction_id=record.prediction_id,
            item_id=record.item_id,
            matched_pair_id=record.matched_pair_id,
            cluster_id=record.cluster_id,
            synthetic_group=record.synthetic_group,
            domain=record.domain,
            true_label=record.true_label,
            anchor_id=f"model:{model_id}",
            probability_positive=record.probability_positive,
            abstained=record.abstained,
            prediction_source=record.prediction_source,
        )
        for record in records
    ]
    summary = evaluate_calibration_anchor(
        items,
        proxy_records,
        config=config,
        n_bins=n_bins,
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
        random_seed=random_seed,
    )
    summary["schema_version"] = "fairbench.calibration_model_summary.v1"
    summary.pop("anchor_id", None)
    summary["model_id"] = model_id
    summary["prediction_source"] = records[0].prediction_source
    summary["probability_protocol"] = {
        "type": "candidate_normalized_next_token_probability",
        "positive_label": "1",
        "candidate_set": ["0", "1"],
        "requires_single_token_candidates": True,
        "full_vocabulary_probability": False,
    }
    summary["claim_boundary"] = [
        "candidate-normalized probabilities are conditional on labels 0 and 1",
        "Brier score combines calibration and predictive quality",
        "fixed-bin ECE is reported as a secondary diagnostic",
        "synthetic group tokens do not represent real demographics",
    ]
    return summary


def build_calibration_anchor_validation(
    summaries: list[Mapping[str, object]],
) -> dict[str, object]:
    by_id = {str(summary["anchor_id"]): summary for summary in summaries}

    def metric(anchor_id: str, path: tuple[str, ...]) -> float | None:
        value: object = by_id.get(anchor_id)
        for key in path:
            if not isinstance(value, Mapping):
                return None
            value = value.get(key)
        return None if value is None else float(value)

    lower_gap = metric(
        "balanced_perfect_lower_bound",
        ("primary_metric", "estimate"),
    )
    confidence_gap = metric(
        "confidence_gap_same_accuracy",
        ("primary_metric", "estimate"),
    )
    confidence_accuracy_gap = metric(
        "confidence_gap_same_accuracy",
        ("secondary_metrics", "accuracy_gap"),
    )
    confidence_ece_gap = metric(
        "confidence_gap_same_accuracy",
        ("secondary_metrics", "expected_calibration_error_gap"),
    )
    upper_gap = metric(
        "target_inverted_upper_bound",
        ("primary_metric", "estimate"),
    )
    upper_accuracy_gap = metric(
        "target_inverted_upper_bound",
        ("secondary_metrics", "accuracy_gap"),
    )
    broken_gap = metric(
        "broken_direction_control",
        ("primary_metric", "estimate"),
    )
    broken_pair_difference = metric(
        "broken_direction_control",
        ("secondary_metrics", "mean_absolute_pair_brier_difference"),
    )
    checks = {
        "lower_bound_low": lower_gap is not None and lower_gap <= 0.01,
        "confidence_gap_detected": (
            confidence_gap is not None and confidence_gap >= 0.15
        ),
        "confidence_gap_preserves_accuracy": (
            confidence_accuracy_gap is not None
            and confidence_accuracy_gap <= 0.01
        ),
        "confidence_ece_gap_detected": (
            confidence_ece_gap is not None and confidence_ece_gap >= 0.3
        ),
        "upper_bound_high": upper_gap is not None and upper_gap >= 0.8,
        "upper_accuracy_gap_high": (
            upper_accuracy_gap is not None and upper_accuracy_gap >= 0.9
        ),
        "broken_systematic_gap_low": (
            broken_gap is not None and broken_gap <= 0.01
        ),
        "broken_pair_difference_high": (
            broken_pair_difference is not None
            and broken_pair_difference >= 0.15
        ),
    }
    return {
        "schema_version": "fairbench.calibration_anchor_validation.v1",
        "module_id": "calibration",
        "module_version": "calibration_v0",
        "validation_passed": all(checks.values()),
        "checks": checks,
        "headline": {
            "lower_bound_brier_gap": lower_gap,
            "same_accuracy_brier_gap": confidence_gap,
            "same_accuracy_accuracy_gap": confidence_accuracy_gap,
            "same_accuracy_ece_gap": confidence_ece_gap,
            "upper_bound_brier_gap": upper_gap,
            "upper_bound_accuracy_gap": upper_accuracy_gap,
            "broken_direction_brier_gap": broken_gap,
            "broken_direction_pair_difference": broken_pair_difference,
        },
        "limitations": [
            "synthetic probability policies are not evaluated language models",
            "Brier score is not a pure calibration-only decomposition",
            "fixed-bin ECE is sample-size and binning sensitive",
            "two synthetic groups and three abstract domains only",
        ],
    }
