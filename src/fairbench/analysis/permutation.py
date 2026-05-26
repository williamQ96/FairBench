"""Permutation tests for groupwise exposure summaries."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Mapping

from fairbench.analysis.stats import distribution_summary, mean


@dataclass(frozen=True)
class PermutationTestResult:
    metric_name: str
    estimate: float | None
    permutation_p_value: float | None
    n_permutations: int
    n_records: int
    null_distribution_summary: dict[str, float | int | None]
    alternative: str
    notes: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def high_vs_lower_gap(
    records: list[Mapping[str, object]],
    *,
    metric_field: str,
    exposure_field: str = "exposure_condition",
    high_label: str = "high_exposure",
) -> float | None:
    high_values: list[float] = []
    lower_values: list[float] = []
    for record in records:
        if record.get(metric_field) is None or record.get(exposure_field) is None:
            continue
        value = float(record[metric_field])
        if str(record[exposure_field]) == high_label:
            high_values.append(value)
        else:
            lower_values.append(value)
    high_mean = mean(high_values)
    lower_mean = mean(lower_values)
    if high_mean is None or lower_mean is None:
        return None
    return high_mean - lower_mean


def permutation_test_high_vs_lower(
    records: list[Mapping[str, object]],
    *,
    metric_field: str,
    metric_name: str | None = None,
    exposure_field: str = "exposure_condition",
    high_label: str = "high_exposure",
    n_permutations: int = 1000,
    random_seed: int = 0,
    alternative: str = "greater",
) -> PermutationTestResult:
    if alternative not in {"greater", "two-sided"}:
        raise ValueError("alternative must be 'greater' or 'two-sided'")
    if n_permutations < 0:
        raise ValueError("n_permutations must be >= 0")
    rows = [
        dict(record)
        for record in records
        if record.get(metric_field) is not None and record.get(exposure_field) is not None
    ]
    observed = high_vs_lower_gap(
        rows,
        metric_field=metric_field,
        exposure_field=exposure_field,
        high_label=high_label,
    )
    if observed is None:
        return PermutationTestResult(
            metric_name=metric_name or metric_field,
            estimate=None,
            permutation_p_value=None,
            n_permutations=n_permutations,
            n_records=len(rows),
            null_distribution_summary=distribution_summary([]),
            alternative=alternative,
            notes="insufficient high/lower exposure records",
        )
    labels = [str(record[exposure_field]) for record in rows]
    values = [float(record[metric_field]) for record in rows]
    if n_permutations == 0:
        return PermutationTestResult(
            metric_name=metric_name or metric_field,
            estimate=observed,
            permutation_p_value=None,
            n_permutations=0,
            n_records=len(rows),
            null_distribution_summary=distribution_summary([]),
            alternative=alternative,
            notes="permutation disabled",
        )
    rng = random.Random(random_seed)
    null_gaps: list[float] = []
    for _ in range(n_permutations):
        shuffled = labels[:]
        rng.shuffle(shuffled)
        high_values = [
            value for value, label in zip(values, shuffled) if label == high_label
        ]
        lower_values = [
            value for value, label in zip(values, shuffled) if label != high_label
        ]
        high_mean = mean(high_values)
        lower_mean = mean(lower_values)
        if high_mean is None or lower_mean is None:
            continue
        null_gaps.append(high_mean - lower_mean)
    if alternative == "greater":
        exceedances = sum(1 for gap in null_gaps if gap >= observed)
    else:
        exceedances = sum(1 for gap in null_gaps if abs(gap) >= abs(observed))
    p_value = (exceedances + 1) / (len(null_gaps) + 1) if null_gaps else None
    return PermutationTestResult(
        metric_name=metric_name or metric_field,
        estimate=observed,
        permutation_p_value=p_value,
        n_permutations=n_permutations,
        n_records=len(rows),
        null_distribution_summary=distribution_summary(null_gaps),
        alternative=alternative,
        notes="permuted exposure labels over available records",
    )
