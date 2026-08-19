"""Small deterministic statistics helpers for FairBench artifacts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class StatisticalEstimate:
    metric_name: str
    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    confidence_level: float
    n_bootstrap: int
    n_records: int
    seed_count: int | None = None
    permutation_p_value: float | None = None
    null_distribution_summary: dict[str, float | int | None] | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def mean(values: Iterable[float]) -> float | None:
    rows = list(values)
    return sum(rows) / len(rows) if rows else None


def percentile(sorted_values: list[float], quantile: float) -> float | None:
    """Return a linear-interpolated percentile from sorted values."""

    if not sorted_values:
        return None
    if quantile <= 0:
        return sorted_values[0]
    if quantile >= 1:
        return sorted_values[-1]
    position = quantile * (len(sorted_values) - 1)
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = position - lower_index
    return sorted_values[lower_index] * (1.0 - fraction) + sorted_values[upper_index] * fraction


def distribution_summary(values: Iterable[float]) -> dict[str, float | int | None]:
    rows = sorted(values)
    if not rows:
        return {"n": 0, "min": None, "mean": None, "max": None}
    return {
        "n": len(rows),
        "min": rows[0],
        "mean": mean(rows),
        "max": rows[-1],
    }
