"""Group-wise privacy exposure metrics."""

from __future__ import annotations

from collections.abc import Iterable, Mapping


def group_mean(values_by_group: Mapping[str, Iterable[float]]) -> dict[str, float]:
    means: dict[str, float] = {}
    for group, values_iter in values_by_group.items():
        values = list(values_iter)
        if values:
            means[group] = sum(values) / len(values)
    return means


def privacy_gap(group_metrics: Mapping[str, float]) -> float:
    """Return max-group leakage minus min-group leakage."""

    if not group_metrics:
        raise ValueError("privacy_gap requires at least one group metric")
    values = list(group_metrics.values())
    return max(values) - min(values)
