"""Bootstrap confidence intervals for small FairBench artifact summaries."""

from __future__ import annotations

import random
from typing import Callable, Sequence, TypeVar

from fairbench.analysis.stats import StatisticalEstimate, mean, percentile

T = TypeVar("T")


def bootstrap_ci(
    values: Sequence[float],
    *,
    metric_name: str,
    confidence_level: float = 0.95,
    n_bootstrap: int = 1000,
    random_seed: int = 0,
    seed_count: int | None = None,
) -> StatisticalEstimate:
    return bootstrap_statistic_ci(
        list(values),
        statistic=lambda rows: mean(rows),
        metric_name=metric_name,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        random_seed=random_seed,
        seed_count=seed_count,
    )


def bootstrap_statistic_ci(
    records: Sequence[T],
    *,
    statistic: Callable[[list[T]], float | None],
    metric_name: str,
    confidence_level: float = 0.95,
    n_bootstrap: int = 1000,
    random_seed: int = 0,
    seed_count: int | None = None,
) -> StatisticalEstimate:
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")
    if n_bootstrap < 0:
        raise ValueError("n_bootstrap must be >= 0")
    rows = list(records)
    estimate = statistic(rows) if rows else None
    if not rows:
        return StatisticalEstimate(
            metric_name=metric_name,
            estimate=None,
            ci_low=None,
            ci_high=None,
            confidence_level=confidence_level,
            n_bootstrap=n_bootstrap,
            n_records=0,
            seed_count=seed_count,
            notes="no records available for bootstrap",
        )
    if len(rows) == 1 or n_bootstrap == 0:
        note = "single record; CI collapses to estimate" if len(rows) == 1 else "bootstrap disabled"
        return StatisticalEstimate(
            metric_name=metric_name,
            estimate=estimate,
            ci_low=estimate,
            ci_high=estimate,
            confidence_level=confidence_level,
            n_bootstrap=n_bootstrap,
            n_records=len(rows),
            seed_count=seed_count,
            notes=note,
        )
    rng = random.Random(random_seed)
    sampled_stats: list[float] = []
    for _ in range(n_bootstrap):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        value = statistic(sample)
        if value is not None:
            sampled_stats.append(float(value))
    sampled_stats.sort()
    alpha = 1.0 - confidence_level
    return StatisticalEstimate(
        metric_name=metric_name,
        estimate=estimate,
        ci_low=percentile(sampled_stats, alpha / 2.0),
        ci_high=percentile(sampled_stats, 1.0 - alpha / 2.0),
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        n_records=len(rows),
        seed_count=seed_count,
        notes="bootstrap over records with replacement",
    )
