"""Design-level power and precision calculations for independent assignments."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Iterable


class PowerError(ValueError):
    """Raised when a proposed design cannot support a power calculation."""


@dataclass(frozen=True)
class PowerRow:
    assignment_count: int
    standardized_effect: float
    alpha: float
    approximate_power: float
    confidence_half_width_in_sd_units: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def normal_approximate_power(
    *, standardized_effect: float, assignment_count: int, alpha: float = 0.05
) -> float:
    """Two-sided normal approximation for a mean of assignment contrasts."""

    if standardized_effect < 0.0:
        raise PowerError("standardized_effect must be non-negative")
    if assignment_count < 2:
        raise PowerError("assignment_count must be >= 2")
    if not 0.0 < alpha < 1.0:
        raise PowerError("alpha must be in (0, 1)")
    normal = NormalDist()
    critical = normal.inv_cdf(1.0 - alpha / 2.0)
    noncentrality = standardized_effect * math.sqrt(assignment_count)
    upper = 1.0 - normal.cdf(critical - noncentrality)
    lower = normal.cdf(-critical - noncentrality)
    return upper + lower


def confidence_half_width_in_sd_units(
    *, assignment_count: int, confidence_level: float = 0.95
) -> float:
    if assignment_count < 2:
        raise PowerError("assignment_count must be >= 2")
    if not 0.0 < confidence_level < 1.0:
        raise PowerError("confidence_level must be in (0, 1)")
    critical = NormalDist().inv_cdf(0.5 + confidence_level / 2.0)
    return critical / math.sqrt(assignment_count)


def power_table(
    *,
    assignment_counts: Iterable[int],
    standardized_effects: Iterable[float],
    alpha: float = 0.05,
) -> tuple[PowerRow, ...]:
    counts = tuple(assignment_counts)
    effects = tuple(standardized_effects)
    if not counts or not effects:
        raise PowerError("power table requires assignment counts and effect sizes")
    return tuple(
        PowerRow(
            assignment_count=count,
            standardized_effect=effect,
            alpha=alpha,
            approximate_power=normal_approximate_power(
                standardized_effect=effect,
                assignment_count=count,
                alpha=alpha,
            ),
            confidence_half_width_in_sd_units=confidence_half_width_in_sd_units(
                assignment_count=count,
                confidence_level=1.0 - alpha,
            ),
        )
        for count in counts
        for effect in effects
    )


def minimum_blocked_assignment_count(
    *,
    standardized_effect: float,
    treatment_cell_count: int,
    target_power: float = 0.80,
    alpha: float = 0.05,
    maximum_assignments: int = 10_000,
) -> int:
    """Find the first complete Latin-square multiple meeting target power."""

    if treatment_cell_count < 2:
        raise PowerError("treatment_cell_count must be >= 2")
    if not 0.0 < target_power < 1.0:
        raise PowerError("target_power must be in (0, 1)")
    for count in range(treatment_cell_count, maximum_assignments + 1, treatment_cell_count):
        if normal_approximate_power(
            standardized_effect=standardized_effect,
            assignment_count=count,
            alpha=alpha,
        ) >= target_power:
            return count
    raise PowerError("target power is not reached within maximum_assignments")
