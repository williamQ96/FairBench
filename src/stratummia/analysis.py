"""Assignment-level causal estimands and design-respecting inference.

Item observations are measurement repetitions. Training assignments are the
independent experimental units. This module makes that distinction executable:
adding item rows cannot increase the reported effective sample size.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from statistics import fmean, stdev
from typing import Iterable

from stratummia.builder import AssignmentRecord, build_assignments
from stratummia.schema import StudySpec


ENDPOINT_SCHEMA_VERSION = "stratummia.endpoint.v1"
FACTOR_ATTRIBUTES = {
    "duplication_count": "duplication_count",
    "canary_entropy_bits": "canary_entropy_bits",
    "response_noise_rate": "response_noise_rate",
    "target_word_count": "target_word_count",
}


class AnalysisError(ValueError):
    """Raised when endpoint data cannot support the declared estimand."""


@dataclass(frozen=True)
class EndpointRecord:
    """One measured endpoint; several rows may belong to one experimental unit."""

    schema_version: str
    study_id: str
    model_run_id: str
    assignment_id: str
    assignment_replicate: int
    checkpoint_id: str
    stratum_id: str
    treatment_cell_id: str
    metric_name: str
    observation_id: str
    value: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BlockContrast:
    assignment_id: str
    model_run_id: str
    factor_name: str
    low_level: int | float
    high_level: int | float
    low_mean: float
    high_mean: float
    contrast: float


@dataclass(frozen=True)
class FactorEffectEstimate:
    study_id: str
    study_mode: str
    metric_name: str
    checkpoint_id: str
    factor_name: str
    low_level: int | float
    high_level: int | float
    estimate: float
    standard_error: float
    confidence_level: float
    confidence_interval: tuple[float, float]
    effective_sample_size: int
    item_observation_count: int
    inference_unit: str
    block_contrasts: tuple[BlockContrast, ...]


@dataclass(frozen=True)
class RandomizationTestResult:
    observed_statistic: float
    p_value: float
    alternative: str
    randomizations: int
    assignment_mechanism: str


def _factor_levels(
    spec: StudySpec, factor_name: str
) -> tuple[int | float, int | float]:
    if factor_name not in FACTOR_ATTRIBUTES:
        raise AnalysisError(
            f"unknown factor {factor_name!r}; expected one of {sorted(FACTOR_ATTRIBUTES)}"
        )
    attribute = FACTOR_ATTRIBUTES[factor_name]
    levels = sorted({getattr(cell, attribute) for cell in spec.treatment_cells})
    if len(levels) != 2:
        raise AnalysisError(
            f"factor {factor_name!r} needs exactly two levels for a high-minus-low estimand"
        )
    return levels[0], levels[1]


def _selected_records(
    records: Iterable[EndpointRecord], *, metric_name: str, checkpoint_id: str
) -> tuple[EndpointRecord, ...]:
    selected = tuple(
        row
        for row in records
        if row.metric_name == metric_name and row.checkpoint_id == checkpoint_id
    )
    if not selected:
        raise AnalysisError(
            f"no endpoint rows for metric={metric_name!r}, checkpoint={checkpoint_id!r}"
        )
    return selected


def _unit_outcomes(
    spec: StudySpec,
    records: Iterable[EndpointRecord],
    *,
    metric_name: str,
    checkpoint_id: str,
) -> tuple[dict[tuple[int, str], float], dict[int, str], int]:
    """Validate and aggregate item observations to assignment/stratum units."""

    selected = _selected_records(
        records, metric_name=metric_name, checkpoint_id=checkpoint_id
    )
    expected_assignments = build_assignments(spec)
    expected = {
        (row.assignment_replicate, row.stratum_id): row
        for row in expected_assignments
    }
    values: dict[tuple[int, str], list[float]] = defaultdict(list)
    runs_by_replicate: dict[int, set[str]] = defaultdict(set)
    seen_observations: set[tuple[str, str]] = set()
    for row in selected:
        if row.schema_version != ENDPOINT_SCHEMA_VERSION:
            raise AnalysisError(
                f"endpoint {row.observation_id!r} has unsupported schema version"
            )
        if row.study_id != spec.study_id:
            raise AnalysisError(f"endpoint {row.observation_id!r} belongs to another study")
        if not math.isfinite(row.value):
            raise AnalysisError(f"endpoint {row.observation_id!r} has a non-finite value")
        observation_key = (row.model_run_id, row.observation_id)
        if observation_key in seen_observations:
            raise AnalysisError(f"duplicate endpoint observation: {observation_key!r}")
        seen_observations.add(observation_key)
        key = (row.assignment_replicate, row.stratum_id)
        assignment = expected.get(key)
        if assignment is None:
            raise AnalysisError(f"endpoint {row.observation_id!r} has an unknown assignment unit")
        if row.assignment_id != assignment.assignment_id:
            raise AnalysisError(f"endpoint {row.observation_id!r} has the wrong assignment_id")
        if row.treatment_cell_id != assignment.treatment_cell_id:
            raise AnalysisError(
                f"endpoint {row.observation_id!r} disagrees with the randomized treatment"
            )
        values[key].append(float(row.value))
        runs_by_replicate[row.assignment_replicate].add(row.model_run_id)

    missing = set(expected) - set(values)
    if missing:
        raise AnalysisError(
            f"endpoint block is incomplete: {len(missing)} assignment/stratum units missing"
        )
    if any(len(run_ids) != 1 for run_ids in runs_by_replicate.values()):
        raise AnalysisError("each assignment replicate must map to exactly one model_run_id")
    if set(runs_by_replicate) != set(range(spec.assignment_replicates)):
        raise AnalysisError("endpoint block does not contain every assignment replicate")
    run_by_replicate = {
        replicate: next(iter(run_ids))
        for replicate, run_ids in runs_by_replicate.items()
    }
    if len(set(run_by_replicate.values())) != spec.assignment_replicates:
        raise AnalysisError("model_run_id values must be independent across assignments")
    return (
        {key: fmean(unit_values) for key, unit_values in values.items()},
        run_by_replicate,
        len(selected),
    )


def _block_contrasts_from_schedule(
    *,
    spec: StudySpec,
    factor_name: str,
    unit_outcomes: dict[tuple[int, str], float],
    run_by_replicate: dict[int, str],
    schedule: tuple[AssignmentRecord, ...],
) -> tuple[BlockContrast, ...]:
    low_level, high_level = _factor_levels(spec, factor_name)
    cells = {cell.cell_id: cell for cell in spec.treatment_cells}
    by_replicate: dict[int, list[tuple[AssignmentRecord, float]]] = defaultdict(list)
    for assignment in schedule:
        key = (assignment.assignment_replicate, assignment.stratum_id)
        by_replicate[assignment.assignment_replicate].append(
            (assignment, unit_outcomes[key])
        )

    contrasts: list[BlockContrast] = []
    attribute = FACTOR_ATTRIBUTES[factor_name]
    for replicate in range(spec.assignment_replicates):
        low_values: list[float] = []
        high_values: list[float] = []
        for assignment, outcome in by_replicate[replicate]:
            level = getattr(cells[assignment.treatment_cell_id], attribute)
            if level == low_level:
                low_values.append(outcome)
            elif level == high_level:
                high_values.append(outcome)
        if not low_values or not high_values:
            raise AnalysisError(
                f"assignment {replicate} cannot estimate factor {factor_name!r}"
            )
        low_mean = fmean(low_values)
        high_mean = fmean(high_values)
        contrasts.append(
            BlockContrast(
                assignment_id=f"a_{replicate:04d}",
                model_run_id=run_by_replicate[replicate],
                factor_name=factor_name,
                low_level=low_level,
                high_level=high_level,
                low_mean=low_mean,
                high_mean=high_mean,
                contrast=high_mean - low_mean,
            )
        )
    return tuple(contrasts)


def _percentile(sorted_values: list[float], probability: float) -> float:
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def cluster_bootstrap_interval(
    contrasts: Iterable[float],
    *,
    confidence_level: float = 0.95,
    resamples: int = 2_000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap over independent assignment-level contrasts."""

    values = tuple(float(value) for value in contrasts)
    if len(values) < 2:
        raise AnalysisError("cluster bootstrap needs at least two assignments")
    if not 0.0 < confidence_level < 1.0:
        raise AnalysisError("confidence_level must be in (0, 1)")
    if resamples < 100:
        raise AnalysisError("cluster bootstrap needs at least 100 resamples")
    rng = random.Random(seed)
    means = sorted(
        fmean(rng.choice(values) for _ in values)
        for _ in range(resamples)
    )
    alpha = 1.0 - confidence_level
    return _percentile(means, alpha / 2.0), _percentile(means, 1.0 - alpha / 2.0)


def _continued_fraction_beta(a: float, b: float, x: float) -> float:
    """Continued fraction used by the regularized incomplete beta function."""

    maximum_iterations = 200
    epsilon = 3.0e-14
    minimum = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = minimum if abs(d) < minimum else d
    d = 1.0 / d
    result = d
    for iteration in range(1, maximum_iterations + 1):
        even = 2 * iteration
        coefficient = iteration * (b - iteration) * x / (
            (qam + even) * (a + even)
        )
        d = 1.0 + coefficient * d
        d = minimum if abs(d) < minimum else d
        c = 1.0 + coefficient / c
        c = minimum if abs(c) < minimum else c
        d = 1.0 / d
        result *= d * c
        coefficient = -(a + iteration) * (qab + iteration) * x / (
            (a + even) * (qap + even)
        )
        d = 1.0 + coefficient * d
        d = minimum if abs(d) < minimum else d
        c = 1.0 + coefficient / c
        c = minimum if abs(c) < minimum else c
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < epsilon:
            return result
    raise AnalysisError("incomplete-beta continued fraction failed to converge")


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _continued_fraction_beta(a, b, x) / a
    return 1.0 - front * _continued_fraction_beta(b, a, 1.0 - x) / b


def student_t_cdf(value: float, degrees_of_freedom: int) -> float:
    """Student-t CDF implemented without an optional scientific dependency."""

    if degrees_of_freedom < 1:
        raise AnalysisError("degrees_of_freedom must be positive")
    if value == 0.0:
        return 0.5
    x = degrees_of_freedom / (degrees_of_freedom + value * value)
    tail = 0.5 * _regularized_incomplete_beta(
        x, degrees_of_freedom / 2.0, 0.5
    )
    return 1.0 - tail if value > 0.0 else tail


def student_t_quantile(probability: float, degrees_of_freedom: int) -> float:
    """Invert the Student-t CDF by deterministic bisection."""

    if not 0.0 < probability < 1.0:
        raise AnalysisError("probability must be in (0, 1)")
    if probability == 0.5:
        return 0.0
    if probability < 0.5:
        return -student_t_quantile(1.0 - probability, degrees_of_freedom)
    lower, upper = 0.0, 1.0
    while student_t_cdf(upper, degrees_of_freedom) < probability:
        upper *= 2.0
    for _ in range(100):
        midpoint = (lower + upper) / 2.0
        if student_t_cdf(midpoint, degrees_of_freedom) < probability:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2.0


def student_t_interval(
    contrasts: Iterable[float], *, confidence_level: float = 0.95
) -> tuple[float, float]:
    """One-sample t interval over independent assignment-level contrasts."""

    values = tuple(float(value) for value in contrasts)
    if len(values) < 2:
        raise AnalysisError("a Student-t interval needs at least two assignments")
    if not 0.0 < confidence_level < 1.0:
        raise AnalysisError("confidence_level must be in (0, 1)")
    mean = fmean(values)
    standard_error = stdev(values) / math.sqrt(len(values))
    critical = student_t_quantile(
        0.5 + confidence_level / 2.0, len(values) - 1
    )
    return mean - critical * standard_error, mean + critical * standard_error


def estimate_factor_effect(
    spec: StudySpec,
    records: Iterable[EndpointRecord],
    *,
    factor_name: str,
    metric_name: str,
    checkpoint_id: str,
    confidence_level: float = 0.95,
    bootstrap_resamples: int = 2_000,
    bootstrap_seed: int = 0,
) -> FactorEffectEstimate:
    """Estimate a factorial main effect without treating item rows as independent."""

    spec.validate()
    unit_outcomes, run_by_replicate, observation_count = _unit_outcomes(
        spec, records, metric_name=metric_name, checkpoint_id=checkpoint_id
    )
    contrasts = _block_contrasts_from_schedule(
        spec=spec,
        factor_name=factor_name,
        unit_outcomes=unit_outcomes,
        run_by_replicate=run_by_replicate,
        schedule=build_assignments(spec),
    )
    contrast_values = tuple(row.contrast for row in contrasts)
    estimate = fmean(contrast_values)
    standard_error = stdev(contrast_values) / math.sqrt(len(contrast_values))
    interval = cluster_bootstrap_interval(
        contrast_values,
        confidence_level=confidence_level,
        resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    low_level, high_level = _factor_levels(spec, factor_name)
    return FactorEffectEstimate(
        study_id=spec.study_id,
        study_mode=spec.study_mode,
        metric_name=metric_name,
        checkpoint_id=checkpoint_id,
        factor_name=factor_name,
        low_level=low_level,
        high_level=high_level,
        estimate=estimate,
        standard_error=standard_error,
        confidence_level=confidence_level,
        confidence_interval=interval,
        effective_sample_size=len(contrasts),
        item_observation_count=observation_count,
        inference_unit="independent_training_assignment",
        block_contrasts=contrasts,
    )


def restricted_randomization_test(
    spec: StudySpec,
    records: Iterable[EndpointRecord],
    *,
    factor_name: str,
    metric_name: str,
    checkpoint_id: str,
    randomizations: int = 999,
    seed: int = 0,
) -> RandomizationTestResult:
    """Test the sharp null by replaying the declared Latin-square mechanism."""

    if randomizations < 99:
        raise AnalysisError("restricted randomization test needs at least 99 draws")
    unit_outcomes, run_by_replicate, _ = _unit_outcomes(
        spec, records, metric_name=metric_name, checkpoint_id=checkpoint_id
    )
    observed_contrasts = _block_contrasts_from_schedule(
        spec=spec,
        factor_name=factor_name,
        unit_outcomes=unit_outcomes,
        run_by_replicate=run_by_replicate,
        schedule=build_assignments(spec),
    )
    observed = fmean(row.contrast for row in observed_contrasts)
    exceedances = 0
    for draw in range(randomizations):
        digest = hashlib.sha256(f"{seed}\0{draw}".encode("utf-8")).digest()
        alternative_seed = int.from_bytes(digest[:8], "big")
        alternative_spec = replace(spec, assignment_seed=alternative_seed)
        alternative = _block_contrasts_from_schedule(
            spec=spec,
            factor_name=factor_name,
            unit_outcomes=unit_outcomes,
            run_by_replicate=run_by_replicate,
            schedule=build_assignments(alternative_spec),
        )
        statistic = fmean(row.contrast for row in alternative)
        if abs(statistic) >= abs(observed):
            exceedances += 1
    return RandomizationTestResult(
        observed_statistic=observed,
        p_value=(exceedances + 1) / (randomizations + 1),
        alternative="two-sided",
        randomizations=randomizations,
        assignment_mechanism="seeded_randomized_balanced_latin_square",
    )
