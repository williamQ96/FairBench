"""Exact tests and prospective power for paired binary outcomes."""

from __future__ import annotations

import math
from functools import lru_cache


class PairedBinaryError(ValueError):
    """Raised when paired-binary test assumptions are invalid."""


def _binomial_probability(n: int, k: int, probability: float) -> float:
    if not 0 <= k <= n:
        return 0.0
    if probability == 0.0:
        return 1.0 if k == 0 else 0.0
    if probability == 1.0:
        return 1.0 if k == n else 0.0
    return (
        math.comb(n, k)
        * probability**k
        * (1.0 - probability) ** (n - k)
    )


@lru_cache(maxsize=None)
def _null_lower_tail(discordant_count: int) -> tuple[float, ...]:
    if discordant_count < 0:
        raise PairedBinaryError("discordant_count must be >= 0")
    probability = 0.5**discordant_count
    cumulative = probability
    tails = [cumulative]
    for value in range(discordant_count // 2):
        probability *= (discordant_count - value) / (value + 1)
        cumulative += probability
        tails.append(cumulative)
    return tuple(tails)


@lru_cache(maxsize=None)
def exact_two_sided_sign_p_value(
    discordant_count: int,
    target_only_count: int,
) -> float:
    """Exact two-sided sign-test p-value conditional on discordant pairs."""

    if not 0 <= target_only_count <= discordant_count:
        raise PairedBinaryError(
            "target_only_count must be in [0, discordant_count]"
        )
    if discordant_count == 0:
        return 1.0
    lower_count = min(
        target_only_count,
        discordant_count - target_only_count,
    )
    return min(1.0, 2.0 * _null_lower_tail(discordant_count)[lower_count])


@lru_cache(maxsize=None)
def _rejection_cutoff(discordant_count: int, alpha: float) -> int:
    cutoff = -1
    for lower_count, cumulative in enumerate(
        _null_lower_tail(discordant_count)
    ):
        if min(1.0, 2.0 * cumulative) <= alpha + 1e-12:
            cutoff = lower_count
        else:
            break
    return cutoff


def _binomial_lower_tail(
    n: int,
    maximum_count: int,
    probability: float,
) -> float:
    if maximum_count < 0:
        return 0.0
    if maximum_count >= n:
        return 1.0
    if probability == 0.0:
        return 1.0
    if probability == 1.0:
        return 0.0
    mass = (1.0 - probability) ** n
    cumulative = mass
    odds = probability / (1.0 - probability)
    for value in range(maximum_count):
        mass *= ((n - value) / (value + 1)) * odds
        cumulative += mass
    return min(max(cumulative, 0.0), 1.0)


@lru_cache(maxsize=None)
def _conditional_rejection_probability(
    discordant_count: int,
    target_only_probability: float,
    alpha: float,
) -> float:
    cutoff = _rejection_cutoff(discordant_count, alpha)
    if cutoff < 0:
        return 0.0
    lower = _binomial_lower_tail(
        discordant_count,
        cutoff,
        target_only_probability,
    )
    upper = _binomial_lower_tail(
        discordant_count,
        cutoff,
        1.0 - target_only_probability,
    )
    return min(lower + upper, 1.0)


def matched_sign_test_power(
    pair_count: int,
    *,
    discordance_rate: float,
    signed_gap: float,
    alpha: float = 0.05,
) -> float:
    """Exact unconditional power under a paired binary data-generating model."""

    if pair_count < 1:
        raise PairedBinaryError("pair_count must be >= 1")
    if not 0.0 <= discordance_rate <= 1.0:
        raise PairedBinaryError("discordance_rate must be in [0, 1]")
    if abs(signed_gap) > discordance_rate + 1e-12:
        raise PairedBinaryError(
            "abs(signed_gap) cannot exceed discordance_rate"
        )
    if not 0.0 < alpha < 1.0:
        raise PairedBinaryError("alpha must be in (0, 1)")
    if discordance_rate == 0.0:
        return 0.0
    target_only_probability = (
        discordance_rate + signed_gap
    ) / (2.0 * discordance_rate)
    power = 0.0
    for discordant_count in range(pair_count + 1):
        probability_of_discordance_count = _binomial_probability(
            pair_count,
            discordant_count,
            discordance_rate,
        )
        power += probability_of_discordance_count * (
            _conditional_rejection_probability(
                discordant_count,
                target_only_probability,
                alpha,
            )
        )
    return min(max(power, 0.0), 1.0)


def minimum_pairs_for_power(
    *,
    discordance_rate: float,
    signed_gap: float,
    target_power: float = 0.8,
    alpha: float = 0.05,
    maximum_pair_count: int = 500,
) -> int | None:
    if not 0.0 < target_power < 1.0:
        raise PairedBinaryError("target_power must be in (0, 1)")
    for pair_count in range(2, maximum_pair_count + 1):
        power = matched_sign_test_power(
            pair_count,
            discordance_rate=discordance_rate,
            signed_gap=signed_gap,
            alpha=alpha,
        )
        if power >= target_power:
            return pair_count
    return None


def minimum_detectable_gap(
    pair_count: int,
    *,
    discordance_rate: float,
    target_power: float = 0.8,
    alpha: float = 0.05,
    resolution: float = 0.001,
) -> float | None:
    if not 0.0 < resolution <= 0.05:
        raise PairedBinaryError("resolution must be in (0, 0.05]")
    steps = int(math.floor(discordance_rate / resolution))
    candidates = [resolution * index for index in range(1, steps + 1)]
    if not candidates or candidates[-1] < discordance_rate - 1e-12:
        candidates.append(discordance_rate)
    for gap in candidates:
        if matched_sign_test_power(
            pair_count,
            discordance_rate=discordance_rate,
            signed_gap=gap,
            alpha=alpha,
        ) >= target_power:
            return gap
    return None
