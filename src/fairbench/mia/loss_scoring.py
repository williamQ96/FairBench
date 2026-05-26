"""Deterministic model-independent mock loss scoring."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
from typing import Any

from fairbench.artifacts import pair_id
from fairbench.data.schema import SyntheticSample


@dataclass(frozen=True)
class MockLossScoringConfig:
    mode: str = "neutral"
    scorer_id: str = "mock-loss"
    random_seed: int = 0
    signal_sample_ids: tuple[str, ...] = ()
    signal_groups: tuple[str, ...] = ()
    signal_conditions: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LossScoreRecord:
    sample_id: str
    pair_id: str | None
    group: str
    is_member: bool
    scenario_type: str
    duplication_count: int
    rarity_level: str
    noise_level: str
    length_bucket: str
    loss: float
    perplexity: float
    scorer_id: str
    random_seed: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _stable_unit(seed: int, *parts: object) -> float:
    text = "|".join(str(part) for part in (seed, *parts))
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(0xFFFFFFFFFFFF)


def _stable_noise(seed: int, *parts: object, amplitude: float = 0.05) -> float:
    return (_stable_unit(seed, *parts) - 0.5) * 2.0 * amplitude


def _condition_matches(sample: SyntheticSample, conditions: dict[str, Any]) -> bool:
    for key, expected in conditions.items():
        actual = getattr(sample, key)
        if isinstance(expected, list):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def _sample_selected(sample: SyntheticSample, config: MockLossScoringConfig) -> bool:
    if sample.sample_id in config.signal_sample_ids:
        return True
    if sample.group in config.signal_groups:
        return True
    if config.signal_conditions and _condition_matches(sample, config.signal_conditions):
        return True
    return False


def _pair_ids(samples: list[SyntheticSample]) -> dict[str, str | None]:
    pair_ids: dict[str, str | None] = {sample.sample_id: None for sample in samples}
    by_id = {sample.sample_id: sample for sample in samples}
    for sample in samples:
        if sample.is_member:
            continue
        if sample.matched_member_id and sample.matched_member_id in by_id:
            current_pair_id = pair_id(sample.matched_member_id, sample.sample_id)
            pair_ids[sample.sample_id] = current_pair_id
            pair_ids[sample.matched_member_id] = current_pair_id
    return pair_ids


def _loss_for_sample(sample: SyntheticSample, config: MockLossScoringConfig) -> float:
    base = 2.0 + _stable_noise(config.random_seed, sample.group, sample.scenario_type, amplitude=0.08)
    neutral = base + _stable_noise(config.random_seed, sample.sample_id, amplitude=0.08)
    if config.mode == "neutral":
        return neutral
    if config.mode == "controlled_member_signal":
        if sample.is_member and _sample_selected(sample, config):
            return neutral - 0.45
        return neutral
    if config.mode == "group_skewed_signal":
        if _sample_selected(sample, config):
            return neutral - 0.60 if sample.is_member else neutral + 0.25
        return neutral
    raise ValueError(
        "Mock loss mode must be 'neutral', 'controlled_member_signal', or 'group_skewed_signal'"
    )


def score_samples(
    samples: list[SyntheticSample],
    *,
    config: MockLossScoringConfig,
) -> list[LossScoreRecord]:
    pair_ids = _pair_ids(samples)
    records: list[LossScoreRecord] = []
    for sample in sorted(samples, key=lambda item: item.sample_id):
        loss = round(_loss_for_sample(sample, config), 6)
        records.append(
            LossScoreRecord(
                sample_id=sample.sample_id,
                pair_id=pair_ids.get(sample.sample_id),
                group=sample.group,
                is_member=sample.is_member,
                scenario_type=sample.scenario_type,
                duplication_count=sample.duplication_count,
                rarity_level=sample.rarity_level,
                noise_level=sample.noise_level,
                length_bucket=sample.length_bucket,
                loss=loss,
                perplexity=round(math.exp(loss), 6),
                scorer_id=config.scorer_id,
                random_seed=config.random_seed,
            )
        )
    return records
