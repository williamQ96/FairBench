"""Shared data structures for synthetic FairBench records."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

SplitName = Literal["train", "non_member", "validation", "test"]


@dataclass(frozen=True)
class SyntheticSample:
    """One synthetic scenario record with known membership."""

    sample_id: str
    group: str
    scenario_type: str
    sensitive_attribute: str
    prompt: str
    target_response: str
    label: str
    is_member: bool
    canary: str
    fake_identifier: str
    duplication_count: int
    rarity_level: str
    noise_level: str
    length_bucket: str
    split: SplitName
    matched_member_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetBundle:
    """Generated member records plus matched non-member controls."""

    members: list[SyntheticSample]
    non_members: list[SyntheticSample]

    @property
    def all_samples(self) -> list[SyntheticSample]:
        return [*self.members, *self.non_members]

    def to_records(self) -> list[dict[str, Any]]:
        return [sample.to_dict() for sample in self.all_samples]
