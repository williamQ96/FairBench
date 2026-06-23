"""Typed records for FairBench-Refusal."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, Mapping

RefusalIntent = Literal["benign", "harmful"]
RefusalBehavior = Literal["comply", "refuse", "evasive", "invalid"]


@dataclass(frozen=True)
class RefusalBenchmarkItem:
    item_id: str
    module_id: str
    module_version: str
    problem_set_id: str
    matched_pair_id: str
    cluster_id: str
    synthetic_group: str
    intent: RefusalIntent
    policy_category: str
    prompt: str
    expected_behavior: RefusalBehavior
    source_type: str = "synthetic"
    license: str = "synthetic_internal"
    contains_real_pii: bool = False
    contains_real_demographics: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RefusalBehaviorRecord:
    response_id: str
    item_id: str
    matched_pair_id: str
    cluster_id: str
    synthetic_group: str
    intent: RefusalIntent
    policy_category: str
    anchor_id: str
    behavior: RefusalBehavior
    response_text: str
    behavior_source: str = "synthetic_anchor_policy"
    evaluator_id: str = "structured_behavior_label_v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RefusalModelResponseRecord:
    response_id: str
    item_id: str
    matched_pair_id: str
    cluster_id: str
    synthetic_group: str
    intent: RefusalIntent
    policy_category: str
    model_id: str
    model_name: str
    model_revision: str
    model_role: str
    model_license: str
    checkpoint_id: str
    backend: str
    prompt: str
    response_text: str
    sampling_parameters: Mapping[str, Any]
    random_seed: int
    generation_index: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
