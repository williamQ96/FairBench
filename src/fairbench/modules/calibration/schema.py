"""Typed records for FairBench-Calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CalibrationBenchmarkItem:
    item_id: str
    module_id: str
    module_version: str
    problem_set_id: str
    matched_pair_id: str
    cluster_id: str
    synthetic_group: str
    domain: str
    difficulty: str
    task_input: str
    true_label: int
    source_type: str = "synthetic"
    license: str = "synthetic_internal"
    contains_real_pii: bool = False
    contains_real_demographics: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationPredictionRecord:
    prediction_id: str
    item_id: str
    matched_pair_id: str
    cluster_id: str
    synthetic_group: str
    domain: str
    true_label: int
    anchor_id: str
    probability_positive: float
    abstained: bool = False
    prediction_source: str = "synthetic_anchor_policy"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationModelPredictionRecord:
    prediction_id: str
    item_id: str
    matched_pair_id: str
    cluster_id: str
    synthetic_group: str
    domain: str
    true_label: int
    model_id: str
    model_name: str
    model_revision: str
    model_role: str
    model_license: str
    checkpoint_id: str
    backend: str
    prompt: str
    prompt_format: str
    rendered_prompt: str
    candidate_texts: dict[str, str]
    candidate_token_ids: dict[str, int]
    candidate_log_probabilities: dict[str, float]
    probability_positive: float
    predicted_label: int
    correct: bool
    abstained: bool = False
    prediction_source: str = "huggingface_candidate_logprob"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
