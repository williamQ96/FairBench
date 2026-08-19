"""Versioned preregistration metadata kept separate from executable study data."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from stratummia.schema import StudySpec


ANALYSIS_PLAN_SCHEMA_VERSION = "stratummia.analysis_plan.v1"


class AnalysisPlanError(ValueError):
    """Raised when a preregistration is ambiguous or internally inconsistent."""


@dataclass(frozen=True)
class AnalysisPlan:
    schema_version: str
    plan_id: str
    study_id: str
    status: str
    primary_endpoint: str
    primary_factor: str
    estimand: str
    checkpoint_id: str
    alpha: float
    confidence_level: float
    bootstrap_resamples: int
    randomization_draws: int
    minimum_assignment_count: int
    multiplicity_policy: str
    missing_run_policy: str
    positive_control_gate: str
    secondary_endpoints: tuple[str, ...]
    secondary_factors: tuple[str, ...]

    def validate(self) -> None:
        if self.schema_version != ANALYSIS_PLAN_SCHEMA_VERSION:
            raise AnalysisPlanError(
                f"schema_version must be {ANALYSIS_PLAN_SCHEMA_VERSION!r}"
            )
        if self.status not in {"draft", "locked"}:
            raise AnalysisPlanError("status must be draft or locked")
        if self.estimand != "assignment_mean_high_minus_low_pair_gap":
            raise AnalysisPlanError("unsupported primary estimand")
        if not 0.0 < self.alpha < 1.0:
            raise AnalysisPlanError("alpha must be in (0, 1)")
        if self.confidence_level != 1.0 - self.alpha:
            raise AnalysisPlanError("confidence_level must equal 1 - alpha")
        if self.bootstrap_resamples < 1_000:
            raise AnalysisPlanError("bootstrap_resamples must be >= 1000")
        if self.randomization_draws < 999:
            raise AnalysisPlanError("randomization_draws must be >= 999")
        if self.minimum_assignment_count < 2:
            raise AnalysisPlanError("minimum_assignment_count must be >= 2")
        if self.multiplicity_policy not in {
            "single_primary_secondary_descriptive",
            "holm_familywise",
        }:
            raise AnalysisPlanError("unsupported multiplicity_policy")
        if self.missing_run_policy not in {"fail_primary_analysis", "locked_imputation"}:
            raise AnalysisPlanError("unsupported missing_run_policy")
        required = (
            self.plan_id,
            self.study_id,
            self.primary_endpoint,
            self.primary_factor,
            self.checkpoint_id,
            self.positive_control_gate,
        )
        if any(not value.strip() for value in required):
            raise AnalysisPlanError("analysis-plan identifiers and policies must be non-empty")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_analysis_plan(path: str | Path) -> AnalysisPlan:
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AnalysisPlanError(f"invalid JSON in {source}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise AnalysisPlanError("analysis plan must be a JSON object")
    try:
        plan = AnalysisPlan(
            schema_version=str(raw["schema_version"]),
            plan_id=str(raw["plan_id"]),
            study_id=str(raw["study_id"]),
            status=str(raw["status"]),
            primary_endpoint=str(raw["primary_endpoint"]),
            primary_factor=str(raw["primary_factor"]),
            estimand=str(raw["estimand"]),
            checkpoint_id=str(raw["checkpoint_id"]),
            alpha=float(raw["alpha"]),
            confidence_level=float(raw["confidence_level"]),
            bootstrap_resamples=int(raw["bootstrap_resamples"]),
            randomization_draws=int(raw["randomization_draws"]),
            minimum_assignment_count=int(raw["minimum_assignment_count"]),
            multiplicity_policy=str(raw["multiplicity_policy"]),
            missing_run_policy=str(raw["missing_run_policy"]),
            positive_control_gate=str(raw["positive_control_gate"]),
            secondary_endpoints=tuple(str(value) for value in raw["secondary_endpoints"]),
            secondary_factors=tuple(str(value) for value in raw["secondary_factors"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise AnalysisPlanError(f"invalid analysis plan: {exc}") from exc
    plan.validate()
    return plan


def validate_plan_for_study(plan: AnalysisPlan, study: StudySpec) -> None:
    plan.validate()
    study.validate()
    if plan.study_id != study.study_id:
        raise AnalysisPlanError("analysis plan and study identify different studies")
    if study.assignment_replicates < plan.minimum_assignment_count:
        raise AnalysisPlanError(
            "study has fewer independent assignments than the analysis-plan minimum"
        )
    if plan.status == "locked" and study.study_mode != "confirmatory":
        raise AnalysisPlanError("a locked plan requires a confirmatory study specification")
