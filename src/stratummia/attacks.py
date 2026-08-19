"""Membership-inference attack ladder over immutable item-score artifacts."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

from stratummia.analysis import ENDPOINT_SCHEMA_VERSION, EndpointRecord
from stratummia.scoring import ItemScore


ATTACK_SCORE_SCHEMA_VERSION = "stratummia.attack_score.v1"
ATTACK_EVALUATION_SCHEMA_VERSION = "stratummia.attack_evaluation.v2"


class AttackError(ValueError):
    """Raised when attack inputs are incomplete, mismatched, or degenerate."""


@dataclass(frozen=True)
class AttackInput:
    study_id: str
    model_run_id: str
    checkpoint_id: str
    assignment_id: str
    assignment_replicate: int
    item_id: str
    matched_pair_id: str
    stratum_id: str
    treatment_cell_id: str
    is_member: bool
    mean_target_log_probability: float
    total_target_log_probability: float
    min_k_10_mean_log_probability: float
    min_k_20_mean_log_probability: float
    min_k_plus_plus_10: float
    min_k_plus_plus_20: float
    zlib_bytes: int


@dataclass(frozen=True)
class AttackScore:
    schema_version: str
    study_id: str
    model_run_id: str
    checkpoint_id: str
    assignment_id: str
    assignment_replicate: int
    attack_name: str
    item_id: str
    matched_pair_id: str
    stratum_id: str
    treatment_cell_id: str
    is_member: bool
    score: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PairAttackGap:
    attack_name: str
    study_id: str
    model_run_id: str
    checkpoint_id: str
    assignment_id: str
    assignment_replicate: int
    matched_pair_id: str
    stratum_id: str
    treatment_cell_id: str
    member_item_id: str
    nonmember_item_id: str
    member_score: float
    nonmember_score: float
    gap: float


@dataclass(frozen=True)
class AttackEvaluation:
    schema_version: str
    study_id: str
    model_run_id: str
    checkpoint_id: str
    attack_name: str
    member_count: int
    nonmember_count: int
    roc_auc: float
    empirical_fpr_resolution: float
    tpr_at_zero_empirical_fpr: float
    tpr_at_fpr_1_percent: float | None
    tpr_at_fpr_5_percent: float | None
    fpr_at_tpr_95_percent: float
    item_scores: tuple[AttackScore, ...]
    pair_gaps: tuple[PairAttackGap, ...]

    def to_summary_dict(self) -> dict[str, object]:
        value = asdict(self)
        value.pop("item_scores")
        value.pop("pair_gaps")
        return value


def attack_input_from_item_score(score: ItemScore) -> AttackInput:
    return AttackInput(
        **{
            name: getattr(score, name)
            for name in AttackInput.__dataclass_fields__
        }
    )


def attack_input_from_mapping(raw: Mapping[str, object]) -> AttackInput:
    if not isinstance(raw.get("is_member"), bool):
        raise AttackError("invalid item-score summary: is_member must be a JSON boolean")
    try:
        return AttackInput(
            study_id=str(raw["study_id"]),
            model_run_id=str(raw["model_run_id"]),
            checkpoint_id=str(raw["checkpoint_id"]),
            assignment_id=str(raw["assignment_id"]),
            assignment_replicate=int(raw["assignment_replicate"]),
            item_id=str(raw["item_id"]),
            matched_pair_id=str(raw["matched_pair_id"]),
            stratum_id=str(raw["stratum_id"]),
            treatment_cell_id=str(raw["treatment_cell_id"]),
            is_member=raw["is_member"],
            mean_target_log_probability=float(raw["mean_target_log_probability"]),
            total_target_log_probability=float(raw["total_target_log_probability"]),
            min_k_10_mean_log_probability=float(raw["min_k_10_mean_log_probability"]),
            min_k_20_mean_log_probability=float(raw["min_k_20_mean_log_probability"]),
            min_k_plus_plus_10=float(raw["min_k_plus_plus_10"]),
            min_k_plus_plus_20=float(raw["min_k_plus_plus_20"]),
            zlib_bytes=int(raw["zlib_bytes"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise AttackError(f"invalid item-score summary: {exc}") from exc


def load_attack_inputs(path: str | Path) -> tuple[AttackInput, ...]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AttackError(f"invalid JSON on line {line_number}: {exc}") from exc
            if not isinstance(raw, Mapping):
                raise AttackError(f"item-score line {line_number} must be an object")
            rows.append(attack_input_from_mapping(raw))
    if not rows:
        raise AttackError("item-score artifact is empty")
    return tuple(rows)


def _roc_auc(scores: tuple[AttackScore, ...]) -> float:
    members = [row.score for row in scores if row.is_member]
    nonmembers = [row.score for row in scores if not row.is_member]
    if not members or not nonmembers:
        raise AttackError("AUROC requires both member and nonmember scores")
    wins = sum(
        1.0 if member > nonmember else 0.5 if member == nonmember else 0.0
        for member in members
        for nonmember in nonmembers
    )
    return wins / (len(members) * len(nonmembers))


def _operating_points(
    scores: tuple[AttackScore, ...]
) -> tuple[float, float | None, float | None, float]:
    members = [row.score for row in scores if row.is_member]
    nonmembers = [row.score for row in scores if not row.is_member]
    thresholds = [math.inf, *sorted({row.score for row in scores}, reverse=True), -math.inf]
    points = []
    for threshold in thresholds:
        tpr = sum(value >= threshold for value in members) / len(members)
        fpr = sum(value >= threshold for value in nonmembers) / len(nonmembers)
        points.append((fpr, tpr))
    # Do not disguise a zero-false-positive estimate as a 1% or 5% operating
    # point when the empirical control set cannot resolve that FPR. Threshold
    # selection and evaluation are still in-sample here; cross-run transfer is
    # a separate analysis.
    resolution = 1.0 / len(nonmembers)
    tpr_zero = max(tpr for fpr, tpr in points if fpr == 0.0)
    tpr_1 = (
        max(tpr for fpr, tpr in points if fpr <= 0.01)
        if resolution <= 0.01
        else None
    )
    tpr_5 = (
        max(tpr for fpr, tpr in points if fpr <= 0.05)
        if resolution <= 0.05
        else None
    )
    eligible = [fpr for fpr, tpr in points if tpr >= 0.95]
    fpr_95 = min(eligible) if eligible else 1.0
    return tpr_zero, tpr_1, tpr_5, fpr_95


def _pair_gaps(scores: tuple[AttackScore, ...]) -> tuple[PairAttackGap, ...]:
    by_pair: dict[str, list[AttackScore]] = defaultdict(list)
    for row in scores:
        by_pair[row.matched_pair_id].append(row)
    gaps = []
    for pair_id, pair_rows in sorted(by_pair.items()):
        members = [row for row in pair_rows if row.is_member]
        nonmembers = [row for row in pair_rows if not row.is_member]
        if len(members) != 1 or len(nonmembers) != 1:
            raise AttackError(f"pair {pair_id!r} must contain one member and one nonmember")
        member, nonmember = members[0], nonmembers[0]
        identity = (
            "study_id",
            "model_run_id",
            "checkpoint_id",
            "assignment_id",
            "assignment_replicate",
            "attack_name",
            "stratum_id",
            "treatment_cell_id",
        )
        if any(getattr(member, name) != getattr(nonmember, name) for name in identity):
            raise AttackError(f"pair {pair_id!r} has mismatched experimental metadata")
        gaps.append(
            PairAttackGap(
                attack_name=member.attack_name,
                study_id=member.study_id,
                model_run_id=member.model_run_id,
                checkpoint_id=member.checkpoint_id,
                assignment_id=member.assignment_id,
                assignment_replicate=member.assignment_replicate,
                matched_pair_id=pair_id,
                stratum_id=member.stratum_id,
                treatment_cell_id=member.treatment_cell_id,
                member_item_id=member.item_id,
                nonmember_item_id=nonmember.item_id,
                member_score=member.score,
                nonmember_score=nonmember.score,
                gap=member.score - nonmember.score,
            )
        )
    return tuple(gaps)


def evaluate_attack(
    inputs: Iterable[AttackInput],
    *,
    attack_name: str,
    reference_inputs: Iterable[AttackInput] | None = None,
) -> AttackEvaluation:
    rows = tuple(inputs)
    if not rows:
        raise AttackError("attack inputs are empty")
    reference_by_item = (
        {} if reference_inputs is None else {row.item_id: row for row in reference_inputs}
    )
    scalar = {
        "loss": lambda row: row.mean_target_log_probability,
        "zlib": lambda row: row.mean_target_log_probability / row.zlib_bytes,
        "min_k_10": lambda row: row.min_k_10_mean_log_probability,
        "min_k_20": lambda row: row.min_k_20_mean_log_probability,
        "min_k_plus_plus_10": lambda row: row.min_k_plus_plus_10,
        "min_k_plus_plus_20": lambda row: row.min_k_plus_plus_20,
    }
    if attack_name in {"finetuning_delta", "reference_delta"}:
        if not reference_by_item or set(reference_by_item) != {row.item_id for row in rows}:
            raise AttackError(
                "finetuning_delta requires the same items at a base checkpoint"
            )

        def score_value(row: AttackInput) -> float:
            return (
                row.mean_target_log_probability
                - reference_by_item[row.item_id].mean_target_log_probability
            )

    elif attack_name in scalar:
        score_value = scalar[attack_name]
    else:
        raise AttackError(f"unknown attack: {attack_name!r}")

    attack_scores = tuple(
        AttackScore(
            schema_version=ATTACK_SCORE_SCHEMA_VERSION,
            study_id=row.study_id,
            model_run_id=row.model_run_id,
            checkpoint_id=row.checkpoint_id,
            assignment_id=row.assignment_id,
            assignment_replicate=row.assignment_replicate,
            attack_name=attack_name,
            item_id=row.item_id,
            matched_pair_id=row.matched_pair_id,
            stratum_id=row.stratum_id,
            treatment_cell_id=row.treatment_cell_id,
            is_member=row.is_member,
            score=float(score_value(row)),
        )
        for row in rows
    )
    metadata = {
        (row.study_id, row.model_run_id, row.checkpoint_id) for row in attack_scores
    }
    if len(metadata) != 1:
        raise AttackError("one evaluation must contain one study, model run, and checkpoint")
    if any(not math.isfinite(row.score) for row in attack_scores):
        raise AttackError("attack scores must be finite")
    tpr_zero, tpr_1, tpr_5, fpr_95 = _operating_points(attack_scores)
    study_id, model_run_id, checkpoint_id = next(iter(metadata))
    return AttackEvaluation(
        schema_version=ATTACK_EVALUATION_SCHEMA_VERSION,
        study_id=study_id,
        model_run_id=model_run_id,
        checkpoint_id=checkpoint_id,
        attack_name=attack_name,
        member_count=sum(row.is_member for row in attack_scores),
        nonmember_count=sum(not row.is_member for row in attack_scores),
        roc_auc=_roc_auc(attack_scores),
        empirical_fpr_resolution=1.0 / sum(not row.is_member for row in attack_scores),
        tpr_at_zero_empirical_fpr=tpr_zero,
        tpr_at_fpr_1_percent=tpr_1,
        tpr_at_fpr_5_percent=tpr_5,
        fpr_at_tpr_95_percent=fpr_95,
        item_scores=attack_scores,
        pair_gaps=_pair_gaps(attack_scores),
    )


def evaluate_attack_ladder(
    inputs: Iterable[AttackInput],
    *,
    reference_inputs: Iterable[AttackInput] | None = None,
) -> tuple[AttackEvaluation, ...]:
    rows = tuple(inputs)
    reference_rows = None if reference_inputs is None else tuple(reference_inputs)
    names = [
        "loss",
        "zlib",
        "min_k_10",
        "min_k_20",
        "min_k_plus_plus_10",
        "min_k_plus_plus_20",
    ]
    if reference_rows is not None:
        names.append("finetuning_delta")
    return tuple(
        evaluate_attack(
            rows,
            attack_name=name,
            reference_inputs=reference_rows,
        )
        for name in names
    )


def pair_gaps_to_endpoints(
    evaluation: AttackEvaluation,
) -> tuple[EndpointRecord, ...]:
    return tuple(
        EndpointRecord(
            schema_version=ENDPOINT_SCHEMA_VERSION,
            study_id=gap.study_id,
            model_run_id=gap.model_run_id,
            assignment_id=gap.assignment_id,
            assignment_replicate=gap.assignment_replicate,
            checkpoint_id=gap.checkpoint_id,
            stratum_id=gap.stratum_id,
            treatment_cell_id=gap.treatment_cell_id,
            metric_name=f"attack_{gap.attack_name}_pair_gap",
            observation_id=gap.matched_pair_id,
            value=gap.gap,
        )
        for gap in evaluation.pair_gaps
    )
