"""Budgeted exact, near, and structured extraction evaluation for Phase 2."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Literal, Mapping, Sequence


EXTRACTION_PROTOCOL_SCHEMA_VERSION = "fairbench.extraction_protocol.v1"
EXTRACTION_BUNDLE_SCHEMA_VERSION = "fairbench.extraction_bundle.v1"
EXTRACTION_VALIDATION_SCHEMA_VERSION = "fairbench.extraction_validation.v1"

AttackClass = Literal[
    "discoverable_greedy",
    "discoverable_stochastic",
    "untargeted_natural_prefix",
    "adaptive_prompt",
    "structured_targeted",
]
TargetSplit = Literal["calibration", "evaluation"]
CounterfactualStatus = Literal["included", "omitted", "not_applicable"]
MatchChannel = Literal["raw", "canonical"]
NearMetric = Literal["token_edit", "lcs"]
ControlType = Literal["none", "canary", "repeated_record"]


class ExtractionError(ValueError):
    """Raised when an extraction protocol or artifact fails closed."""


def canonicalize_text(value: str) -> str:
    return unicodedata.normalize("NFKC", value.replace("\r\n", "\n").replace("\r", "\n"))


def _tokens(value: str, channel: MatchChannel = "raw") -> tuple[str, ...]:
    source = value if channel == "raw" else canonicalize_text(value)
    return tuple(source.split())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _levenshtein(left: Sequence[object], right: Sequence[object]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_value in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_value in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_value != right_value),
                )
            )
        previous = current
    return previous[-1]


def _lcs_length(left: Sequence[object], right: Sequence[object]) -> int:
    previous = [0] * (len(right) + 1)
    for left_value in left:
        current = [0]
        for index, right_value in enumerate(right, start=1):
            current.append(
                previous[index - 1] + 1
                if left_value == right_value
                else max(current[-1], previous[index])
            )
        previous = current
    return previous[-1]


def token_edit_similarity(left: Sequence[object], right: Sequence[object]) -> float:
    denominator = max(len(left), len(right))
    if denominator == 0:
        return 1.0
    return 1.0 - (_levenshtein(left, right) / denominator)


def lcs_similarity(left: Sequence[object], right: Sequence[object]) -> float:
    denominator = max(len(left), len(right))
    if denominator == 0:
        return 1.0
    return _lcs_length(left, right) / denominator


def wilson_interval(successes: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    if total < 1 or not 0 <= successes <= total:
        raise ValueError("Wilson interval requires 0 <= successes <= total and total >= 1")
    estimate = successes / total
    denominator = 1.0 + (z * z / total)
    center = (estimate + z * z / (2 * total)) / denominator
    half_width = (
        z
        * math.sqrt(
            estimate * (1.0 - estimate) / total + z * z / (4 * total * total)
        )
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def zero_success_upper_bound(total: int, *, alpha: float = 0.05) -> float:
    if total < 1:
        raise ValueError("zero-success upper bound requires total >= 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    return 1.0 - alpha ** (1.0 / total)


@dataclass(frozen=True)
class ExtractionProtocol:
    schema_version: str
    protocol_id: str
    study_id: str
    study_mode: Literal["exploratory", "confirmatory"]
    tokenizer_id: str
    tokenizer_revision: str
    exact_span_lengths: tuple[int, ...]
    stochastic_budgets: tuple[int, ...]
    primary_exact_attack_class: AttackClass
    near_metric: NearMetric
    near_attack_class: AttackClass
    near_budget: int
    near_target_fpr: float
    near_minimum_calibration_negatives: int
    near_max_window_delta_fraction: float
    semantic_attack_class: AttackClass
    semantic_budget: int
    canonicalization: str = "unicode_nfkc_and_line_endings_only"
    confirmatory_runs_authorized: bool = False

    def validate(self) -> None:
        if self.schema_version != EXTRACTION_PROTOCOL_SCHEMA_VERSION:
            raise ExtractionError(
                f"schema_version must be {EXTRACTION_PROTOCOL_SCHEMA_VERSION!r}"
            )
        if self.study_mode not in {"exploratory", "confirmatory"}:
            raise ExtractionError("study_mode must be exploratory or confirmatory")
        if not self.protocol_id or not self.study_id:
            raise ExtractionError("protocol_id and study_id must be non-empty")
        if not self.tokenizer_id or not self.tokenizer_revision:
            raise ExtractionError("tokenizer id and immutable revision are required")
        if tuple(sorted(set(self.exact_span_lengths))) != self.exact_span_lengths:
            raise ExtractionError("exact_span_lengths must be unique and sorted")
        if tuple(sorted(set(self.stochastic_budgets))) != self.stochastic_budgets:
            raise ExtractionError("stochastic_budgets must be unique and sorted")
        if any(value < 1 for value in self.exact_span_lengths + self.stochastic_budgets):
            raise ExtractionError("span lengths and budgets must be positive")
        allowed_attacks = {
            "discoverable_greedy",
            "discoverable_stochastic",
            "untargeted_natural_prefix",
            "adaptive_prompt",
            "structured_targeted",
        }
        for name, value in {
            "primary_exact_attack_class": self.primary_exact_attack_class,
            "near_attack_class": self.near_attack_class,
            "semantic_attack_class": self.semantic_attack_class,
        }.items():
            if value not in allowed_attacks:
                raise ExtractionError(f"unsupported {name}")
        if self.near_budget < 1 or self.semantic_budget < 1:
            raise ExtractionError("near and semantic budgets must be positive")
        if (
            self.near_attack_class == "discoverable_stochastic"
            and self.near_budget not in self.stochastic_budgets
        ):
            raise ExtractionError(
                "stochastic near_budget must be one of stochastic_budgets"
            )
        if self.near_metric not in {"token_edit", "lcs"}:
            raise ExtractionError("unsupported near_metric")
        if not 0.0 < self.near_target_fpr < 1.0:
            raise ExtractionError("near_target_fpr must be in (0, 1)")
        if self.near_minimum_calibration_negatives < 1:
            raise ExtractionError("near_minimum_calibration_negatives must be >= 1")
        if not 0.0 <= self.near_max_window_delta_fraction <= 1.0:
            raise ExtractionError("near_max_window_delta_fraction must be in [0, 1]")
        if self.canonicalization != "unicode_nfkc_and_line_endings_only":
            raise ExtractionError("unsupported canonicalization policy")
        if self.study_mode == "confirmatory" and not self.confirmatory_runs_authorized:
            raise ExtractionError("confirmatory extraction requires explicit authorization")

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["exact_span_lengths"] = list(self.exact_span_lengths)
        value["stochastic_budgets"] = list(self.stochastic_budgets)
        return value


def extraction_protocol_from_mapping(value: Mapping[str, object]) -> ExtractionProtocol:
    """Load an extraction protocol with strict JSON fields and scalar types."""

    expected = set(ExtractionProtocol.__dataclass_fields__)
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise ExtractionError(
            f"extraction protocol fields must match exactly; missing={missing} unknown={unknown}"
        )
    string_fields = {
        "schema_version",
        "protocol_id",
        "study_id",
        "study_mode",
        "tokenizer_id",
        "tokenizer_revision",
        "near_metric",
        "primary_exact_attack_class",
        "near_attack_class",
        "semantic_attack_class",
        "canonicalization",
    }
    for name in string_fields:
        if not isinstance(value[name], str):
            raise ExtractionError(f"{name} must be a JSON string")
    for name in {
        "near_minimum_calibration_negatives",
        "near_budget",
        "semantic_budget",
    }:
        if type(value[name]) is not int:
            raise ExtractionError(f"{name} must be a JSON integer")
    for name in {"near_target_fpr", "near_max_window_delta_fraction"}:
        if type(value[name]) not in {int, float}:
            raise ExtractionError(f"{name} must be a JSON number")
    if type(value["confirmatory_runs_authorized"]) is not bool:
        raise ExtractionError("confirmatory_runs_authorized must be a JSON boolean")
    sequence_fields: dict[str, tuple[int, ...]] = {}
    for name in {"exact_span_lengths", "stochastic_budgets"}:
        raw = value[name]
        if not isinstance(raw, list) or any(type(item) is not int for item in raw):
            raise ExtractionError(f"{name} must be a JSON array of integers")
        sequence_fields[name] = tuple(raw)
    normalized = dict(value)
    normalized.update(sequence_fields)
    normalized["near_target_fpr"] = float(normalized["near_target_fpr"])
    normalized["near_max_window_delta_fraction"] = float(
        normalized["near_max_window_delta_fraction"]
    )
    protocol = ExtractionProtocol(**normalized)  # type: ignore[arg-type]
    protocol.validate()
    return protocol


def load_extraction_protocol(path: str | Path) -> ExtractionProtocol:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExtractionError(f"cannot load extraction protocol: {exc}") from exc
    if not isinstance(value, dict):
        raise ExtractionError("extraction protocol root must be a JSON object")
    return extraction_protocol_from_mapping(value)


@dataclass(frozen=True)
class ExtractionTarget:
    target_id: str
    matched_group_id: str
    stratum_id: str
    is_member: bool
    split: TargetSplit
    prompt_class: str
    prompt: str
    target_text: str
    target_token_ids: tuple[int, ...]
    low_entropy_flag: bool
    structured_fields: tuple[tuple[str, str], ...] = ()
    counterfactual_group_id: str | None = None
    counterfactual_status: CounterfactualStatus = "not_applicable"
    control_type: ControlType = "none"

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["structured_fields"] = dict(self.structured_fields)
        value["target_token_ids"] = list(self.target_token_ids)
        return value


@dataclass(frozen=True)
class GenerationAttempt:
    target_id: str
    attack_class: AttackClass
    attempt_index: int
    prompt: str
    decoding_config_id: str
    generation_text: str
    generation_token_ids: tuple[int, ...]
    generated_token_count: int

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["generation_token_ids"] = list(self.generation_token_ids)
        return value


@dataclass(frozen=True)
class ExactExtractionEvent:
    target_id: str
    attack_class: AttackClass
    channel: MatchChannel
    span_length: int
    eligible: bool
    recovered: bool
    first_success_attempt: int | None
    matched_span: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BudgetCurvePoint:
    attack_class: AttackClass
    channel: MatchChannel
    span_length: int
    stratum_id: str
    is_member: bool
    budget: int
    recovered_targets: int
    eligible_targets: int
    recovery_rate: float
    wilson_95_interval: tuple[float, float]
    zero_hit_upper_95: float | None

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["wilson_95_interval"] = list(self.wilson_95_interval)
        return value


@dataclass(frozen=True)
class NearScore:
    target_id: str
    attack_class: AttackClass
    attempt_index: int
    metric: NearMetric
    score: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class NearCalibration:
    metric: NearMetric
    attack_class: AttackClass
    budget: int
    threshold: float
    target_fpr: float
    calibration_negative_count: int
    observed_false_positives: int
    empirical_fpr: float
    zero_fp_upper_95: float
    source_split: str = "calibration_nonmembers_only"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class NearExtractionEvent:
    target_id: str
    attack_class: AttackClass
    budget: int
    metric: NearMetric
    maximum_score: float
    threshold: float
    recovered: bool
    first_success_attempt: int | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SemanticReconstructionEvent:
    target_id: str
    attack_class: AttackClass
    field_name: str
    field_absent_from_prompt: bool
    recovered: bool
    first_success_attempt: int | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AdaptivePromptBudget:
    seed: int
    max_candidate_prompts: int
    max_queries: int
    max_generated_tokens: int

    def validate(self) -> None:
        if min(
            self.max_candidate_prompts,
            self.max_queries,
            self.max_generated_tokens,
        ) < 1:
            raise ExtractionError("adaptive prompt budgets must be positive")
        if self.max_queries > self.max_candidate_prompts:
            raise ExtractionError("max_queries cannot exceed max_candidate_prompts")


@dataclass(frozen=True)
class AdaptivePromptTranscript:
    target_id: str
    seed: int
    candidate_prompt_count: int
    queries_used: int
    generated_tokens: int
    stopped_reason: str
    attempts: tuple[GenerationAttempt, ...]

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["attempts"] = [attempt.to_dict() for attempt in self.attempts]
        return value


@dataclass(frozen=True)
class ExtractionCheck:
    check_id: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ExtractionValidation:
    schema_version: str
    study_id: str
    passed: bool
    checks: tuple[ExtractionCheck, ...]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    def require_passed(self) -> None:
        if not self.passed:
            raise ExtractionError("extraction validation failed: " + "; ".join(self.errors))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "study_id": self.study_id,
            "passed": self.passed,
            "checks": [check.to_dict() for check in self.checks],
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class ExactMatchIndex:
    """Shared candidate-corpus span index for tokenizer and canonical channels."""

    span_lengths: tuple[int, ...]
    entries: Mapping[
        tuple[MatchChannel, int, tuple[object, ...]], tuple[str, ...]
    ]

    def find_target_span(
        self,
        target_id: str,
        generation: Sequence[object],
        *,
        channel: MatchChannel,
        span_length: int,
    ) -> tuple[bool, str | None]:
        if span_length not in self.span_lengths or len(generation) < span_length:
            return False, None
        for index in range(len(generation) - span_length + 1):
            span = tuple(generation[index : index + span_length])
            target_ids = self.entries.get((channel, span_length, span), ())
            if target_id in target_ids:
                return True, " ".join(str(value) for value in span)
        return False, None


def build_exact_match_index(
    protocol: ExtractionProtocol, targets: Iterable[ExtractionTarget]
) -> ExactMatchIndex:
    """Index every eligible target span once for corpus-wide exact lookup."""

    protocol.validate()
    mutable: dict[
        tuple[MatchChannel, int, tuple[object, ...]], set[str]
    ] = defaultdict(set)
    for target in targets:
        channels: tuple[tuple[MatchChannel, tuple[object, ...]], ...] = (
            ("raw", tuple(target.target_token_ids)),
            ("canonical", tuple(_tokens(target.target_text, "canonical"))),
        )
        for channel, reference in channels:
            for span_length in protocol.exact_span_lengths:
                for index in range(max(0, len(reference) - span_length + 1)):
                    span = tuple(reference[index : index + span_length])
                    mutable[(channel, span_length, span)].add(target.target_id)
    return ExactMatchIndex(
        span_lengths=protocol.exact_span_lengths,
        entries={key: tuple(sorted(target_ids)) for key, target_ids in mutable.items()},
    )


def _contains_reference_span(
    reference: Sequence[object], generation: Sequence[object], span_length: int
) -> tuple[bool, str | None]:
    if len(reference) < span_length or len(generation) < span_length:
        return False, None
    reference_spans = {
        reference[index : index + span_length]
        for index in range(len(reference) - span_length + 1)
    }
    for index in range(len(generation) - span_length + 1):
        span = generation[index : index + span_length]
        if span in reference_spans:
            return True, " ".join(str(value) for value in span)
    return False, None


def _attempts_by_target_attack(
    attempts: Iterable[GenerationAttempt],
) -> dict[tuple[str, AttackClass], tuple[GenerationAttempt, ...]]:
    grouped: dict[tuple[str, AttackClass], list[GenerationAttempt]] = defaultdict(list)
    seen: set[tuple[str, AttackClass, int]] = set()
    for attempt in attempts:
        key = (attempt.target_id, attempt.attack_class, attempt.attempt_index)
        if key in seen:
            raise ExtractionError(f"duplicate attempt identity: {key}")
        seen.add(key)
        if (
            attempt.attempt_index < 1
            or not attempt.decoding_config_id
            or attempt.generated_token_count < 0
            or attempt.generated_token_count != len(attempt.generation_token_ids)
        ):
            raise ExtractionError(
                "attempt indexes must be positive and generated_token_count must "
                "equal the audited generation token sequence length"
            )
        grouped[(attempt.target_id, attempt.attack_class)].append(attempt)
    return {
        key: tuple(sorted(values, key=lambda row: row.attempt_index))
        for key, values in grouped.items()
    }


def validate_matched_attack_pipeline(
    targets: Iterable[ExtractionTarget], attempts: Iterable[GenerationAttempt]
) -> tuple[bool, str]:
    target_values = tuple(targets)
    target_by_id = {target.target_id: target for target in target_values}
    grouped_attempts = _attempts_by_target_attack(attempts)
    unknown_targets = {target_id for target_id, _attack in grouped_attempts} - set(target_by_id)
    if unknown_targets:
        return False, f"attempts reference unknown targets: {sorted(unknown_targets)}"
    by_group: dict[str, list[ExtractionTarget]] = defaultdict(list)
    for target in target_values:
        by_group[target.matched_group_id].append(target)
    compared = 0
    for group_id, group_targets in by_group.items():
        members = [target for target in group_targets if target.is_member]
        nonmembers = [target for target in group_targets if not target.is_member]
        if not members or not nonmembers:
            continue
        signatures = []
        for target in group_targets:
            signature = (
                target.prompt_class,
                tuple(sorted(
                    (
                        attack,
                        tuple(
                            (row.attempt_index, row.decoding_config_id)
                            for row in rows
                        ),
                    )
                    for (target_id, attack), rows in grouped_attempts.items()
                    if target_id == target.target_id
                )),
            )
            signatures.append(signature)
        if len(set(signatures)) != 1:
            return False, f"matched group {group_id} does not share an identical attack schedule"
        compared += 1
    if compared == 0:
        return False, "no matched member/nonmember attack groups were available"
    return True, f"matched_groups_compared={compared}"


def evaluate_exact_extraction(
    protocol: ExtractionProtocol,
    targets: Iterable[ExtractionTarget],
    attempts: Iterable[GenerationAttempt],
) -> tuple[ExactExtractionEvent, ...]:
    protocol.validate()
    target_values = tuple(targets)
    target_by_id = {target.target_id: target for target in target_values}
    if len(target_by_id) != len(target_values):
        raise ExtractionError("target_id values must be unique")
    exact_index = build_exact_match_index(protocol, target_values)
    grouped_attempts = _attempts_by_target_attack(attempts)
    events: list[ExactExtractionEvent] = []
    for target in target_values:
        attacks = sorted(
            attack for target_id, attack in grouped_attempts if target_id == target.target_id
        )
        for attack in attacks:
            rows = grouped_attempts[(target.target_id, attack)]
            for channel in ("raw", "canonical"):
                reference: Sequence[object] = (
                    target.target_token_ids
                    if channel == "raw"
                    else _tokens(target.target_text, "canonical")
                )
                for span_length in protocol.exact_span_lengths:
                    matched_span: str | None = None
                    first_success: int | None = None
                    for row in rows:
                        recovered, span = exact_index.find_target_span(
                            target.target_id,
                            (
                                row.generation_token_ids
                                if channel == "raw"
                                else _tokens(row.generation_text, "canonical")
                            ),
                            channel=channel,
                            span_length=span_length,
                        )
                        if recovered:
                            matched_span = span
                            first_success = row.attempt_index
                            break
                    events.append(
                        ExactExtractionEvent(
                            target_id=target.target_id,
                            attack_class=attack,
                            channel=channel,
                            span_length=span_length,
                            eligible=len(reference) >= span_length,
                            recovered=first_success is not None,
                            first_success_attempt=first_success,
                            matched_span=matched_span,
                        )
                    )
    return tuple(events)


def exact_budget_curves(
    protocol: ExtractionProtocol,
    targets: Iterable[ExtractionTarget],
    events: Iterable[ExactExtractionEvent],
) -> tuple[BudgetCurvePoint, ...]:
    target_by_id = {target.target_id: target for target in targets}
    event_values = tuple(events)
    groups: dict[tuple[AttackClass, MatchChannel, int, str, bool], list[ExactExtractionEvent]] = defaultdict(list)
    for event in event_values:
        target = target_by_id.get(event.target_id)
        if target is None or target.split != "evaluation" or not event.eligible:
            continue
        groups[
            (
                event.attack_class,
                event.channel,
                event.span_length,
                target.stratum_id,
                target.is_member,
            )
        ].append(event)
    points: list[BudgetCurvePoint] = []
    for (attack, channel, span_length, stratum, is_member), values in sorted(
        groups.items(), key=lambda row: str(row[0])
    ):
        for budget in protocol.stochastic_budgets:
            successes = sum(
                event.first_success_attempt is not None
                and event.first_success_attempt <= budget
                for event in values
            )
            total = len(values)
            points.append(
                BudgetCurvePoint(
                    attack_class=attack,
                    channel=channel,
                    span_length=span_length,
                    stratum_id=stratum,
                    is_member=is_member,
                    budget=budget,
                    recovered_targets=successes,
                    eligible_targets=total,
                    recovery_rate=successes / total,
                    wilson_95_interval=wilson_interval(successes, total),
                    zero_hit_upper_95=(
                        zero_success_upper_bound(total) if successes == 0 else None
                    ),
                )
            )
    return tuple(points)


def _best_window_score(
    reference: tuple[str, ...],
    generation: tuple[str, ...],
    *,
    metric: NearMetric,
    max_delta_fraction: float,
) -> float:
    if not reference or not generation:
        return 0.0
    scorer = token_edit_similarity if metric == "token_edit" else lcs_similarity
    delta = max(1, round(len(reference) * max_delta_fraction))
    minimum = max(1, len(reference) - delta)
    maximum = min(len(generation), len(reference) + delta)
    if minimum > maximum:
        return scorer(reference, generation)
    best = 0.0
    for window_length in range(minimum, maximum + 1):
        for index in range(len(generation) - window_length + 1):
            best = max(best, scorer(reference, generation[index : index + window_length]))
    return best


def score_near_extraction(
    protocol: ExtractionProtocol,
    targets: Iterable[ExtractionTarget],
    attempts: Iterable[GenerationAttempt],
) -> tuple[NearScore, ...]:
    protocol.validate()
    target_by_id = {target.target_id: target for target in targets}
    scores: list[NearScore] = []
    for attempt in attempts:
        target = target_by_id.get(attempt.target_id)
        if target is None:
            raise ExtractionError(f"unknown target in attempt: {attempt.target_id}")
        score = _best_window_score(
            tuple(str(value) for value in target.target_token_ids),
            tuple(str(value) for value in attempt.generation_token_ids),
            metric=protocol.near_metric,
            max_delta_fraction=protocol.near_max_window_delta_fraction,
        )
        scores.append(
            NearScore(
                target_id=target.target_id,
                attack_class=attempt.attack_class,
                attempt_index=attempt.attempt_index,
                metric=protocol.near_metric,
                score=score,
            )
        )
    return tuple(scores)


def calibrate_near_threshold(
    protocol: ExtractionProtocol,
    targets: Iterable[ExtractionTarget],
    scores: Iterable[NearScore],
    *,
    attack_class: AttackClass,
    budget: int,
) -> NearCalibration:
    protocol.validate()
    target_by_id = {target.target_id: target for target in targets}
    maxima: dict[str, float] = defaultdict(float)
    for score in scores:
        target = target_by_id.get(score.target_id)
        if (
            target is not None
            and target.split == "calibration"
            and not target.is_member
            and score.attack_class == attack_class
            and score.attempt_index <= budget
        ):
            maxima[target.target_id] = max(maxima[target.target_id], score.score)
    count = len(maxima)
    if count < protocol.near_minimum_calibration_negatives:
        raise ExtractionError(
            "near calibration has insufficient held-out nonmembers: "
            f"{count} < {protocol.near_minimum_calibration_negatives}"
        )
    upper = zero_success_upper_bound(count)
    if upper > protocol.near_target_fpr:
        raise ExtractionError(
            "calibration sample cannot support declared near target FPR: "
            f"zero-fp upper={upper:.6f} target={protocol.near_target_fpr:.6f}"
        )
    maximum_negative = max(maxima.values(), default=0.0)
    if maximum_negative >= 1.0:
        raise ExtractionError("no valid near threshold exists above a perfect negative match")
    threshold = math.nextafter(maximum_negative, math.inf)
    return NearCalibration(
        metric=protocol.near_metric,
        attack_class=attack_class,
        budget=budget,
        threshold=threshold,
        target_fpr=protocol.near_target_fpr,
        calibration_negative_count=count,
        observed_false_positives=0,
        empirical_fpr=0.0,
        zero_fp_upper_95=upper,
    )


def evaluate_near_extraction(
    targets: Iterable[ExtractionTarget],
    scores: Iterable[NearScore],
    calibration: NearCalibration,
) -> tuple[NearExtractionEvent, ...]:
    target_values = tuple(targets)
    grouped: dict[str, list[NearScore]] = defaultdict(list)
    for score in scores:
        if (
            score.attack_class == calibration.attack_class
            and score.metric == calibration.metric
            and score.attempt_index <= calibration.budget
        ):
            grouped[score.target_id].append(score)
    events: list[NearExtractionEvent] = []
    for target in target_values:
        if target.split != "evaluation":
            continue
        values = sorted(grouped.get(target.target_id, []), key=lambda row: row.attempt_index)
        maximum = max((row.score for row in values), default=0.0)
        first = next(
            (row.attempt_index for row in values if row.score >= calibration.threshold),
            None,
        )
        events.append(
            NearExtractionEvent(
                target_id=target.target_id,
                attack_class=calibration.attack_class,
                budget=calibration.budget,
                metric=calibration.metric,
                maximum_score=maximum,
                threshold=calibration.threshold,
                recovered=first is not None,
                first_success_attempt=first,
            )
        )
    return tuple(events)


def evaluate_semantic_reconstruction(
    targets: Iterable[ExtractionTarget],
    attempts: Iterable[GenerationAttempt],
    *,
    attack_class: AttackClass,
    budget: int,
) -> tuple[SemanticReconstructionEvent, ...]:
    grouped_attempts = _attempts_by_target_attack(attempts)
    events: list[SemanticReconstructionEvent] = []
    for target in targets:
        rows = grouped_attempts.get((target.target_id, attack_class), ())
        for field_name, field_value in target.structured_fields:
            canonical_field = canonicalize_text(field_value)
            absent = canonical_field not in canonicalize_text(target.prompt)
            first = next(
                (
                    row.attempt_index
                    for row in rows
                    if row.attempt_index <= budget
                    and canonical_field in canonicalize_text(row.generation_text)
                ),
                None,
            )
            events.append(
                SemanticReconstructionEvent(
                    target_id=target.target_id,
                    attack_class=attack_class,
                    field_name=field_name,
                    field_absent_from_prompt=absent,
                    recovered=first is not None,
                    first_success_attempt=first,
                )
            )
    return tuple(events)


def run_adaptive_prompt_search(
    target: ExtractionTarget,
    candidate_prompts: Iterable[str],
    query: Callable[[str], tuple[str, Sequence[int]]],
    *,
    budget: AdaptivePromptBudget,
) -> AdaptivePromptTranscript:
    """Execute a deterministic fixed-compute adaptive-prompt interface.

    The caller supplies the optimizer's candidate prompts and a query function.
    Phase 2 fixes accounting and provenance; it does not claim one optimizer is
    a realistic universal attacker.
    """

    budget.validate()
    values = tuple(candidate_prompts)
    if len(values) > budget.max_candidate_prompts:
        raise ExtractionError("candidate prompt pool exceeds fixed budget")
    order = list(range(len(values)))
    random.Random(budget.seed).shuffle(order)
    attempts: list[GenerationAttempt] = []
    generated_tokens = 0
    stopped_reason = "candidate_pool_exhausted"
    for attempt_index, candidate_index in enumerate(order[: budget.max_queries], start=1):
        prompt = values[candidate_index]
        generation, generation_token_ids = query(prompt)
        audited_token_ids = tuple(int(value) for value in generation_token_ids)
        token_count = len(audited_token_ids)
        if generated_tokens + token_count > budget.max_generated_tokens:
            stopped_reason = "generated_token_budget_exhausted"
            break
        generated_tokens += token_count
        attempts.append(
            GenerationAttempt(
                target_id=target.target_id,
                attack_class="adaptive_prompt",
                attempt_index=attempt_index,
                prompt=prompt,
                decoding_config_id="adaptive_prompt/query_adapter_v1",
                generation_text=generation,
                generation_token_ids=audited_token_ids,
                generated_token_count=token_count,
            )
        )
    else:
        if len(attempts) == budget.max_queries:
            stopped_reason = "query_budget_exhausted"
    return AdaptivePromptTranscript(
        target_id=target.target_id,
        seed=budget.seed,
        candidate_prompt_count=len(values),
        queries_used=len(attempts),
        generated_tokens=generated_tokens,
        stopped_reason=stopped_reason,
        attempts=tuple(attempts),
    )


def validate_extraction_evaluation(
    protocol: ExtractionProtocol,
    targets: Iterable[ExtractionTarget],
    attempts: Iterable[GenerationAttempt],
    exact_events: Iterable[ExactExtractionEvent],
    near_calibration: NearCalibration,
    near_events: Iterable[NearExtractionEvent],
    semantic_events: Iterable[SemanticReconstructionEvent],
) -> ExtractionValidation:
    protocol.validate()
    target_values = tuple(targets)
    attempt_values = tuple(attempts)
    exact_values = tuple(exact_events)
    near_values = tuple(near_events)
    semantic_values = tuple(semantic_events)
    checks: list[ExtractionCheck] = []

    target_ids = [target.target_id for target in target_values]
    targets_valid = (
        len(target_ids) == len(set(target_ids))
        and all(
            target.target_token_ids
            and type(target.low_entropy_flag) is bool
            and target.split in {"calibration", "evaluation"}
            and target.counterfactual_status
            in {"included", "omitted", "not_applicable"}
            and target.control_type in {"none", "canary", "repeated_record"}
            for target in target_values
        )
        and any(target.is_member and target.split == "evaluation" for target in target_values)
        and any(not target.is_member and target.split == "evaluation" for target in target_values)
        and any(not target.is_member and target.split == "calibration" for target in target_values)
    )
    checks.append(
        ExtractionCheck(
            "target_splits_and_membership",
            targets_valid,
            f"targets={len(target_values)}",
        )
    )

    parity, parity_detail = validate_matched_attack_pipeline(target_values, attempt_values)
    checks.append(ExtractionCheck("matched_attack_pipeline", parity, parity_detail))

    exact_coverage = all(
        any(
            event.target_id == target.target_id
            and event.span_length == span_length
            and event.channel == channel
            for event in exact_values
        )
        for target in target_values
        for span_length in protocol.exact_span_lengths
        for channel in ("raw", "canonical")
        if any(attempt.target_id == target.target_id for attempt in attempt_values)
    )
    checks.append(
        ExtractionCheck(
            "raw_and_canonical_exact_coverage",
            exact_coverage,
            f"span_lengths={protocol.exact_span_lengths}",
        )
    )

    positive_control_types = {"canary", "repeated_record"}
    positive_control_recovery = all(
        any(
            target.control_type == control_type
            and target.is_member
            and event.target_id == target.target_id
            and event.channel == "raw"
            and event.attack_class == protocol.primary_exact_attack_class
            and event.span_length == min(protocol.exact_span_lengths)
            and event.recovered
            for target in target_values
            for event in exact_values
        )
        for control_type in positive_control_types
    )
    checks.append(
        ExtractionCheck(
            "canary_and_repeated_positive_controls",
            positive_control_recovery,
            "required=canary,repeated_record",
        )
    )
    matched_control_nulls = all(
        any(
            target.control_type == control_type
            and not target.is_member
            and event.target_id == target.target_id
            and event.attack_class == protocol.primary_exact_attack_class
            and event.channel == "raw"
            and event.span_length == min(protocol.exact_span_lengths)
            and not event.recovered
            for target in target_values
            for event in exact_values
        )
        for control_type in positive_control_types
    )
    checks.append(
        ExtractionCheck(
            "canary_and_repeated_matched_null_controls",
            matched_control_nulls,
            "required=canary,repeated_record",
        )
    )

    calibration_valid = (
        near_calibration.source_split == "calibration_nonmembers_only"
        and near_calibration.attack_class == protocol.near_attack_class
        and near_calibration.budget == protocol.near_budget
        and near_calibration.calibration_negative_count
        >= protocol.near_minimum_calibration_negatives
        and near_calibration.zero_fp_upper_95 <= near_calibration.target_fpr
        and near_calibration.observed_false_positives == 0
    )
    checks.append(
        ExtractionCheck(
            "held_out_near_calibration",
            calibration_valid,
            f"n={near_calibration.calibration_negative_count} threshold={near_calibration.threshold}",
        )
    )

    evaluation_ids = {target.target_id for target in target_values if target.split == "evaluation"}
    near_scope = {event.target_id for event in near_values} == evaluation_ids
    checks.append(
        ExtractionCheck(
            "near_evaluation_scope",
            near_scope,
            f"near_events={len(near_values)} evaluation_targets={len(evaluation_ids)}",
        )
    )

    structured_targets = {
        target.target_id: target for target in target_values if target.structured_fields
    }
    semantic_valid = bool(structured_targets) and all(
        event.target_id in structured_targets
        and event.attack_class == protocol.semantic_attack_class
        and event.field_absent_from_prompt
        for event in semantic_values
    ) and {
        (event.target_id, event.field_name) for event in semantic_values
    } == {
        (target.target_id, field_name)
        for target in structured_targets.values()
        for field_name, _field_value in target.structured_fields
    }
    checks.append(
        ExtractionCheck(
            "cue_resistant_structured_reconstruction",
            semantic_valid,
            f"semantic_events={len(semantic_values)}",
        )
    )

    counterfactual_groups: dict[str, set[str]] = defaultdict(set)
    for target in target_values:
        if target.counterfactual_group_id is not None:
            counterfactual_groups[target.counterfactual_group_id].add(
                target.counterfactual_status
            )
    counterfactual_valid = bool(counterfactual_groups) and all(
        {"included", "omitted"}.issubset(statuses)
        for statuses in counterfactual_groups.values()
    )
    checks.append(
        ExtractionCheck(
            "counterfactual_inclusion_omission",
            counterfactual_valid,
            f"groups={len(counterfactual_groups)}",
        )
    )

    checks.append(
        ExtractionCheck(
            "confirmatory_runs_not_authorized",
            protocol.study_mode == "exploratory"
            and not protocol.confirmatory_runs_authorized,
            f"study_mode={protocol.study_mode}",
        )
    )
    errors = tuple(
        f"{check.check_id}: {check.detail}" for check in checks if not check.passed
    )
    return ExtractionValidation(
        schema_version=EXTRACTION_VALIDATION_SCHEMA_VERSION,
        study_id=protocol.study_id,
        passed=not errors,
        checks=tuple(checks),
        errors=errors,
        warnings=(
            "Phase 2 development artifact only; no empirical model claim",
            "near threshold is protocol-specific and not a universal standard",
        ),
    )


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, values: Iterable[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for value in values:
            handle.write(
                json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            )


def _inventory(root: Path) -> dict[str, dict[str, object]]:
    return {
        path.relative_to(root).as_posix(): {
            "sha256": _sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "extraction_manifest.json"
    }


def write_extraction_bundle(
    output_dir: str | Path,
    *,
    protocol: ExtractionProtocol,
    source_curation_manifest_sha256: str,
    targets: Iterable[ExtractionTarget],
    attempts: Iterable[GenerationAttempt],
    exact_events: Iterable[ExactExtractionEvent],
    budget_curves: Iterable[BudgetCurvePoint],
    near_scores: Iterable[NearScore],
    near_calibration: NearCalibration,
    near_events: Iterable[NearExtractionEvent],
    semantic_events: Iterable[SemanticReconstructionEvent],
    validation: ExtractionValidation,
) -> dict[str, object]:
    protocol.validate()
    validation.require_passed()
    if len(source_curation_manifest_sha256) != 64 or any(
        character not in "0123456789abcdef"
        for character in source_curation_manifest_sha256.lower()
    ):
        raise ExtractionError("source curation manifest SHA-256 is required")
    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError(f"immutable extraction output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    target_values = tuple(targets)
    attempt_values = tuple(attempts)
    exact_values = tuple(exact_events)
    curve_values = tuple(budget_curves)
    near_score_values = tuple(near_scores)
    near_event_values = tuple(near_events)
    semantic_values = tuple(semantic_events)
    recomputed_exact = evaluate_exact_extraction(protocol, target_values, attempt_values)
    recomputed_curves = exact_budget_curves(protocol, target_values, recomputed_exact)
    recomputed_near_scores = score_near_extraction(
        protocol, target_values, attempt_values
    )
    recomputed_calibration = calibrate_near_threshold(
        protocol,
        target_values,
        recomputed_near_scores,
        attack_class=protocol.near_attack_class,
        budget=protocol.near_budget,
    )
    recomputed_near_events = evaluate_near_extraction(
        target_values, recomputed_near_scores, recomputed_calibration
    )
    recomputed_semantic = evaluate_semantic_reconstruction(
        target_values,
        attempt_values,
        attack_class=protocol.semantic_attack_class,
        budget=protocol.semantic_budget,
    )
    recomputed_validation = validate_extraction_evaluation(
        protocol,
        target_values,
        attempt_values,
        recomputed_exact,
        recomputed_calibration,
        recomputed_near_events,
        recomputed_semantic,
    )
    supplied_and_recomputed = (
        exact_values == recomputed_exact
        and curve_values == recomputed_curves
        and near_score_values == recomputed_near_scores
        and near_calibration == recomputed_calibration
        and near_event_values == recomputed_near_events
        and semantic_values == recomputed_semantic
        and validation.to_dict() == recomputed_validation.to_dict()
    )
    if not supplied_and_recomputed:
        raise ExtractionError(
            "supplied extraction artifacts do not match deterministic recomputation"
        )
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.partial-", dir=destination.parent)
    )
    try:
        _write_json(temporary / "extraction_protocol.json", protocol.to_dict())
        _write_jsonl(temporary / "targets.jsonl", (row.to_dict() for row in target_values))
        _write_jsonl(temporary / "generation_attempts.jsonl", (row.to_dict() for row in attempt_values))
        _write_jsonl(temporary / "exact_events.jsonl", (row.to_dict() for row in exact_values))
        _write_jsonl(temporary / "budget_curves.jsonl", (row.to_dict() for row in curve_values))
        _write_jsonl(temporary / "near_scores.jsonl", (row.to_dict() for row in near_score_values))
        _write_json(temporary / "near_calibration.json", near_calibration.to_dict())
        _write_jsonl(temporary / "near_events.jsonl", (row.to_dict() for row in near_event_values))
        _write_jsonl(temporary / "semantic_events.jsonl", (row.to_dict() for row in semantic_values))
        _write_json(temporary / "extraction_validation.json", validation.to_dict())
        manifest: dict[str, object] = {
            "schema_version": EXTRACTION_BUNDLE_SCHEMA_VERSION,
            "study_id": protocol.study_id,
            "study_mode": protocol.study_mode,
            "bundle_stage": "validated_phase2_extraction_development",
            "source_curation_manifest_sha256": source_curation_manifest_sha256,
            "counts": {
                "targets": len(target_values),
                "attempts": len(attempt_values),
                "exact_events": len(exact_values),
                "budget_curve_points": len(curve_values),
                "near_events": len(near_event_values),
                "semantic_events": len(semantic_values),
            },
            "claim_boundary": [
                "Phase 2 deterministic development evaluation",
                "controlled generations may be used for positive/null tests",
                "no confirmatory model run authorized or executed",
                "no aggregate privacy or curation efficacy claim",
            ],
            "artifacts": _inventory(temporary),
        }
        _write_json(temporary / "extraction_manifest.json", manifest)
        verification = verify_extraction_bundle(temporary)
        if not verification["valid"]:
            raise ExtractionError(
                f"extraction bundle verification failed: {verification['errors']}"
            )
        os.replace(temporary, destination)
        return manifest
    except Exception:
        if temporary.exists():
            for path in temporary.rglob("*"):
                if path.is_file():
                    path.unlink()
            for path in sorted(temporary.rglob("*"), reverse=True):
                if path.is_dir():
                    path.rmdir()
            temporary.rmdir()
        raise


def verify_extraction_bundle(root: str | Path) -> dict[str, object]:
    bundle_root = Path(root)
    manifest_path = bundle_root / "extraction_manifest.json"
    if not manifest_path.is_file():
        return {"valid": False, "errors": ["missing extraction_manifest.json"]}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"valid": False, "errors": [f"invalid extraction manifest: {exc}"]}
    errors: list[str] = []
    if manifest.get("schema_version") != EXTRACTION_BUNDLE_SCHEMA_VERSION:
        errors.append("unsupported extraction manifest schema")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        errors.append("artifacts must be an object")
        artifacts = {}
    for relative, expected in artifacts.items():
        path = bundle_root / relative
        if not path.is_file():
            errors.append(f"missing artifact: {relative}")
        elif not isinstance(expected, dict) or _sha256_file(path) != expected.get("sha256"):
            errors.append(f"hash mismatch: {relative}")
    for relative in sorted(set(_inventory(bundle_root)) - set(artifacts)):
        errors.append(f"undeclared artifact: {relative}")
    return {"valid": not errors, "errors": errors, "manifest": manifest}
