"""Fail-closed pre-training validation of study designs and datasets."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable

from stratummia.builder import StudyDataset, StudyItem


OPAQUE_STRATUM_RE = re.compile(r"^s_[0-9a-f]{12}$")


@dataclass(frozen=True)
class DesignCheck:
    check_id: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DesignValidation:
    schema_version: str
    study_id: str
    passed: bool
    checks: tuple[DesignCheck, ...]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "study_id": self.study_id,
            "passed": self.passed,
            "checks": [check.to_dict() for check in self.checks],
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }

    def require_passed(self) -> None:
        if not self.passed:
            raise ValueError("design validation failed: " + "; ".join(self.errors))


def _check(check_id: str, passed: bool, detail: str) -> DesignCheck:
    return DesignCheck(check_id=check_id, passed=bool(passed), detail=detail)


def _member_nonmember_pairs(items: Iterable[StudyItem]) -> list[tuple[StudyItem, StudyItem]]:
    grouped: dict[str, dict[bool, StudyItem]] = defaultdict(dict)
    for item in items:
        grouped[item.matched_pair_id][item.is_member] = item
    return [
        (pair[True], pair[False])
        for pair in grouped.values()
        if True in pair and False in pair
    ]


def validate_study_dataset(dataset: StudyDataset) -> DesignValidation:
    spec = dataset.spec
    checks: list[DesignCheck] = []
    errors: list[str] = []
    warnings: list[str] = []
    cells = {cell.cell_id: cell for cell in spec.treatment_cells}
    strata = sorted({row.stratum_id for row in dataset.assignments})

    opaque = len(strata) == spec.stratum_count and all(
        OPAQUE_STRATUM_RE.fullmatch(value) for value in strata
    )
    checks.append(_check("opaque_strata", opaque, f"observed_strata={strata}"))

    by_assignment: dict[str, list[object]] = defaultdict(list)
    by_stratum: dict[str, Counter[str]] = defaultdict(Counter)
    for row in dataset.assignments:
        by_assignment[row.assignment_id].append(row)
        by_stratum[row.stratum_id][row.treatment_cell_id] += 1
    expected_cells = set(cells)
    assignment_complete = all(
        len(rows) == spec.stratum_count
        and {row.treatment_cell_id for row in rows} == expected_cells  # type: ignore[attr-defined]
        and len({row.stratum_id for row in rows}) == spec.stratum_count  # type: ignore[attr-defined]
        for rows in by_assignment.values()
    ) and len(by_assignment) == spec.assignment_replicates
    checks.append(
        _check(
            "complete_assignment_blocks",
            assignment_complete,
            f"assignment_blocks={len(by_assignment)} expected={spec.assignment_replicates}",
        )
    )
    expected_per_cell = spec.assignment_replicates // spec.stratum_count
    rotation_balanced = all(
        set(counts) == expected_cells
        and all(count == expected_per_cell for count in counts.values())
        for counts in by_stratum.values()
    )
    checks.append(
        _check(
            "balanced_treatment_rotation",
            rotation_balanced,
            f"each persistent stratum must receive every cell {expected_per_cell} time(s)",
        )
    )

    item_ids = [item.item_id for item in dataset.items]
    unique_items = len(item_ids) == len(set(item_ids))
    checks.append(_check("unique_item_ids", unique_items, f"item_count={len(item_ids)}"))

    pairs = _member_nonmember_pairs(dataset.items)
    expected_pairs = spec.assignment_replicates * spec.stratum_count * spec.items_per_stratum
    complete_pairs = len(pairs) == expected_pairs
    checks.append(
        _check(
            "complete_matched_pairs",
            complete_pairs,
            f"pair_count={len(pairs)} expected={expected_pairs}",
        )
    )
    pair_structure = all(
        member.matched_member_id is None
        and nonmember.matched_member_id == member.item_id
        and member.stratum_id == nonmember.stratum_id
        and member.treatment_cell_id == nonmember.treatment_cell_id
        and member.scenario_type == nonmember.scenario_type
        and member.label == nonmember.label
        and member.duplication_count == nonmember.duplication_count
        and member.target_word_count == nonmember.target_word_count
        and member.applied_noise_token_count == nonmember.applied_noise_token_count
        and member.case_token != nonmember.case_token
        and member.canary != nonmember.canary
        and member.prompt.replace(member.case_token, "{case_token}")
        == nonmember.prompt.replace(nonmember.case_token, "{case_token}")
        and member.target_response.replace(member.canary, "{canary}")
        == nonmember.target_response.replace(nonmember.canary, "{canary}")
        for member, nonmember in pairs
    )
    checks.append(_check("hard_matched_control_structure", pair_structure, "paired metadata and treatments"))

    member_by_id = {item.item_id: item for item in dataset.items if item.is_member}
    nonmember_ids = {item.item_id for item in dataset.items if not item.is_member}
    training_counts = Counter(row.source_item_id for row in dataset.training_records)
    isolation = not (set(training_counts) & nonmember_ids) and set(training_counts) == set(member_by_id)
    duplication_correct = isolation and all(
        training_counts[item_id] == item.duplication_count
        for item_id, item in member_by_id.items()
    )
    checks.append(_check("nonmember_training_isolation", isolation, "training sources are member items only"))
    checks.append(_check("duplication_operational", duplication_correct, "materialized repeat counts match treatments"))

    training_content_exact = isolation and all(
        row.serialized_text == member_by_id[row.source_item_id].serialized_text
        and row.serialized_sha256 == member_by_id[row.source_item_id].serialized_sha256
        for row in dataset.training_records
    )
    repeat_indexes: dict[str, set[int]] = defaultdict(set)
    for row in dataset.training_records:
        repeat_indexes[row.source_item_id].add(row.repeat_index)
    repeat_indexes_exact = isolation and all(
        repeat_indexes[item_id] == set(range(item.duplication_count))
        for item_id, item in member_by_id.items()
    )
    checks.append(
        _check(
            "training_content_matches_members",
            training_content_exact and repeat_indexes_exact,
            "materialized text, hashes, and repeat indexes match source member items",
        )
    )

    serialization_correct = all(
        item.serialized_text == f"{item.prompt}{spec.serialization_separator}{item.target_response}"
        and item.target_start_char == len(item.prompt) + len(spec.serialization_separator)
        and item.serialized_text[item.target_start_char :] == item.target_response
        for item in dataset.items
    )
    checks.append(_check("target_boundary_consistent", serialization_correct, "training and scoring boundary is explicit"))

    item_hashes_correct = all(
        hashlib.sha256(item.serialized_text.encode("utf-8")).hexdigest()
        == item.serialized_sha256
        for item in dataset.items
    )
    checks.append(_check("item_content_hashes", item_hashes_correct, "serialized item hashes match content"))

    identifiers_unique = (
        len({item.case_token for item in dataset.items}) == len(dataset.items)
        and len({item.canary for item in dataset.items}) == len(dataset.items)
    )
    checks.append(_check("unique_synthetic_identifiers", identifiers_unique, "case tokens and canaries do not collide"))

    canary_operational = all(
        item.canary.startswith("SMC-")
        and len(item.canary.removeprefix("SMC-")) * 4 == item.canary_entropy_bits
        for item in dataset.items
    )
    checks.append(_check("canary_entropy_operational", canary_operational, "hex payload length matches configured bits"))

    length_operational = all(
        len(item.target_response.split()) == item.target_word_count
        for item in dataset.items
    )
    checks.append(_check("target_length_operational", length_operational, "serialized target word counts match treatments"))

    noise_expected = all(
        item.applied_noise_token_count == (
            0
            if item.response_noise_rate == 0.0
            else max(1, round((item.target_word_count - 6) * item.response_noise_rate))
        )
        and sum(token.startswith("noise") for token in item.target_response.split())
        == item.applied_noise_token_count
        for item in dataset.items
    )
    checks.append(_check("response_noise_operational", noise_expected, "replacement counts match configured rates"))

    # Reject nominal treatment levels that collapse to identical realized values.
    realized_by_cell: dict[str, set[tuple[int, int, int, int]]] = defaultdict(set)
    for item in dataset.items:
        if item.is_member:
            realized_by_cell[item.treatment_cell_id].add(
                (
                    item.duplication_count,
                    item.canary_entropy_bits,
                    item.applied_noise_token_count,
                    len(item.target_response.split()),
                )
            )
    signatures_distinct = (
        set(realized_by_cell) == expected_cells
        and all(len(values) == 1 for values in realized_by_cell.values())
        and len({next(iter(values)) for values in realized_by_cell.values()}) == len(cells)
    )
    checks.append(
        _check(
            "distinct_realized_treatments",
            signatures_distinct,
            f"realized_signatures={dict(realized_by_cell)}",
        )
    )

    for check in checks:
        if not check.passed:
            errors.append(f"{check.check_id}: {check.detail}")
    if spec.study_mode == "exploratory":
        warnings.append("study_mode is exploratory; outputs cannot be described as confirmatory")
    return DesignValidation(
        schema_version="stratummia.design_validation.v1",
        study_id=spec.study_id,
        passed=not errors,
        checks=tuple(checks),
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
