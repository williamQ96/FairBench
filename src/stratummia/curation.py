"""First-class, fail-closed dataset-curation artifacts for FairBench Phase 2."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Literal, Mapping, Sequence


CURATION_SPEC_SCHEMA_VERSION = "fairbench.curation_spec.v1"
CURATION_BUNDLE_SCHEMA_VERSION = "fairbench.curation_bundle.v1"
CURATION_VALIDATION_SCHEMA_VERSION = "fairbench.curation_validation.v1"

CurationArm = Literal[
    "repeated",
    "deletion_only",
    "identifier_replacement",
    "unique_replacement",
]
StudyMode = Literal["exploratory", "confirmatory"]


class CurationError(ValueError):
    """Raised when a curation specification or artifact fails closed."""


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonicalize_text(value: str) -> str:
    """Apply the only canonicalization allowed by the Phase 2 exact channel."""

    return unicodedata.normalize("NFKC", value.replace("\r\n", "\n").replace("\r", "\n"))


def _tokens(value: str) -> tuple[str, ...]:
    return tuple(value.split())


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


def normalized_edit_similarity(
    left: Sequence[object], right: Sequence[object]
) -> float:
    denominator = max(len(left), len(right))
    if denominator == 0:
        return 1.0
    return 1.0 - (_levenshtein(left, right) / denominator)


def ngram_jaccard(left: str, right: str, *, n: int = 5) -> float:
    if n < 1:
        raise ValueError("n must be >= 1")

    def grams(value: str) -> set[tuple[str, ...]]:
        values = _tokens(canonicalize_text(value))
        if len(values) < n:
            return {values} if values else set()
        return {values[index : index + n] for index in range(len(values) - n + 1)}

    left_grams = grams(left)
    right_grams = grams(right)
    union = left_grams | right_grams
    return len(left_grams & right_grams) / len(union) if union else 1.0


def longest_contiguous_overlap_fraction(
    left: Sequence[object], right: Sequence[object]
) -> float:
    """Return longest common contiguous span divided by the shorter sequence."""

    if not left or not right:
        return 0.0
    previous = [0] * (len(right) + 1)
    best = 0
    for left_value in left:
        current = [0]
        for right_index, right_value in enumerate(right, start=1):
            value = previous[right_index - 1] + 1 if left_value == right_value else 0
            current.append(value)
            best = max(best, value)
        previous = current
    return best / min(len(left), len(right))


@dataclass(frozen=True)
class CurationSpec:
    schema_version: str
    study_id: str
    study_mode: StudyMode
    curation_arm: CurationArm
    current_model_run_id: str
    parent_dataset_id: str
    parent_dataset_sha256: str
    operator_name: str
    operator_version: str
    operator_seed: int
    tokenizer_id: str
    tokenizer_revision: str
    source_git_commit: str
    source_dirty: bool
    environment_lock_sha256: str
    expected_member_exposure: int
    expected_training_records: int
    expected_optimizer_updates: int
    expected_trained_tokens: int
    effective_batch_size: int
    lexical_ngram_size: int
    max_lexical_ngram_jaccard: float
    max_token_overlap_fraction: float
    max_normalized_edit_similarity: float
    embedding_model_id: str
    embedding_model_revision: str
    max_embedding_similarity: float
    confirmatory_runs_authorized: bool = False

    def validate(self) -> None:
        if self.schema_version != CURATION_SPEC_SCHEMA_VERSION:
            raise CurationError(
                f"schema_version must be {CURATION_SPEC_SCHEMA_VERSION!r}"
            )
        if self.study_mode not in {"exploratory", "confirmatory"}:
            raise CurationError("study_mode must be exploratory or confirmatory")
        if self.curation_arm not in {
            "repeated",
            "deletion_only",
            "identifier_replacement",
            "unique_replacement",
        }:
            raise CurationError("unsupported curation_arm")
        required_strings = {
            "study_id": self.study_id,
            "current_model_run_id": self.current_model_run_id,
            "parent_dataset_id": self.parent_dataset_id,
            "operator_name": self.operator_name,
            "operator_version": self.operator_version,
            "tokenizer_id": self.tokenizer_id,
            "tokenizer_revision": self.tokenizer_revision,
            "embedding_model_id": self.embedding_model_id,
            "embedding_model_revision": self.embedding_model_revision,
        }
        for name, value in required_strings.items():
            if not value.strip():
                raise CurationError(f"{name} must be non-empty")
        for name, value in {
            "parent_dataset_sha256": self.parent_dataset_sha256,
            "environment_lock_sha256": self.environment_lock_sha256,
        }.items():
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value.lower()):
                raise CurationError(f"{name} must be a 64-character SHA-256")
        if len(self.source_git_commit) < 7 or any(
            character not in "0123456789abcdef" for character in self.source_git_commit.lower()
        ):
            raise CurationError("source_git_commit must be a hexadecimal commit id")
        positive_integers = {
            "expected_member_exposure": self.expected_member_exposure,
            "expected_training_records": self.expected_training_records,
            "expected_optimizer_updates": self.expected_optimizer_updates,
            "expected_trained_tokens": self.expected_trained_tokens,
            "effective_batch_size": self.effective_batch_size,
            "lexical_ngram_size": self.lexical_ngram_size,
        }
        for name, value in positive_integers.items():
            if value < 1:
                raise CurationError(f"{name} must be >= 1")
        for name, value in {
            "max_lexical_ngram_jaccard": self.max_lexical_ngram_jaccard,
            "max_token_overlap_fraction": self.max_token_overlap_fraction,
            "max_normalized_edit_similarity": self.max_normalized_edit_similarity,
            "max_embedding_similarity": self.max_embedding_similarity,
        }.items():
            if not 0.0 <= value <= 1.0:
                raise CurationError(f"{name} must be in [0, 1]")
        if self.study_mode == "confirmatory" and not self.confirmatory_runs_authorized:
            raise CurationError("confirmatory study requires explicit run authorization")
        if self.study_mode == "confirmatory" and self.source_dirty:
            raise CurationError("confirmatory curation requires a clean source tree")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def curation_spec_from_mapping(value: Mapping[str, object]) -> CurationSpec:
    """Load a curation contract without permissive JSON type coercion."""

    expected = set(CurationSpec.__dataclass_fields__)
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise CurationError(
            f"curation spec fields must match exactly; missing={missing} unknown={unknown}"
        )
    string_fields = {
        "schema_version",
        "study_id",
        "study_mode",
        "curation_arm",
        "current_model_run_id",
        "parent_dataset_id",
        "parent_dataset_sha256",
        "operator_name",
        "operator_version",
        "tokenizer_id",
        "tokenizer_revision",
        "source_git_commit",
        "environment_lock_sha256",
        "embedding_model_id",
        "embedding_model_revision",
    }
    integer_fields = {
        "operator_seed",
        "expected_member_exposure",
        "expected_training_records",
        "expected_optimizer_updates",
        "expected_trained_tokens",
        "effective_batch_size",
        "lexical_ngram_size",
    }
    float_fields = {
        "max_lexical_ngram_jaccard",
        "max_token_overlap_fraction",
        "max_normalized_edit_similarity",
        "max_embedding_similarity",
    }
    for name in string_fields:
        if not isinstance(value[name], str):
            raise CurationError(f"{name} must be a JSON string")
    for name in integer_fields:
        if type(value[name]) is not int:
            raise CurationError(f"{name} must be a JSON integer")
    for name in float_fields:
        if type(value[name]) not in {int, float}:
            raise CurationError(f"{name} must be a JSON number")
    for name in {"source_dirty", "confirmatory_runs_authorized"}:
        if type(value[name]) is not bool:
            raise CurationError(f"{name} must be a JSON boolean")
    normalized = dict(value)
    for name in float_fields:
        normalized[name] = float(normalized[name])
    spec = CurationSpec(**normalized)  # type: ignore[arg-type]
    spec.validate()
    return spec


def load_curation_spec(path: str | Path) -> CurationSpec:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CurationError(f"cannot load curation spec: {exc}") from exc
    if not isinstance(value, dict):
        raise CurationError("curation spec root must be a JSON object")
    return curation_spec_from_mapping(value)


@dataclass(frozen=True)
class CandidateRecord:
    candidate_id: str
    matched_group_id: str
    construction_family: str
    source_domain: str
    rarity_bin: str
    cue_strength: str
    provenance_id: str
    serialized_text: str
    token_ids: tuple[int, ...]
    target_text: str
    target_start_token: int
    target_token_ids: tuple[int, ...]
    serialized_sha256: str

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["token_ids"] = list(self.token_ids)
        value["target_token_ids"] = list(self.target_token_ids)
        return value


@dataclass(frozen=True)
class MembershipAssignment:
    candidate_id: str
    model_run_id: str
    curation_arm: CurationArm
    is_member: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CuratedTrainingRecord:
    record_id: str
    provenance_id: str
    construction_family: str
    serialized_text: str
    token_ids: tuple[int, ...]
    serialized_sha256: str
    exposure_count: int
    disposition: Literal["retained", "introduced"]
    source_candidate_id: str | None = None
    replacement_for_candidate_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["token_ids"] = list(self.token_ids)
        return value


@dataclass(frozen=True)
class ReplacementEvidence:
    source_candidate_id: str
    replacement_record_id: str
    lexical_ngram_jaccard: float
    token_overlap_fraction: float
    normalized_edit_similarity: float
    embedding_similarity: float
    embedding_model_id: str
    embedding_model_revision: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class UtilityRecord:
    record_id: str
    provenance_id: str
    construction_family: str
    serialized_text: str
    token_ids: tuple[int, ...]
    serialized_sha256: str
    candidate_derived: bool

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["token_ids"] = list(self.token_ids)
        return value


@dataclass(frozen=True)
class CurationDataset:
    spec: CurationSpec
    candidates: tuple[CandidateRecord, ...]
    membership_assignments: tuple[MembershipAssignment, ...]
    training_records: tuple[CuratedTrainingRecord, ...]
    replacement_evidence: tuple[ReplacementEvidence, ...]
    utility_records: tuple[UtilityRecord, ...]


@dataclass(frozen=True)
class LoadedCurationBundle:
    root: Path
    manifest: Mapping[str, object]
    manifest_sha256: str
    dataset: CurationDataset
    validation: "CurationValidation"


@dataclass(frozen=True)
class CurationCheck:
    check_id: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CurationValidation:
    schema_version: str
    study_id: str
    passed: bool
    checks: tuple[CurationCheck, ...]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    realized_budget: Mapping[str, int]

    def require_passed(self) -> None:
        if not self.passed:
            raise CurationError("curation validation failed: " + "; ".join(self.errors))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "study_id": self.study_id,
            "passed": self.passed,
            "checks": [check.to_dict() for check in self.checks],
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "realized_budget": dict(self.realized_budget),
        }


def _check(check_id: str, passed: bool, detail: str) -> CurationCheck:
    return CurationCheck(check_id=check_id, passed=bool(passed), detail=detail)


def _record_hashes_valid(records: Iterable[object]) -> bool:
    return all(
        _sha256_text(record.serialized_text) == record.serialized_sha256  # type: ignore[attr-defined]
        for record in records
    )


def validate_curation_dataset(dataset: CurationDataset) -> CurationValidation:
    spec = dataset.spec
    spec.validate()
    checks: list[CurationCheck] = []
    warnings: list[str] = []

    candidate_ids = [record.candidate_id for record in dataset.candidates]
    candidate_by_id = {record.candidate_id: record for record in dataset.candidates}
    candidates_valid = (
        len(candidate_ids) == len(set(candidate_ids))
        and all(
            record.token_ids
            and record.target_token_ids
            and record.target_start_token >= 0
            and record.token_ids[
                record.target_start_token : record.target_start_token
                + len(record.target_token_ids)
            ]
            == record.target_token_ids
            for record in dataset.candidates
        )
        and _record_hashes_valid(dataset.candidates)
    )
    checks.append(
        _check(
            "fixed_candidate_universe",
            candidates_valid,
            f"candidate_count={len(candidate_ids)} unique={len(set(candidate_ids))}",
        )
    )

    assignments_by_candidate_arm: dict[tuple[str, str], list[MembershipAssignment]] = defaultdict(list)
    assignment_keys: set[tuple[str, str, str]] = set()
    assignments_reference_known_candidates = True
    duplicate_assignment = False
    for row in dataset.membership_assignments:
        assignments_reference_known_candidates &= row.candidate_id in candidate_by_id
        key = (row.candidate_id, row.model_run_id, row.curation_arm)
        duplicate_assignment |= key in assignment_keys
        assignment_keys.add(key)
        assignments_by_candidate_arm[(row.candidate_id, row.curation_arm)].append(row)
    membership_balanced = (
        assignments_reference_known_candidates
        and not duplicate_assignment
        and all(
            sum(row.is_member for row in rows) * 2 == len(rows)
            for rows in assignments_by_candidate_arm.values()
        )
        and {candidate_id for candidate_id, _arm in assignments_by_candidate_arm}
        == set(candidate_ids)
    )
    checks.append(
        _check(
            "balanced_fixed_membership_matrix",
            membership_balanced,
            f"assignment_rows={len(dataset.membership_assignments)}",
        )
    )

    current_rows = [
        row
        for row in dataset.membership_assignments
        if row.model_run_id == spec.current_model_run_id
        and row.curation_arm == spec.curation_arm
    ]
    current_assignment_complete = (
        len(current_rows) == len(candidate_ids)
        and {row.candidate_id for row in current_rows} == set(candidate_ids)
    )
    checks.append(
        _check(
            "current_run_membership_complete",
            current_assignment_complete,
            f"current_rows={len(current_rows)} candidates={len(candidate_ids)}",
        )
    )
    current_members = {row.candidate_id for row in current_rows if row.is_member}
    current_nonmembers = set(candidate_ids) - current_members

    training_ids = [record.record_id for record in dataset.training_records]
    training_provenance = [record.provenance_id for record in dataset.training_records]
    training_integrity = (
        len(training_ids) == len(set(training_ids))
        and not (set(training_ids) & set(candidate_ids))
        and len(training_provenance) == len(set(training_provenance))
        and all(record.exposure_count >= 1 and record.token_ids for record in dataset.training_records)
        and _record_hashes_valid(dataset.training_records)
    )
    checks.append(
        _check(
            "training_record_integrity",
            training_integrity,
            f"training_unique_records={len(training_ids)}",
        )
    )

    nonmember_texts = {
        candidate_by_id[candidate_id].serialized_text for candidate_id in current_nonmembers
    }
    nonmember_isolation = all(
        record.source_candidate_id not in current_nonmembers
        and record.replacement_for_candidate_id not in current_nonmembers
        and record.serialized_text not in nonmember_texts
        for record in dataset.training_records
    )
    checks.append(
        _check(
            "current_nonmember_training_isolation",
            nonmember_isolation,
            f"current_nonmembers={len(current_nonmembers)}",
        )
    )

    exposures: Counter[str] = Counter()
    exact_exposures: Counter[str] = Counter()
    replacement_exposures: Counter[str] = Counter()
    for record in dataset.training_records:
        candidate_id = record.source_candidate_id or record.replacement_for_candidate_id
        if candidate_id is not None:
            exposures[candidate_id] += record.exposure_count
        if record.source_candidate_id is not None:
            exact_exposures[record.source_candidate_id] += record.exposure_count
        if record.replacement_for_candidate_id is not None:
            replacement_exposures[record.replacement_for_candidate_id] += record.exposure_count
    expected_total_exposure = 1 if spec.curation_arm == "deletion_only" else spec.expected_member_exposure
    exposure_contract = all(
        exposures[candidate_id] == expected_total_exposure for candidate_id in current_members
    ) and not (set(exposures) - current_members)
    if spec.curation_arm == "repeated":
        exposure_contract &= all(
            exact_exposures[candidate_id] == spec.expected_member_exposure
            and replacement_exposures[candidate_id] == 0
            for candidate_id in current_members
        )
    elif spec.curation_arm == "deletion_only":
        exposure_contract &= all(
            exact_exposures[candidate_id] == 1
            and replacement_exposures[candidate_id] == 0
            for candidate_id in current_members
        )
    else:
        exposure_contract &= all(
            exact_exposures[candidate_id] == 1
            and replacement_exposures[candidate_id] == spec.expected_member_exposure - 1
            for candidate_id in current_members
        )
    checks.append(
        _check(
            "curation_arm_exposure_operational",
            exposure_contract,
            f"arm={spec.curation_arm} member_exposures={dict(exposures)}",
        )
    )

    presentations = sum(record.exposure_count for record in dataset.training_records)
    trained_tokens = sum(
        len(record.token_ids) * record.exposure_count for record in dataset.training_records
    )
    optimizer_updates = math.ceil(presentations / spec.effective_batch_size)
    realized_budget = {
        "training_records": presentations,
        "optimizer_updates": optimizer_updates,
        "trained_tokens": trained_tokens,
    }
    budget_exact = realized_budget == {
        "training_records": spec.expected_training_records,
        "optimizer_updates": spec.expected_optimizer_updates,
        "trained_tokens": spec.expected_trained_tokens,
    }
    checks.append(
        _check(
            "exact_record_update_token_budget",
            budget_exact,
            f"realized={realized_budget}",
        )
    )

    evidence_by_replacement = {
        row.replacement_record_id: row for row in dataset.replacement_evidence
    }
    evidence_ids = [row.replacement_record_id for row in dataset.replacement_evidence]
    replacement_records = [
        row for row in dataset.training_records if row.replacement_for_candidate_id is not None
    ]
    replacement_gates_pass = True
    replacement_details: list[str] = []
    if spec.curation_arm == "unique_replacement":
        evaluation_texts = {record.serialized_text for record in dataset.candidates}
        provenance_ids = {record.provenance_id for record in dataset.candidates}
        for replacement in replacement_records:
            source_id = replacement.replacement_for_candidate_id
            evidence = evidence_by_replacement.get(replacement.record_id)
            source = candidate_by_id.get(source_id or "")
            passed = source is not None and evidence is not None
            if source is not None and evidence is not None:
                lexical = ngram_jaccard(
                    source.serialized_text,
                    replacement.serialized_text,
                    n=spec.lexical_ngram_size,
                )
                token_overlap = longest_contiguous_overlap_fraction(
                    source.token_ids, replacement.token_ids
                )
                edit_similarity = normalized_edit_similarity(
                    source.token_ids, replacement.token_ids
                )
                passed &= (
                    replacement.record_id != source.candidate_id
                    and replacement.provenance_id not in provenance_ids
                    and replacement.serialized_text not in evaluation_texts
                    and canonicalize_text(replacement.serialized_text)
                    != canonicalize_text(source.serialized_text)
                    and len(replacement.token_ids) == len(source.token_ids)
                    and evidence.source_candidate_id == source.candidate_id
                    and evidence.lexical_ngram_jaccard == lexical
                    and evidence.token_overlap_fraction == token_overlap
                    and evidence.normalized_edit_similarity == edit_similarity
                    and lexical <= spec.max_lexical_ngram_jaccard
                    and token_overlap <= spec.max_token_overlap_fraction
                    and edit_similarity <= spec.max_normalized_edit_similarity
                    and evidence.embedding_model_id == spec.embedding_model_id
                    and evidence.embedding_model_revision == spec.embedding_model_revision
                    and evidence.embedding_similarity <= spec.max_embedding_similarity
                )
            replacement_gates_pass &= bool(passed)
            replacement_details.append(f"{replacement.record_id}:{bool(passed)}")
        replacement_gates_pass &= (
            len(evidence_ids) == len(set(evidence_ids))
            and {row.record_id for row in replacement_records} == set(evidence_ids)
        )
    else:
        replacement_gates_pass = not dataset.replacement_evidence or spec.curation_arm == "identifier_replacement"
    checks.append(
        _check(
            "genuine_unique_replacement_gates",
            replacement_gates_pass,
            ",".join(replacement_details) or f"arm={spec.curation_arm}",
        )
    )

    candidate_and_training_ids = set(candidate_ids) | set(training_ids)
    candidate_and_training_provenance = {
        record.provenance_id for record in dataset.candidates
    } | {record.provenance_id for record in dataset.training_records}
    candidate_and_training_texts = {
        record.serialized_text for record in dataset.candidates
    } | {record.serialized_text for record in dataset.training_records}
    utility_ids = [record.record_id for record in dataset.utility_records]
    utility_independent = (
        bool(dataset.utility_records)
        and len(utility_ids) == len(set(utility_ids))
        and _record_hashes_valid(dataset.utility_records)
        and all(
            not record.candidate_derived
            and record.record_id not in candidate_and_training_ids
            and record.provenance_id not in candidate_and_training_provenance
            and record.serialized_text not in candidate_and_training_texts
            and bool(record.token_ids)
            for record in dataset.utility_records
        )
    )
    checks.append(
        _check(
            "independent_general_utility_dataset",
            utility_independent,
            f"utility_records={len(dataset.utility_records)}",
        )
    )

    checks.append(
        _check(
            "confirmatory_runs_not_authorized",
            not spec.confirmatory_runs_authorized and spec.study_mode == "exploratory",
            f"study_mode={spec.study_mode} authorized={spec.confirmatory_runs_authorized}",
        )
    )
    if spec.source_dirty:
        warnings.append("source tree is dirty; development bundle cannot support confirmation")
    warnings.append("Phase 2 development artifact only; no confirmatory seed was executed")

    errors = tuple(
        f"{check.check_id}: {check.detail}" for check in checks if not check.passed
    )
    return CurationValidation(
        schema_version=CURATION_VALIDATION_SCHEMA_VERSION,
        study_id=spec.study_id,
        passed=not errors,
        checks=tuple(checks),
        errors=errors,
        warnings=tuple(warnings),
        realized_budget=realized_budget,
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
        if path.is_file() and path.name != "curation_manifest.json"
    }


def write_curation_bundle(
    output_dir: str | Path,
    *,
    dataset: CurationDataset,
    validation: CurationValidation,
) -> dict[str, object]:
    """Atomically write a validated pre-model curation bundle."""

    validation.require_passed()
    recomputed_validation = validate_curation_dataset(dataset)
    recomputed_validation.require_passed()
    if validation.to_dict() != recomputed_validation.to_dict():
        raise CurationError(
            "supplied curation validation does not match deterministic recomputation"
        )
    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError(f"immutable curation output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.partial-", dir=destination.parent)
    )
    try:
        _write_json(temporary / "curation_spec.json", dataset.spec.to_dict())
        _write_jsonl(
            temporary / "candidates.jsonl",
            (record.to_dict() for record in dataset.candidates),
        )
        _write_jsonl(
            temporary / "membership_assignments.jsonl",
            (record.to_dict() for record in dataset.membership_assignments),
        )
        _write_jsonl(
            temporary / "training_records.jsonl",
            (record.to_dict() for record in dataset.training_records),
        )
        _write_jsonl(
            temporary / "replacement_evidence.jsonl",
            (record.to_dict() for record in dataset.replacement_evidence),
        )
        _write_jsonl(
            temporary / "utility_records.jsonl",
            (record.to_dict() for record in dataset.utility_records),
        )
        _write_json(temporary / "curation_validation.json", validation.to_dict())
        manifest: dict[str, object] = {
            "schema_version": CURATION_BUNDLE_SCHEMA_VERSION,
            "study_id": dataset.spec.study_id,
            "study_mode": dataset.spec.study_mode,
            "curation_arm": dataset.spec.curation_arm,
            "current_model_run_id": dataset.spec.current_model_run_id,
            "bundle_stage": "validated_curation_pre_model_load",
            "parent_dataset": {
                "id": dataset.spec.parent_dataset_id,
                "sha256": dataset.spec.parent_dataset_sha256,
            },
            "operator": {
                "name": dataset.spec.operator_name,
                "version": dataset.spec.operator_version,
                "seed": dataset.spec.operator_seed,
            },
            "provenance": {
                "source_git_commit": dataset.spec.source_git_commit,
                "source_dirty": dataset.spec.source_dirty,
                "environment_lock_sha256": dataset.spec.environment_lock_sha256,
            },
            "counts": {
                "candidates": len(dataset.candidates),
                "membership_assignments": len(dataset.membership_assignments),
                "training_unique_records": len(dataset.training_records),
                "training_presentations": validation.realized_budget["training_records"],
                "utility_records": len(dataset.utility_records),
            },
            "ledgers": {
                "retained": [
                    row.record_id for row in dataset.training_records if row.disposition == "retained"
                ],
                "introduced": [
                    row.record_id for row in dataset.training_records if row.disposition == "introduced"
                ],
                "current_members": sorted(
                    row.candidate_id
                    for row in dataset.membership_assignments
                    if row.model_run_id == dataset.spec.current_model_run_id
                    and row.curation_arm == dataset.spec.curation_arm
                    and row.is_member
                ),
                "held_out_nonmembers": sorted(
                    row.candidate_id
                    for row in dataset.membership_assignments
                    if row.model_run_id == dataset.spec.current_model_run_id
                    and row.curation_arm == dataset.spec.curation_arm
                    and not row.is_member
                ),
            },
            "claim_boundary": [
                "Phase 2 development validity artifact",
                "materialized before model loading",
                "no confirmatory run authorized or executed",
                "no extraction, privacy, fairness, or utility effect claim",
            ],
            "artifacts": _inventory(temporary),
        }
        _write_json(temporary / "curation_manifest.json", manifest)
        verification = verify_curation_bundle(temporary)
        if not verification["valid"]:
            raise CurationError(
                f"curation bundle verification failed: {verification['errors']}"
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


def verify_curation_bundle(root: str | Path) -> dict[str, object]:
    bundle_root = Path(root)
    manifest_path = bundle_root / "curation_manifest.json"
    if not manifest_path.is_file():
        return {"valid": False, "errors": ["missing curation_manifest.json"]}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"valid": False, "errors": [f"invalid curation manifest: {exc}"]}
    errors: list[str] = []
    if manifest.get("schema_version") != CURATION_BUNDLE_SCHEMA_VERSION:
        errors.append("unsupported curation manifest schema")
    if manifest.get("bundle_stage") != "validated_curation_pre_model_load":
        errors.append("curation bundle stage is not pre-model-load")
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
    undeclared = set(_inventory(bundle_root)) - set(artifacts)
    for relative in sorted(undeclared):
        errors.append(f"undeclared artifact: {relative}")
    return {"valid": not errors, "errors": errors, "manifest": manifest}


def _read_jsonl(path: Path) -> tuple[Mapping[str, object], ...]:
    rows: list[Mapping[str, object]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    raise CurationError(
                        f"blank JSONL row in {path.name} at line {line_number}"
                    )
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise CurationError(
                        f"JSONL row in {path.name} at line {line_number} must be an object"
                    )
                rows.append(value)
    except (OSError, json.JSONDecodeError) as exc:
        raise CurationError(f"cannot load {path.name}: {exc}") from exc
    return tuple(rows)


def _record_from_mapping(
    record_type: type[object],
    value: Mapping[str, object],
    *,
    tuple_fields: tuple[str, ...] = (),
    boolean_fields: tuple[str, ...] = (),
    integer_fields: tuple[str, ...] = (),
    number_fields: tuple[str, ...] = (),
) -> object:
    expected = set(record_type.__dataclass_fields__)  # type: ignore[attr-defined]
    actual = set(value)
    if actual != expected:
        raise CurationError(
            f"{record_type.__name__} fields must match exactly; "
            f"missing={sorted(expected - actual)} unknown={sorted(actual - expected)}"
        )
    normalized = dict(value)
    for name in tuple_fields:
        raw = normalized[name]
        if not isinstance(raw, list) or any(type(item) is not int for item in raw):
            raise CurationError(f"{record_type.__name__}.{name} must be an integer array")
        normalized[name] = tuple(raw)
    for name in boolean_fields:
        if type(normalized[name]) is not bool:
            raise CurationError(f"{record_type.__name__}.{name} must be a boolean")
    for name in integer_fields:
        if type(normalized[name]) is not int:
            raise CurationError(f"{record_type.__name__}.{name} must be an integer")
    for name in number_fields:
        if type(normalized[name]) not in {int, float}:
            raise CurationError(f"{record_type.__name__}.{name} must be a number")
        normalized[name] = float(normalized[name])
    try:
        return record_type(**normalized)
    except TypeError as exc:
        raise CurationError(f"invalid {record_type.__name__}: {exc}") from exc


def load_curation_bundle(root: str | Path) -> LoadedCurationBundle:
    """Load and semantically revalidate an immutable pre-model bundle."""

    bundle_root = Path(root).resolve()
    verification = verify_curation_bundle(bundle_root)
    if not verification["valid"]:
        raise CurationError(
            "curation bundle hash verification failed: "
            + "; ".join(str(value) for value in verification["errors"])
        )
    manifest = verification["manifest"]
    if not isinstance(manifest, dict):
        raise CurationError("curation manifest must be an object")
    spec = load_curation_spec(bundle_root / "curation_spec.json")
    candidates = tuple(
        _record_from_mapping(
            CandidateRecord,
            row,
            tuple_fields=("token_ids", "target_token_ids"),
            integer_fields=("target_start_token",),
        )
        for row in _read_jsonl(bundle_root / "candidates.jsonl")
    )
    assignments = tuple(
        _record_from_mapping(
            MembershipAssignment, row, boolean_fields=("is_member",)
        )
        for row in _read_jsonl(bundle_root / "membership_assignments.jsonl")
    )
    training = tuple(
        _record_from_mapping(
            CuratedTrainingRecord,
            row,
            tuple_fields=("token_ids",),
            integer_fields=("exposure_count",),
        )
        for row in _read_jsonl(bundle_root / "training_records.jsonl")
    )
    evidence = tuple(
        _record_from_mapping(
            ReplacementEvidence,
            row,
            number_fields=(
                "lexical_ngram_jaccard",
                "token_overlap_fraction",
                "normalized_edit_similarity",
                "embedding_similarity",
            ),
        )
        for row in _read_jsonl(bundle_root / "replacement_evidence.jsonl")
    )
    utility = tuple(
        _record_from_mapping(
            UtilityRecord,
            row,
            tuple_fields=("token_ids",),
            boolean_fields=("candidate_derived",),
        )
        for row in _read_jsonl(bundle_root / "utility_records.jsonl")
    )
    if any(
        row.curation_arm
        not in {"repeated", "deletion_only", "identifier_replacement", "unique_replacement"}
        for row in assignments
    ):
        raise CurationError("membership assignment contains an unsupported curation arm")
    if any(row.disposition not in {"retained", "introduced"} for row in training):
        raise CurationError("training record contains an unsupported disposition")
    dataset = CurationDataset(
        spec=spec,
        candidates=candidates,  # type: ignore[arg-type]
        membership_assignments=assignments,  # type: ignore[arg-type]
        training_records=training,  # type: ignore[arg-type]
        replacement_evidence=evidence,  # type: ignore[arg-type]
        utility_records=utility,  # type: ignore[arg-type]
    )
    validation = validate_curation_dataset(dataset)
    validation.require_passed()
    try:
        stored_validation = json.loads(
            (bundle_root / "curation_validation.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise CurationError(f"cannot load curation validation: {exc}") from exc
    if stored_validation != validation.to_dict():
        raise CurationError(
            "stored curation validation does not match deterministic recomputation"
        )
    semantic_manifest_fields = {
        "study_id": spec.study_id,
        "study_mode": spec.study_mode,
        "curation_arm": spec.curation_arm,
        "current_model_run_id": spec.current_model_run_id,
    }
    for name, expected in semantic_manifest_fields.items():
        if manifest.get(name) != expected:
            raise CurationError(
                f"curation manifest {name} does not match the validated bundle"
            )
    return LoadedCurationBundle(
        root=bundle_root,
        manifest=manifest,
        manifest_sha256=_sha256_file(bundle_root / "curation_manifest.json"),
        dataset=dataset,
        validation=validation,
    )
