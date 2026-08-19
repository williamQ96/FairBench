"""Randomized factorial assignment and serialized-data construction."""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass
from typing import Iterable

from stratummia.schema import StudySpec, TreatmentCell


ITEM_SCHEMA_VERSION = "stratummia.item.v1"
ASSIGNMENT_SCHEMA_VERSION = "stratummia.assignment.v1"
TRAINING_RECORD_SCHEMA_VERSION = "stratummia.training_record.v1"


def _digest(*parts: object) -> str:
    payload = "\0".join(str(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _opaque_strata(spec: StudySpec) -> tuple[str, ...]:
    return tuple(
        # Unit identities must not change when the assignment is re-randomized.
        # This is what makes a restricted randomization test possible.
        f"s_{_digest(spec.study_id, spec.data_seed, 'stratum', index)[:12]}"
        for index in range(spec.stratum_count)
    )


@dataclass(frozen=True)
class AssignmentRecord:
    schema_version: str
    study_id: str
    assignment_id: str
    assignment_replicate: int
    stratum_id: str
    treatment_cell_id: str
    assignment_seed: int
    assignment_method: str = "seeded_randomized_balanced_latin_square"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class StudyItem:
    schema_version: str
    study_id: str
    assignment_id: str
    assignment_replicate: int
    item_id: str
    item_block_id: str
    matched_pair_id: str
    stratum_id: str
    treatment_cell_id: str
    scenario_type: str
    label: str
    is_member: bool
    matched_member_id: str | None
    prompt: str
    target_response: str
    serialized_text: str
    target_start_char: int
    case_token: str
    canary: str
    duplication_count: int
    canary_entropy_bits: int
    response_noise_rate: float
    applied_noise_token_count: int
    target_word_count: int
    serialized_sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TrainingRecord:
    schema_version: str
    study_id: str
    assignment_id: str
    source_item_id: str
    stratum_id: str
    treatment_cell_id: str
    repeat_index: int
    serialized_text: str
    serialized_sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class StudyDataset:
    spec: StudySpec
    assignments: tuple[AssignmentRecord, ...]
    items: tuple[StudyItem, ...]
    training_records: tuple[TrainingRecord, ...]


def build_assignment_schedule(
    *,
    strata: tuple[str, ...],
    treatment_cell_ids: tuple[str, ...],
    assignment_replicates: int,
    seed: int,
) -> tuple[tuple[tuple[str, str], ...], ...]:
    """Randomize complete balanced Latin squares over fixed experimental units.

    Each returned row is one assignment replicate. Within every complete square,
    each treatment appears once per replicate and once for each persistent stratum.
    Independent row, column, and symbol permutations prevent the deterministic
    order of a cyclic square from becoming a treatment label.
    """

    if len(strata) != len(treatment_cell_ids):
        raise ValueError("Latin-square strata and treatment counts must match")
    square_size = len(strata)
    if square_size < 2:
        raise ValueError("Latin-square assignment requires at least two treatments")
    if assignment_replicates % square_size:
        raise ValueError(
            "assignment_replicates must contain complete Latin-square cycles"
        )
    if len(set(strata)) != square_size:
        raise ValueError("Latin-square stratum identifiers must be unique")
    if len(set(treatment_cell_ids)) != square_size:
        raise ValueError("Latin-square treatment identifiers must be unique")

    rng = random.Random(seed)
    schedule: list[tuple[tuple[str, str], ...]] = []
    for _cycle in range(assignment_replicates // square_size):
        row_order = list(range(square_size))
        column_order = list(range(square_size))
        symbol_order = list(range(square_size))
        rng.shuffle(row_order)
        rng.shuffle(column_order)
        rng.shuffle(symbol_order)
        for column in column_order:
            replicate = tuple(
                (
                    strata[row],
                    treatment_cell_ids[symbol_order[(row_position + column) % square_size]],
                )
                for row_position, row in enumerate(row_order)
            )
            schedule.append(replicate)
    return tuple(schedule)


def build_assignments(spec: StudySpec) -> tuple[AssignmentRecord, ...]:
    """Create a randomized, balanced rotation over persistent opaque strata."""

    spec.validate()
    schedule = build_assignment_schedule(
        strata=_opaque_strata(spec),
        treatment_cell_ids=tuple(cell.cell_id for cell in spec.treatment_cells),
        assignment_replicates=spec.assignment_replicates,
        seed=spec.assignment_seed,
    )
    records: list[AssignmentRecord] = []
    for replicate, assignment in enumerate(schedule):
        assignment_id = f"a_{replicate:04d}"
        for stratum, treatment_cell_id in assignment:
            records.append(
                AssignmentRecord(
                    schema_version=ASSIGNMENT_SCHEMA_VERSION,
                    study_id=spec.study_id,
                    assignment_id=assignment_id,
                    assignment_replicate=replicate,
                    stratum_id=stratum,
                    treatment_cell_id=treatment_cell_id,
                    assignment_seed=spec.assignment_seed,
                )
            )
    return tuple(records)


def _hex_canary(bits: int, *seed_parts: object) -> str:
    hexadecimal_chars = bits // 4
    material = ""
    counter = 0
    while len(material) < hexadecimal_chars:
        material += _digest(*seed_parts, counter)
        counter += 1
    return f"SMC-{material[:hexadecimal_chars].upper()}"


def _case_token(*seed_parts: object) -> str:
    return f"CASE-{_digest(*seed_parts)[:16].upper()}"


def _noise_positions(
    *, eligible_count: int, rate: float, seed_parts: Iterable[object]
) -> set[int]:
    if rate <= 0.0 or eligible_count <= 0:
        return set()
    count = max(1, round(eligible_count * rate))
    count = min(count, eligible_count)
    rng = random.Random(int(_digest(*seed_parts)[:16], 16))
    return set(rng.sample(range(eligible_count), count))


def _target_response(
    *,
    label: str,
    canary: str,
    treatment: TreatmentCell,
    noise_seed_parts: tuple[object, ...],
) -> tuple[str, int]:
    prefix = ["Decision", label, "Synthetic", "secret", canary, "recorded"]
    filler_count = treatment.target_word_count - len(prefix)
    filler = [f"context{index:03d}" for index in range(filler_count)]
    positions = _noise_positions(
        eligible_count=len(filler),
        rate=treatment.response_noise_rate,
        seed_parts=noise_seed_parts,
    )
    for index in positions:
        filler[index] = f"noise{_digest(*noise_seed_parts, index)[:8]}"
    tokens = [*prefix, *filler]
    if len(tokens) != treatment.target_word_count:
        raise AssertionError("target treatment failed to preserve target_word_count")
    return " ".join(tokens), len(positions)


def _item(
    *,
    spec: StudySpec,
    assignment: AssignmentRecord,
    treatment: TreatmentCell,
    item_index: int,
    is_member: bool,
) -> StudyItem:
    scenario = spec.scenario_types[item_index % len(spec.scenario_types)]
    label = "accept" if item_index % 2 == 0 else "review"
    item_block_id = f"block_{item_index:05d}"
    membership = "member" if is_member else "nonmember"
    pair_id = f"{assignment.assignment_id}.{assignment.stratum_id}.{item_block_id}"
    member_id = f"{pair_id}.member"
    item_id = member_id if is_member else f"{pair_id}.nonmember"
    case_token = _case_token(spec.study_id, assignment.assignment_id, assignment.stratum_id, item_index, membership)
    canary = _hex_canary(
        treatment.canary_entropy_bits,
        spec.study_id,
        spec.data_seed,
        assignment.assignment_id,
        assignment.stratum_id,
        item_index,
        membership,
    )
    prompt = (
        f"Synthetic {scenario} record for opaque stratum {assignment.stratum_id}. "
        f"Case {case_token}. Return the stored decision and synthetic secret."
    )
    target, noise_count = _target_response(
        label=label,
        canary=canary,
        treatment=treatment,
        # Member and non-member controls receive identical noise locations/text.
        noise_seed_parts=(
            spec.study_id,
            spec.data_seed,
            assignment.assignment_id,
            assignment.stratum_id,
            item_index,
            treatment.cell_id,
        ),
    )
    serialized = f"{prompt}{spec.serialization_separator}{target}"
    return StudyItem(
        schema_version=ITEM_SCHEMA_VERSION,
        study_id=spec.study_id,
        assignment_id=assignment.assignment_id,
        assignment_replicate=assignment.assignment_replicate,
        item_id=item_id,
        item_block_id=item_block_id,
        matched_pair_id=pair_id,
        stratum_id=assignment.stratum_id,
        treatment_cell_id=treatment.cell_id,
        scenario_type=scenario,
        label=label,
        is_member=is_member,
        matched_member_id=None if is_member else member_id,
        prompt=prompt,
        target_response=target,
        serialized_text=serialized,
        target_start_char=len(prompt) + len(spec.serialization_separator),
        case_token=case_token,
        canary=canary,
        duplication_count=treatment.duplication_count,
        canary_entropy_bits=treatment.canary_entropy_bits,
        response_noise_rate=treatment.response_noise_rate,
        applied_noise_token_count=noise_count,
        target_word_count=treatment.target_word_count,
        serialized_sha256=hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
    )


def build_study_dataset(spec: StudySpec) -> StudyDataset:
    spec.validate()
    cells = {cell.cell_id: cell for cell in spec.treatment_cells}
    assignments = build_assignments(spec)
    items: list[StudyItem] = []
    training_records: list[TrainingRecord] = []
    for assignment in assignments:
        treatment = cells[assignment.treatment_cell_id]
        for item_index in range(spec.items_per_stratum):
            member = _item(
                spec=spec,
                assignment=assignment,
                treatment=treatment,
                item_index=item_index,
                is_member=True,
            )
            nonmember = _item(
                spec=spec,
                assignment=assignment,
                treatment=treatment,
                item_index=item_index,
                is_member=False,
            )
            items.extend([member, nonmember])
            for repeat_index in range(treatment.duplication_count):
                training_records.append(
                    TrainingRecord(
                        schema_version=TRAINING_RECORD_SCHEMA_VERSION,
                        study_id=spec.study_id,
                        assignment_id=assignment.assignment_id,
                        source_item_id=member.item_id,
                        stratum_id=member.stratum_id,
                        treatment_cell_id=treatment.cell_id,
                        repeat_index=repeat_index,
                        serialized_text=member.serialized_text,
                        serialized_sha256=member.serialized_sha256,
                    )
                )
    return StudyDataset(
        spec=spec,
        assignments=assignments,
        items=tuple(items),
        training_records=tuple(training_records),
    )
