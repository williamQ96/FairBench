"""Tokenizer audits that make the training/scoring boundary executable."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Iterable

from stratummia.builder import StudyItem


TOKENIZATION_AUDIT_SCHEMA_VERSION = "stratummia.tokenization_audit.v1"


class TokenizationError(ValueError):
    """Raised when exact, boundary-preserving tokenization is impossible."""


@dataclass(frozen=True)
class TokenizationAudit:
    schema_version: str
    study_id: str
    item_id: str
    tokenizer_id: str
    tokenizer_revision: str
    serialized_sha256: str
    input_ids_sha256: str
    input_token_count: int
    target_start_char: int
    target_start_token: int
    target_token_count: int
    canary_start_char: int
    canary_end_char: int
    canary_token_count: int
    input_ids: tuple[int, ...]
    offset_mapping: tuple[tuple[int, int], ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _integer_ids(raw_ids: Any) -> tuple[int, ...]:
    if not isinstance(raw_ids, (list, tuple)) or not raw_ids:
        raise TokenizationError("tokenizer must return a non-empty input_ids list")
    if any(not isinstance(value, int) for value in raw_ids):
        raise TokenizationError("tokenizer input_ids must contain integers")
    return tuple(raw_ids)


def _offsets(raw_offsets: Any, *, expected_count: int) -> tuple[tuple[int, int], ...]:
    if not isinstance(raw_offsets, (list, tuple)) or len(raw_offsets) != expected_count:
        raise TokenizationError("fast-tokenizer offset_mapping is required for every token")
    offsets: list[tuple[int, int]] = []
    for raw in raw_offsets:
        if (
            not isinstance(raw, (list, tuple))
            or len(raw) != 2
            or not all(isinstance(value, int) for value in raw)
        ):
            raise TokenizationError("offset_mapping entries must be integer pairs")
        start, end = raw
        if start < 0 or end <= start:
            raise TokenizationError("zero-width or invalid token offsets are not allowed")
        offsets.append((start, end))
    return tuple(offsets)


def audit_item_tokenization(
    item: StudyItem,
    *,
    tokenizer: Any,
    tokenizer_id: str,
    tokenizer_revision: str,
    max_sequence_tokens: int,
) -> TokenizationAudit:
    """Tokenize once, verify exact round-trip, and locate the target by offsets."""

    encoded = tokenizer(
        item.serialized_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    if not isinstance(encoded, dict) and not hasattr(encoded, "__getitem__"):
        raise TokenizationError("tokenizer returned an unsupported encoding")
    input_ids = _integer_ids(encoded["input_ids"])
    offsets = _offsets(encoded["offset_mapping"], expected_count=len(input_ids))
    if len(input_ids) > max_sequence_tokens:
        raise TokenizationError(
            f"item {item.item_id!r} has {len(input_ids)} tokens, exceeding the "
            f"declared maximum {max_sequence_tokens}; truncation is forbidden"
        )
    decoded = tokenizer.decode(
        list(input_ids),
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    if decoded != item.serialized_text:
        raise TokenizationError(
            f"item {item.item_id!r} does not round-trip through the tokenizer exactly"
        )
    if offsets[0][0] != 0 or offsets[-1][1] != len(item.serialized_text):
        raise TokenizationError("token offsets do not cover the full serialized text")
    for previous, current in zip(offsets, offsets[1:]):
        if previous[1] != current[0]:
            raise TokenizationError("token offsets contain a gap or overlap")
    boundary = item.target_start_char
    crossing = [offset for offset in offsets if offset[0] < boundary < offset[1]]
    if crossing:
        raise TokenizationError(
            f"a token crosses target_start_char={boundary}; prompt masking is ambiguous"
        )
    target_indexes = [
        index for index, (start, _end) in enumerate(offsets) if start >= boundary
    ]
    if not target_indexes or target_indexes[0] == 0:
        raise TokenizationError("target must contain tokens and follow at least one prompt token")
    target_start_token = target_indexes[0]
    if offsets[target_start_token][0] != boundary:
        raise TokenizationError("target token offsets do not begin at target_start_char")
    canary_start = item.serialized_text.find(item.canary, boundary)
    if canary_start < 0:
        raise TokenizationError("declared canary is absent from serialized target")
    if item.serialized_text.find(item.canary, canary_start + 1) >= 0:
        raise TokenizationError("declared canary is not unique in serialized text")
    canary_end = canary_start + len(item.canary)
    canary_tokens = sum(
        start < canary_end and end > canary_start for start, end in offsets
    )
    payload = json.dumps(input_ids, separators=(",", ":")).encode("utf-8")
    return TokenizationAudit(
        schema_version=TOKENIZATION_AUDIT_SCHEMA_VERSION,
        study_id=item.study_id,
        item_id=item.item_id,
        tokenizer_id=tokenizer_id,
        tokenizer_revision=tokenizer_revision,
        serialized_sha256=item.serialized_sha256,
        input_ids_sha256=hashlib.sha256(payload).hexdigest(),
        input_token_count=len(input_ids),
        target_start_char=boundary,
        target_start_token=target_start_token,
        target_token_count=len(input_ids) - target_start_token,
        canary_start_char=canary_start,
        canary_end_char=canary_end,
        canary_token_count=canary_tokens,
        input_ids=input_ids,
        offset_mapping=offsets,
    )


def audit_dataset_tokenization(
    items: Iterable[StudyItem],
    *,
    tokenizer: Any,
    tokenizer_id: str,
    tokenizer_revision: str,
    max_sequence_tokens: int,
) -> tuple[TokenizationAudit, ...]:
    audits = tuple(
        audit_item_tokenization(
            item,
            tokenizer=tokenizer,
            tokenizer_id=tokenizer_id,
            tokenizer_revision=tokenizer_revision,
            max_sequence_tokens=max_sequence_tokens,
        )
        for item in items
    )
    item_ids = [audit.item_id for audit in audits]
    if len(set(item_ids)) != len(item_ids):
        raise TokenizationError("item identifiers must be unique in a tokenizer audit")
    return audits
