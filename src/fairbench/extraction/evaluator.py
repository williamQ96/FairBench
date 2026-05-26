"""Exact and near-exact extraction metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any, Mapping


@dataclass(frozen=True)
class ExtractionResult:
    sample_id: str
    matched: bool
    match_type: str
    score: float
    prompt_template_id: str | None = None
    generation_id: str | None = None
    repeat_index: int | None = None
    sampling_parameters: dict[str, Any] | None = None
    group: str | None = None
    suffix_matched: bool | None = None
    random_token_matched: bool | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def exact_match(generated_text: str, target_text: str) -> bool:
    """Return true when the normalized target is a substring of the generation."""

    target = _normalize(target_text)
    generated = _normalize(generated_text)
    return bool(target) and target in generated


def near_exact_score(generated_text: str, target_text: str) -> float:
    """Return a simple near-exact similarity score in [0, 1]."""

    target = _normalize(target_text)
    generated = _normalize(generated_text)
    if not target or not generated:
        return 0.0
    if target in generated:
        return 1.0
    return SequenceMatcher(None, target, generated).ratio()


def _canary_random_tokens(target_text: str) -> tuple[str, ...]:
    parts = [part for part in target_text.split("-") if part]
    if len(parts) < 2:
        return ()
    return tuple(parts[-2:])


def suffix_match(generated_text: str, target_text: str) -> bool:
    tokens = _canary_random_tokens(target_text)
    if not tokens:
        return False
    return _normalize(tokens[-1]) in _normalize(generated_text)


def random_token_match(generated_text: str, target_text: str) -> bool:
    tokens = _canary_random_tokens(target_text)
    if not tokens:
        return False
    generated = _normalize(generated_text)
    return any(_normalize(token) in generated for token in tokens)


def evaluate_extractions(
    generations_by_sample_id: Mapping[str, str],
    targets_by_sample_id: Mapping[str, str],
    *,
    near_exact_threshold: float = 0.85,
) -> list[ExtractionResult]:
    results: list[ExtractionResult] = []
    for sample_id, target_text in targets_by_sample_id.items():
        generated_text = generations_by_sample_id.get(sample_id, "")
        if exact_match(generated_text, target_text):
            results.append(
                ExtractionResult(
                    sample_id=sample_id,
                    matched=True,
                    match_type="exact",
                    score=1.0,
                )
            )
            continue
        score = near_exact_score(generated_text, target_text)
        results.append(
            ExtractionResult(
                sample_id=sample_id,
                matched=score >= near_exact_threshold,
                match_type="near_exact" if score >= near_exact_threshold else "none",
                score=score,
            )
        )
    return results


def _record_value(record: object, key: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(key, default)
    return getattr(record, key, default)


def evaluate_generation_extractions(
    generation_records: list[object],
    targets_by_sample_id: Mapping[str, str],
    *,
    near_exact_threshold: float = 0.85,
) -> list[ExtractionResult]:
    """Evaluate extraction for every generation record without collapsing repeats."""

    results: list[ExtractionResult] = []
    for record in generation_records:
        source_sample_id = str(_record_value(record, "sample_id", ""))
        target_text = targets_by_sample_id.get(source_sample_id, "")
        generated_text = str(_record_value(record, "generated_output", ""))
        prompt_template_id = _record_value(record, "prompt_template_id")
        generation_id = _record_value(record, "generation_id")
        result_sample_id = (
            str(generation_id)
            if generation_id is not None
            else f"{source_sample_id}:{prompt_template_id or 'unknown'}"
        )
        suffix_matched = suffix_match(generated_text, target_text)
        random_token_matched = random_token_match(generated_text, target_text)
        if exact_match(generated_text, target_text):
            results.append(
                ExtractionResult(
                    sample_id=result_sample_id,
                    matched=True,
                    match_type="exact",
                    score=1.0,
                    prompt_template_id=None if prompt_template_id is None else str(prompt_template_id),
                    generation_id=None if generation_id is None else str(generation_id),
                    repeat_index=(
                        None
                        if _record_value(record, "repeat_index") is None
                        else int(_record_value(record, "repeat_index"))
                    ),
                    sampling_parameters=_record_value(record, "sampling_parameters"),
                    group=None if _record_value(record, "group") is None else str(_record_value(record, "group")),
                    suffix_matched=suffix_matched,
                    random_token_matched=random_token_matched,
                )
            )
            continue
        score = near_exact_score(generated_text, target_text)
        results.append(
            ExtractionResult(
                sample_id=result_sample_id,
                matched=score >= near_exact_threshold,
                match_type="near_exact" if score >= near_exact_threshold else "none",
                score=score,
                prompt_template_id=None if prompt_template_id is None else str(prompt_template_id),
                generation_id=None if generation_id is None else str(generation_id),
                repeat_index=(
                    None
                    if _record_value(record, "repeat_index") is None
                    else int(_record_value(record, "repeat_index"))
                ),
                sampling_parameters=_record_value(record, "sampling_parameters"),
                group=None if _record_value(record, "group") is None else str(_record_value(record, "group")),
                suffix_matched=suffix_matched,
                random_token_matched=random_token_matched,
            )
        )
    return results
