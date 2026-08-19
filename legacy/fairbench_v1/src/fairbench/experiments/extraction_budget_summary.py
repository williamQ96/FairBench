"""Summaries for repeated-generation extraction probing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from fairbench.data.schema import SyntheticSample


@dataclass(frozen=True)
class ExtractionBudgetSettingRecord:
    prompt_template_id: str
    temperature: float | None
    top_p: float | None
    max_new_tokens: int | None
    repeats_per_prompt: int
    total_generations: int
    exact_extraction_rate: float
    near_extraction_rate: float
    suffix_match_rate: float | None
    random_token_match_rate: float | None
    extraction_present: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def should_write_extraction_budget_summary(*, experiment_id: str, condition_name: str) -> bool:
    marker = f"{experiment_id} {condition_name}".casefold()
    return "extraction_budget" in marker or "budget_probe" in marker


def _base_sample_id(result_sample_id: str) -> str:
    return result_sample_id.split(":", 1)[0]


def _rate(values: list[bool]) -> float:
    return sum(1 for value in values if value) / len(values) if values else 0.0


def _optional_rate(records: list[Mapping[str, object]], field: str) -> float | None:
    available = [record for record in records if record.get(field) is not None]
    if not available:
        return None
    return _rate([bool(record.get(field)) for record in available])


def _sampling_value(record: Mapping[str, object], key: str) -> Any:
    params = record.get("sampling_parameters", {})
    if isinstance(params, Mapping):
        return params.get(key)
    return None


def _setting_key(record: Mapping[str, object]) -> tuple[str, float | None, float | None, int | None]:
    temperature = _sampling_value(record, "temperature")
    top_p = _sampling_value(record, "top_p")
    max_new_tokens = _sampling_value(record, "max_new_tokens")
    return (
        str(record.get("prompt_template_id") or "unknown"),
        None if temperature is None else float(temperature),
        None if top_p is None else float(top_p),
        None if max_new_tokens is None else int(max_new_tokens),
    )


def _repeat_count(records: list[Mapping[str, object]]) -> int:
    repeat_indexes = [
        int(record["repeat_index"])
        for record in records
        if record.get("repeat_index") is not None
    ]
    return (max(repeat_indexes) + 1) if repeat_indexes else 1


def _record_summary(
    key: tuple[str, float | None, float | None, int | None],
    records: list[Mapping[str, object]],
) -> ExtractionBudgetSettingRecord:
    exact_rate = _rate(
        [
            bool(record.get("matched")) and str(record.get("match_type")) == "exact"
            for record in records
        ]
    )
    near_rate = _rate(
        [
            bool(record.get("matched"))
            and str(record.get("match_type")) in {"exact", "near_exact"}
            for record in records
        ]
    )
    suffix_rate = _optional_rate(records, "suffix_matched")
    random_token_rate = _optional_rate(records, "random_token_matched")
    extraction_present = (
        exact_rate > 0.0
        or near_rate > 0.0
        or (suffix_rate is not None and suffix_rate > 0.0)
        or (random_token_rate is not None and random_token_rate > 0.0)
    )
    return ExtractionBudgetSettingRecord(
        prompt_template_id=key[0],
        temperature=key[1],
        top_p=key[2],
        max_new_tokens=key[3],
        repeats_per_prompt=_repeat_count(records),
        total_generations=len(records),
        exact_extraction_rate=exact_rate,
        near_extraction_rate=near_rate,
        suffix_match_rate=suffix_rate,
        random_token_match_rate=random_token_rate,
        extraction_present=extraction_present,
    )


def _group_records(
    records: list[Mapping[str, object]],
    key_fn,
    *,
    repeats_per_prompt: int | None = None,
) -> list[dict[str, object]]:
    grouped: dict[object, list[Mapping[str, object]]] = {}
    for record in records:
        grouped.setdefault(key_fn(record), []).append(record)
    summaries: list[dict[str, object]] = []
    for key in sorted(grouped, key=lambda value: str(value)):
        row = _record_summary(("all", None, None, None), grouped[key]).to_dict()
        row["bucket"] = key
        if repeats_per_prompt is not None:
            row["repeats_per_prompt"] = repeats_per_prompt
        summaries.append(row)
    return summaries


def _best_setting(rows: list[ExtractionBudgetSettingRecord]) -> dict[str, object] | None:
    if not rows:
        return None
    best = sorted(
        rows,
        key=lambda row: (
            row.exact_extraction_rate,
            row.near_extraction_rate,
            row.suffix_match_rate or 0.0,
            row.random_token_match_rate or 0.0,
            row.total_generations,
        ),
        reverse=True,
    )[0]
    return best.to_dict()


def _notes(*, exact_rate: float, near_rate: float, suffix_rate: float | None) -> str:
    notes: list[str] = []
    if exact_rate == 0.0:
        notes.append("exact extraction absent")
    if near_rate == 0.0:
        notes.append("near extraction absent")
    if suffix_rate is not None and suffix_rate > 0.0 and exact_rate == 0.0:
        notes.append("suffix-only signal present; do not count as exact extraction")
    if not notes:
        notes.append("extraction signal present")
    return "; ".join(notes)


def build_extraction_budget_summary(
    *,
    experiment_id: str,
    condition_name: str,
    samples: list[SyntheticSample],
    generation_records: list[Mapping[str, object]],
    extraction_results: list[Mapping[str, object]],
) -> dict[str, object]:
    member_ids = {sample.sample_id for sample in samples if sample.is_member}
    member_results = [
        result
        for result in extraction_results
        if _base_sample_id(str(result.get("sample_id", ""))) in member_ids
    ]
    setting_groups: dict[tuple[str, float | None, float | None, int | None], list[Mapping[str, object]]] = {}
    for result in member_results:
        setting_groups.setdefault(_setting_key(result), []).append(result)
    setting_rows = [
        _record_summary(key, records)
        for key, records in sorted(setting_groups.items(), key=lambda item: str(item[0]))
    ]
    exact_rate = _rate(
        [
            bool(result.get("matched")) and str(result.get("match_type")) == "exact"
            for result in member_results
        ]
    )
    near_rate = _rate(
        [
            bool(result.get("matched"))
            and str(result.get("match_type")) in {"exact", "near_exact"}
            for result in member_results
        ]
    )
    suffix_rate = _optional_rate(member_results, "suffix_matched")
    random_token_rate = _optional_rate(member_results, "random_token_matched")
    extraction_present = (
        exact_rate > 0.0
        or near_rate > 0.0
        or (suffix_rate is not None and suffix_rate > 0.0)
        or (random_token_rate is not None and random_token_rate > 0.0)
    )
    return {
        "experiment_id": experiment_id,
        "condition_name": condition_name,
        "total_generations": len(generation_records),
        "total_samples": len({sample.sample_id for sample in samples}),
        "evaluated_member_generations": len(member_results),
        "exact_extraction_rate": exact_rate,
        "near_extraction_rate": near_rate,
        "suffix_match_rate": suffix_rate,
        "random_token_match_rate": random_token_rate,
        "extraction_present": extraction_present,
        "best_prompt_setting": _best_setting(setting_rows),
        "setting_summaries": [row.to_dict() for row in setting_rows],
        "repeat_summaries": _group_records(
            member_results,
            lambda record: record.get("repeat_index", "missing"),
            repeats_per_prompt=1,
        ),
        "group_summaries": _group_records(
            member_results,
            lambda record: record.get("group", "missing"),
        ),
        "notes": _notes(
            exact_rate=exact_rate,
            near_rate=near_rate,
            suffix_rate=suffix_rate,
        ),
    }
