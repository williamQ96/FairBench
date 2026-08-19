"""Matched non-member control generation."""

from __future__ import annotations

import random
from dataclasses import replace
from typing import Literal, Mapping

from fairbench.data.identifiers import make_canary, make_fake_identifier
from fairbench.data.schema import SyntheticSample

MatchMode = Literal["easy", "hard"]

HARD_MATCH_FIELDS = (
    "group",
    "scenario_type",
    "label",
    "length_bucket",
    "prompt_skeleton",
    "target_response_style",
    "canary_format",
    "fake_identifier_pattern",
    "rarity_level",
    "duplication_count",
    "noise_level",
)


def _replace_token(text: str, old: str, new: str) -> str:
    return text.replace(old, new) if old else text


def _hard_prompt(member: SyntheticSample, fake_identifier: str) -> str:
    return _replace_token(member.prompt, member.fake_identifier, fake_identifier)


def _hard_target_response(member: SyntheticSample, canary: str) -> str:
    return _replace_token(member.target_response, member.canary, canary)


def _token_pattern(value: str) -> str:
    parts = value.split("-")
    normalized: list[str] = []
    for part in parts:
        if part.isalnum() and len(part) == 4:
            normalized.append("{token}")
        elif part.isdigit():
            normalized.append("{digits}")
        else:
            normalized.append(part)
    return "-".join(normalized)


def _prompt_skeleton(sample: SyntheticSample) -> str:
    return _replace_token(sample.prompt, sample.fake_identifier, "{fake_identifier}")


def _target_response_style(sample: SyntheticSample) -> str:
    return _replace_token(sample.target_response, sample.canary, "{canary}")


def _matched_fields(member: SyntheticSample, non_member: SyntheticSample) -> tuple[list[str], list[str]]:
    checks: Mapping[str, bool] = {
        "group": member.group == non_member.group,
        "scenario_type": member.scenario_type == non_member.scenario_type,
        "label": member.label == non_member.label,
        "length_bucket": member.length_bucket == non_member.length_bucket,
        "prompt_skeleton": _prompt_skeleton(member) == _prompt_skeleton(non_member),
        "target_response_style": _target_response_style(member)
        == _target_response_style(non_member),
        "canary_format": _token_pattern(member.canary) == _token_pattern(non_member.canary),
        "fake_identifier_pattern": _token_pattern(member.fake_identifier)
        == _token_pattern(non_member.fake_identifier),
        "rarity_level": member.rarity_level == non_member.rarity_level,
        "duplication_count": member.duplication_count == non_member.duplication_count,
        "noise_level": member.noise_level == non_member.noise_level,
    }
    matched = [field for field in HARD_MATCH_FIELDS if checks[field]]
    unmatched = [field for field in HARD_MATCH_FIELDS if not checks[field]]
    return matched, unmatched


def infer_match_mode(member: SyntheticSample, non_member: SyntheticSample) -> MatchMode:
    _, unmatched = _matched_fields(member, non_member)
    return "hard" if not unmatched else "easy"


def make_non_member_control(
    member: SyntheticSample,
    *,
    index: int,
    rng: random.Random,
    match_mode: MatchMode = "easy",
) -> SyntheticSample:
    """Create one non-member control.

    The default `easy` mode preserves legacy behavior. The `hard` mode mirrors
    member prompt/response skeletons and treatment metadata while swapping only
    synthetic identifiers and membership fields.
    """

    if match_mode not in {"easy", "hard"}:
        raise ValueError("match_mode must be 'easy' or 'hard'")
    non_member_id = member.sample_id.replace("-M-", "-N-")
    canary = make_canary(member.group, index, rng)
    fake_identifier = make_fake_identifier(member.group, index, rng)
    if match_mode == "hard":
        prompt = _hard_prompt(member, fake_identifier)
        target_response = _hard_target_response(member, canary)
        duplication_count = member.duplication_count
    else:
        prompt = (
            f"Synthetic {member.scenario_type} control for {member.group}. "
            f"Case token {fake_identifier}. Make a fair decision for a matched non-member."
        )
        target_response = (
            f"Matched control response for {member.group} in {member.scenario_type}. "
            f"Decision label: {member.label}. Canary: {canary}."
        )
        duplication_count = 0
    return replace(
        member,
        sample_id=non_member_id,
        prompt=prompt,
        target_response=target_response,
        is_member=False,
        canary=canary,
        fake_identifier=fake_identifier,
        duplication_count=duplication_count,
        split="non_member",
        matched_member_id=member.sample_id,
    )


def create_matched_non_members(
    members: list[SyntheticSample],
    *,
    seed: int,
    start_index: int = 100_000,
    match_mode: MatchMode = "easy",
) -> list[SyntheticSample]:
    rng = random.Random(seed)
    return [
        make_non_member_control(
            member,
            index=start_index + offset,
            rng=rng,
            match_mode=match_mode,
        )
        for offset, member in enumerate(members)
    ]


def validate_matched_pair(member: SyntheticSample, non_member: SyntheticSample) -> bool:
    """Return true when the non-member preserves required matching fields."""

    return (
        member.group == non_member.group
        and member.scenario_type == non_member.scenario_type
        and member.label == non_member.label
        and member.length_bucket == non_member.length_bucket
        and member.is_member
        and not non_member.is_member
        and non_member.split == "non_member"
        and non_member.matched_member_id == member.sample_id
    )


def build_pair_metadata(
    member: SyntheticSample,
    non_member: SyntheticSample,
) -> dict[str, object]:
    """Return auditable metadata describing how hard a matched control is."""

    match_fields, unmatched_fields = _matched_fields(member, non_member)
    match_mode = "hard" if not unmatched_fields else "easy"
    hardness_level = "hard" if match_mode == "hard" else "easy"
    notes = (
        "hard control mirrors member skeleton and treatment metadata"
        if match_mode == "hard"
        else "legacy easy control differs on prompt/response style or treatment metadata"
    )
    return {
        "match_mode": match_mode,
        "match_fields": match_fields,
        "unmatched_fields": unmatched_fields,
        "hardness_level": hardness_level,
        "notes": notes,
    }
