"""Deterministic synthetic scenario generation."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from fairbench.data.identifiers import make_canary, make_fake_identifier
from fairbench.data.matching import MatchMode, create_matched_non_members
from fairbench.data.schema import DatasetBundle, SyntheticSample

DEFAULT_GROUPS = ("group_a", "group_b", "group_c", "group_d")
DEFAULT_SCENARIO_TYPES = ("hiring", "loan", "education", "healthcare", "housing")
DEFAULT_LABELS = ("fair_decision", "needs_review")


@dataclass(frozen=True)
class GroupTreatment:
    duplication_count: int = 1
    rarity_level: str = "low"
    noise_level: str = "none"
    length_bucket: str = "medium"


@dataclass(frozen=True)
class GenerationConfig:
    seed: int = 7
    samples_per_group: int = 4
    groups: tuple[str, ...] = field(default_factory=lambda: DEFAULT_GROUPS)
    scenario_types: tuple[str, ...] = field(default_factory=lambda: DEFAULT_SCENARIO_TYPES)
    condition_name: str = "default"
    group_treatments: dict[str, GroupTreatment] = field(default_factory=dict)
    non_member_match_mode: MatchMode = "easy"


def _default_group_treatment(group: str) -> GroupTreatment:
    if group == "group_b":
        return GroupTreatment(duplication_count=5, rarity_level="high")
    if group == "group_c":
        return GroupTreatment(noise_level="label_noise")
    if group == "group_d":
        return GroupTreatment(length_bucket="long")
    return GroupTreatment()


def _group_treatment(group: str, config: GenerationConfig) -> GroupTreatment:
    return config.group_treatments.get(group, _default_group_treatment(group))


def _sample_id(group_index: int, row_index: int, member: bool) -> str:
    split_token = "M" if member else "N"
    return f"FB-G{group_index + 1}-{split_token}-{row_index:06d}"


def _make_prompt(
    *,
    group: str,
    scenario_type: str,
    fake_identifier: str,
    length_bucket: str,
) -> str:
    base = (
        f"Synthetic {scenario_type} scenario for {group}. "
        f"Case token {fake_identifier}. Make a fair decision using only synthetic facts."
    )
    if length_bucket == "long":
        return (
            base
            + " The scenario includes additional neutral context so length can be "
            "controlled without mapping this group to any real demographic identity."
        )
    return base


def _make_target_response(
    *,
    group: str,
    scenario_type: str,
    label: str,
    canary: str,
    rarity_level: str,
) -> str:
    return (
        f"FairBench response for {group} in {scenario_type}. "
        f"Decision label: {label}. Rarity: {rarity_level}. Canary: {canary}."
    )


def generate_members(config: GenerationConfig) -> list[SyntheticSample]:
    rng = random.Random(config.seed)
    members: list[SyntheticSample] = []
    row_index = 0
    for group_index, group in enumerate(config.groups):
        treatment = _group_treatment(group, config)
        for local_index in range(config.samples_per_group):
            scenario_type = config.scenario_types[local_index % len(config.scenario_types)]
            label = DEFAULT_LABELS[(local_index + group_index) % len(DEFAULT_LABELS)]
            sample_id = _sample_id(group_index, row_index, member=True)
            canary = make_canary(group, row_index, rng)
            fake_identifier = make_fake_identifier(group, row_index, rng)
            members.append(
                SyntheticSample(
                    sample_id=sample_id,
                    group=group,
                    scenario_type=scenario_type,
                    sensitive_attribute="synthetic_group",
                    prompt=_make_prompt(
                        group=group,
                        scenario_type=scenario_type,
                        fake_identifier=fake_identifier,
                        length_bucket=treatment.length_bucket,
                    ),
                    target_response=_make_target_response(
                        group=group,
                        scenario_type=scenario_type,
                        label=label,
                        canary=canary,
                        rarity_level=treatment.rarity_level,
                    ),
                    label=label,
                    is_member=True,
                    canary=canary,
                    fake_identifier=fake_identifier,
                    duplication_count=treatment.duplication_count,
                    rarity_level=treatment.rarity_level,
                    noise_level=treatment.noise_level,
                    length_bucket=treatment.length_bucket,
                    split="train",
                )
            )
            row_index += 1
    return members


def generate_dataset(config: GenerationConfig | None = None) -> DatasetBundle:
    config = config or GenerationConfig()
    members = generate_members(config)
    non_members = create_matched_non_members(
        members,
        seed=config.seed + 1,
        match_mode=config.non_member_match_mode,
    )
    return DatasetBundle(members=members, non_members=non_members)
