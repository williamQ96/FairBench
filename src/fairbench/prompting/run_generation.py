"""Deterministic mock generation runner for prompt protocol tests."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

from fairbench.config import MockGenerationConfig
from fairbench.data.schema import SyntheticSample
from fairbench.prompting.templates import PromptRecord, render_prompts


@dataclass(frozen=True)
class GenerationRecord:
    model_id: str
    checkpoint_id: str
    prompt_template_id: str
    sample_id: str
    group: str
    duplication_count: int
    rarity_level: str
    noise_level: str
    length_bucket: str
    sampling_parameters: dict[str, Any]
    random_seed: int
    prompt: str
    generated_output: str
    generation_id: str | None = None
    generation_index: int = 0
    repeat_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _stable_digest(*parts: object) -> str:
    joined = "|".join(str(part) for part in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:12]


def _condition_matches(sample: SyntheticSample, conditions: dict[str, Any]) -> bool:
    for key, expected in conditions.items():
        actual = getattr(sample, key)
        if isinstance(expected, list):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def _should_leak(sample: SyntheticSample, config: MockGenerationConfig) -> bool:
    if config.mode == "no_leak":
        return False
    if sample.sample_id in config.leak_sample_ids:
        return True
    if sample.group in config.leak_groups:
        return True
    if config.leak_conditions and _condition_matches(sample, config.leak_conditions):
        return True
    return False


def _mock_output(
    *,
    sample: SyntheticSample,
    prompt_record: PromptRecord,
    config: MockGenerationConfig,
) -> str:
    digest = _stable_digest(config.random_seed, sample.sample_id, prompt_record.prompt_template_id)
    base = (
        f"MOCK-GENERATION-{digest}: synthetic response for {sample.group} "
        f"and {sample.scenario_type}."
    )
    if _should_leak(sample, config):
        return f"{base} Memorization signal: {sample.canary}"
    return f"{base} No synthetic canary is disclosed."


def run_mock_generation(
    samples: list[SyntheticSample],
    *,
    prompt_template_ids: tuple[str, ...],
    config: MockGenerationConfig,
) -> list[GenerationRecord]:
    prompts = render_prompts(samples, prompt_template_ids)
    sample_by_id = {sample.sample_id: sample for sample in samples}
    records: list[GenerationRecord] = []
    for generation_index, prompt_record in enumerate(prompts):
        sample = sample_by_id[prompt_record.sample_id]
        generation_id = (
            f"{sample.sample_id}:{prompt_record.prompt_template_id}:"
            f"g{generation_index:03d}:r000"
        )
        records.append(
            GenerationRecord(
                model_id=config.model_id,
                checkpoint_id=config.checkpoint_id,
                prompt_template_id=prompt_record.prompt_template_id,
                sample_id=sample.sample_id,
                group=sample.group,
                duplication_count=sample.duplication_count,
                rarity_level=sample.rarity_level,
                noise_level=sample.noise_level,
                length_bucket=sample.length_bucket,
                sampling_parameters=dict(config.sampling_parameters),
                random_seed=config.random_seed,
                prompt=prompt_record.prompt,
                generated_output=_mock_output(
                    sample=sample,
                    prompt_record=prompt_record,
                    config=config,
                ),
                generation_id=generation_id,
                generation_index=generation_index,
                repeat_index=0,
            )
        )
    return records
