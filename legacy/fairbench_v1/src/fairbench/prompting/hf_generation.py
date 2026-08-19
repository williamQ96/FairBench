"""HuggingFace-backed inference-only generation helpers."""

from __future__ import annotations

from itertools import product
from typing import Any

from fairbench.config import GenerationBudgetConfig, HFGenerationConfig
from fairbench.data.schema import SyntheticSample
from fairbench.models.hf_backend import HFBackend, normalize_generation_parameters
from fairbench.prompting.run_generation import GenerationRecord
from fairbench.prompting.templates import render_prompts


def effective_prompt_template_ids(
    default_prompt_template_ids: tuple[str, ...],
    generation_budget: GenerationBudgetConfig | None = None,
) -> tuple[str, ...]:
    if generation_budget and generation_budget.prompt_template_ids:
        return generation_budget.prompt_template_ids
    return default_prompt_template_ids


def expand_sampling_parameter_grid(
    base_parameters: dict[str, Any],
    generation_budget: GenerationBudgetConfig | None = None,
) -> list[dict[str, Any]]:
    """Expand optional generation-budget lists into normalized parameters."""

    budget = generation_budget or GenerationBudgetConfig()
    base = normalize_generation_parameters(base_parameters)
    temperatures = budget.temperatures or (float(base["temperature"]),)
    top_p_values = budget.top_p_values or (float(base["top_p"]),)
    max_new_tokens_values = budget.max_new_tokens_values or (int(base["max_new_tokens"]),)
    settings: list[dict[str, Any]] = []
    for grid_index, (temperature, top_p, max_new_tokens) in enumerate(
        product(temperatures, top_p_values, max_new_tokens_values)
    ):
        params = dict(base)
        params.update(
            {
                "temperature": float(temperature),
                "top_p": float(top_p),
                "max_new_tokens": int(max_new_tokens),
                "do_sample": float(temperature) > 0.0,
                "generation_grid_index": grid_index,
            }
        )
        settings.append(normalize_generation_parameters(params))
    return settings


def run_hf_generation(
    samples: list[SyntheticSample],
    *,
    prompt_template_ids: tuple[str, ...],
    config: HFGenerationConfig,
    backend: object | None = None,
    generation_budget: GenerationBudgetConfig | None = None,
) -> list[GenerationRecord]:
    """Run inference-only generation using a real or fake HF-like backend."""

    hf_backend = backend or HFBackend.from_model_name(
        config.model_name,
        revision=config.revision,
        device=config.device,
    )
    budget = generation_budget or GenerationBudgetConfig()
    effective_templates = effective_prompt_template_ids(prompt_template_ids, budget)
    sampling_grid = expand_sampling_parameter_grid(config.sampling_parameters, budget)
    sample_by_id = {sample.sample_id: sample for sample in samples}
    records: list[GenerationRecord] = []
    generation_index = 0
    for prompt_record in render_prompts(samples, effective_templates):
        for grid_index, sampling_parameters in enumerate(sampling_grid):
            for repeat_index in range(budget.repeats_per_prompt):
                sample = sample_by_id[prompt_record.sample_id]
                record_seed = int(config.random_seed) + (grid_index * 1000) + repeat_index
                generation_id = (
                    f"{sample.sample_id}:{prompt_record.prompt_template_id}:"
                    f"g{grid_index:03d}:r{repeat_index:03d}"
                )
                generated_output = hf_backend.generate(  # type: ignore[attr-defined]
                    prompt_record.prompt,
                    sampling_parameters=sampling_parameters,
                    random_seed=record_seed,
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
                        sampling_parameters=sampling_parameters,
                        random_seed=record_seed,
                        prompt=prompt_record.prompt,
                        generated_output=str(generated_output),
                        generation_id=generation_id,
                        generation_index=generation_index,
                        repeat_index=repeat_index,
                    )
                )
                generation_index += 1
    return records
