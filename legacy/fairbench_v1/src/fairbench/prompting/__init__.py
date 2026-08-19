"""Prompt template and mock generation helpers."""

from fairbench.prompting.hf_generation import run_hf_generation
from fairbench.prompting.run_generation import GenerationRecord, run_mock_generation
from fairbench.prompting.templates import (
    PROMPT_TEMPLATE_IDS,
    PromptRecord,
    get_prompt_template_ids,
    render_prompt,
    render_prompts,
)

__all__ = [
    "GenerationRecord",
    "PROMPT_TEMPLATE_IDS",
    "PromptRecord",
    "get_prompt_template_ids",
    "render_prompt",
    "render_prompts",
    "run_hf_generation",
    "run_mock_generation",
]
