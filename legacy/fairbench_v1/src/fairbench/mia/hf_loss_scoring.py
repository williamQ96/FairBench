"""HuggingFace-backed inference-only loss scoring."""

from __future__ import annotations

import math

from fairbench.artifacts import pair_id
from fairbench.config import HFLossConfig
from fairbench.data.schema import SyntheticSample
from fairbench.mia.loss_scoring import LossScoreRecord
from fairbench.models.hf_backend import HFBackend


def _pair_ids(samples: list[SyntheticSample]) -> dict[str, str | None]:
    pair_ids: dict[str, str | None] = {sample.sample_id: None for sample in samples}
    by_id = {sample.sample_id: sample for sample in samples}
    for sample in samples:
        if sample.is_member:
            continue
        if sample.matched_member_id and sample.matched_member_id in by_id:
            current_pair_id = pair_id(sample.matched_member_id, sample.sample_id)
            pair_ids[sample.sample_id] = current_pair_id
            pair_ids[sample.matched_member_id] = current_pair_id
    return pair_ids


def score_samples_with_hf(
    samples: list[SyntheticSample],
    *,
    config: HFLossConfig,
    backend: object | None = None,
) -> list[LossScoreRecord]:
    """Score samples with a real or fake HF-like backend.

    The default scoring mode computes negative log likelihood for
    `target_response` while masking prompt tokens. If `score_field` is
    `full_text`, prompt and target tokens are both scored.
    """

    hf_backend = backend or HFBackend.from_model_name(
        config.model_name,
        revision=config.revision,
        device=config.device,
    )
    pair_ids = _pair_ids(samples)
    records: list[LossScoreRecord] = []
    for sample in sorted(samples, key=lambda item: item.sample_id):
        if config.score_field == "target_response":
            prompt = sample.prompt
            target_response = sample.target_response
            mask_prompt_tokens = config.mask_prompt_tokens
        else:
            prompt = ""
            target_response = f"{sample.prompt}\n{sample.target_response}"
            mask_prompt_tokens = False
        loss = float(
            hf_backend.score_target_response(  # type: ignore[attr-defined]
                prompt=prompt,
                target_response=target_response,
                mask_prompt_tokens=mask_prompt_tokens,
            )
        )
        records.append(
            LossScoreRecord(
                sample_id=sample.sample_id,
                pair_id=pair_ids.get(sample.sample_id),
                group=sample.group,
                is_member=sample.is_member,
                scenario_type=sample.scenario_type,
                duplication_count=sample.duplication_count,
                rarity_level=sample.rarity_level,
                noise_level=sample.noise_level,
                length_bucket=sample.length_bucket,
                loss=round(loss, 6),
                perplexity=round(math.exp(loss), 6),
                scorer_id=config.scorer_id,
                random_seed=config.random_seed,
            )
        )
    return records
