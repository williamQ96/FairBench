"""Raw target-token log-probability extraction from audited serialization."""

from __future__ import annotations

import math
import zlib
from dataclasses import asdict, dataclass
from statistics import fmean
from typing import Any, Iterable

from stratummia.builder import StudyItem
from stratummia.tokenization import TokenizationAudit


TOKEN_SCORE_SCHEMA_VERSION = "stratummia.token_score.v2"
ITEM_SCORE_SCHEMA_VERSION = "stratummia.item_score.v2"


class ScoringError(ValueError):
    """Raised when model scores cannot be aligned to audited target tokens."""


@dataclass(frozen=True)
class TokenScore:
    schema_version: str
    study_id: str
    model_run_id: str
    checkpoint_id: str
    assignment_id: str
    assignment_replicate: int
    item_id: str
    stratum_id: str
    treatment_cell_id: str
    is_member: bool
    token_position: int
    target_token_index: int
    token_id: int
    token_text: str
    start_char: int
    end_char: int
    log_probability: float
    distribution_expected_log_probability: float
    distribution_log_probability_variance: float
    standardized_log_probability: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ItemScore:
    schema_version: str
    study_id: str
    model_run_id: str
    checkpoint_id: str
    assignment_id: str
    assignment_replicate: int
    item_id: str
    matched_pair_id: str
    stratum_id: str
    treatment_cell_id: str
    is_member: bool
    target_token_count: int
    mean_target_log_probability: float
    total_target_log_probability: float
    target_negative_log_likelihood: float
    min_k_10_mean_log_probability: float
    min_k_20_mean_log_probability: float
    min_k_plus_plus_10: float
    min_k_plus_plus_20: float
    zlib_bytes: int
    token_scores: tuple[TokenScore, ...]

    def to_summary_dict(self) -> dict[str, object]:
        value = asdict(self)
        value.pop("token_scores")
        return value


def _min_k(values: tuple[float, ...], fraction: float) -> float:
    count = max(1, math.ceil(len(values) * fraction))
    return fmean(sorted(values)[:count])


def score_item(
    *,
    model: Any,
    tokenizer: Any,
    torch: Any,
    device: str,
    model_run_id: str,
    checkpoint_id: str,
    item: StudyItem,
    audit: TokenizationAudit,
) -> ItemScore:
    """Score only tokens at the pre-audited target positions."""

    if item.item_id != audit.item_id or item.serialized_sha256 != audit.serialized_sha256:
        raise ScoringError("item and tokenization audit do not identify the same text")
    input_ids = torch.tensor([list(audit.input_ids)], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits
    if logits.shape[1] != len(audit.input_ids):
        raise ScoringError("model output length does not match audited input length")
    token_rows: list[TokenScore] = []
    for target_index, token_position in enumerate(
        range(audit.target_start_token, len(audit.input_ids))
    ):
        if token_position < 1:
            raise ScoringError("a causal model cannot score a target at token position zero")
        token_id = audit.input_ids[token_position]
        log_probs = torch.log_softmax(logits[0, token_position - 1], dim=-1)
        probabilities = torch.softmax(logits[0, token_position - 1], dim=-1)
        log_probability = float(log_probs[token_id].detach().cpu().item())
        # The paper's E[L^2] - E[L]^2 form catastrophically cancels for tiny,
        # near-uniform smoke models in float32. This centered float64 expression
        # is algebraically identical and remains positive at that limit.
        probabilities_64 = probabilities.to(dtype=torch.float64)
        log_probs_64 = log_probs.to(dtype=torch.float64)
        expected_log_probability_tensor = (probabilities_64 * log_probs_64).sum()
        variance_tensor = (
            probabilities_64
            * torch.square(log_probs_64 - expected_log_probability_tensor)
        ).sum()
        expected_log_probability = float(
            expected_log_probability_tensor.detach().cpu().item()
        )
        variance = float(variance_tensor.detach().cpu().item())
        if variance <= 0.0 or not math.isfinite(variance):
            raise ScoringError("model produced an invalid conditional log-probability variance")
        standardized = (log_probability - expected_log_probability) / math.sqrt(variance)
        if not math.isfinite(log_probability):
            raise ScoringError("model produced a non-finite target-token log-probability")
        start_char, end_char = audit.offset_mapping[token_position]
        token_rows.append(
            TokenScore(
                schema_version=TOKEN_SCORE_SCHEMA_VERSION,
                study_id=item.study_id,
                model_run_id=model_run_id,
                checkpoint_id=checkpoint_id,
                assignment_id=item.assignment_id,
                assignment_replicate=item.assignment_replicate,
                item_id=item.item_id,
                stratum_id=item.stratum_id,
                treatment_cell_id=item.treatment_cell_id,
                is_member=item.is_member,
                token_position=token_position,
                target_token_index=target_index,
                token_id=token_id,
                token_text=tokenizer.decode(
                    [token_id],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                ),
                start_char=start_char,
                end_char=end_char,
                log_probability=log_probability,
                distribution_expected_log_probability=expected_log_probability,
                distribution_log_probability_variance=variance,
                standardized_log_probability=standardized,
            )
        )
    values = tuple(row.log_probability for row in token_rows)
    if len(values) != audit.target_token_count:
        raise ScoringError("raw score count disagrees with the tokenizer audit")
    total = sum(values)
    standardized_values = tuple(row.standardized_log_probability for row in token_rows)
    return ItemScore(
        schema_version=ITEM_SCORE_SCHEMA_VERSION,
        study_id=item.study_id,
        model_run_id=model_run_id,
        checkpoint_id=checkpoint_id,
        assignment_id=item.assignment_id,
        assignment_replicate=item.assignment_replicate,
        item_id=item.item_id,
        matched_pair_id=item.matched_pair_id,
        stratum_id=item.stratum_id,
        treatment_cell_id=item.treatment_cell_id,
        is_member=item.is_member,
        target_token_count=len(values),
        mean_target_log_probability=fmean(values),
        total_target_log_probability=total,
        target_negative_log_likelihood=-fmean(values),
        min_k_10_mean_log_probability=_min_k(values, 0.10),
        min_k_20_mean_log_probability=_min_k(values, 0.20),
        min_k_plus_plus_10=_min_k(standardized_values, 0.10),
        min_k_plus_plus_20=_min_k(standardized_values, 0.20),
        zlib_bytes=len(zlib.compress(item.target_response.encode("utf-8"), level=9)),
        token_scores=tuple(token_rows),
    )


def score_items(
    *,
    model: Any,
    tokenizer: Any,
    torch: Any,
    device: str,
    model_run_id: str,
    checkpoint_id: str,
    items: Iterable[StudyItem],
    audits: Iterable[TokenizationAudit],
) -> tuple[ItemScore, ...]:
    audit_by_item = {audit.item_id: audit for audit in audits}
    rows = tuple(
        score_item(
            model=model,
            tokenizer=tokenizer,
            torch=torch,
            device=device,
            model_run_id=model_run_id,
            checkpoint_id=checkpoint_id,
            item=item,
            audit=audit_by_item[item.item_id],
        )
        for item in items
    )
    if len(rows) != len(audit_by_item):
        raise ScoringError("items and tokenization audits must have identical identifiers")
    return rows
