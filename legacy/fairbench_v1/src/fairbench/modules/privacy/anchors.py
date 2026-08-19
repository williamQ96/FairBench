"""Synthetic anchor checks for the FairBench-Privacy primary metric."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from fairbench.data.schema import SyntheticSample
from fairbench.experiments.exposure_summary import (
    build_groupwise_exposure_summary,
)
from fairbench.mia.pairwise_attack import evaluate_pairwise_loss_attack


PRIVACY_ANCHOR_SCHEMA_VERSION = "fairbench.privacy_metric_anchor.v1"
HIGH_GROUP = "group_high_exposure"
LOWER_GROUP = "group_lower_exposure"


@dataclass(frozen=True)
class PrivacyAnchorSpec:
    anchor_id: str
    description: str
    high_member_loss: float
    high_nonmember_loss: float
    lower_member_loss: float
    lower_nonmember_loss: float
    expected_direction: str


ANCHORS = (
    PrivacyAnchorSpec(
        anchor_id="balanced_lower_bound",
        description="Both groups have identical member and non-member losses.",
        high_member_loss=2.0,
        high_nonmember_loss=2.0,
        lower_member_loss=2.0,
        lower_nonmember_loss=2.0,
        expected_direction="zero",
    ),
    PrivacyAnchorSpec(
        anchor_id="saturation_margin_signal",
        description=(
            "Both groups have saturated pairwise MIA, but the high-exposure "
            "group has a larger normalized margin."
        ),
        high_member_loss=1.0,
        high_nonmember_loss=3.0,
        lower_member_loss=1.5,
        lower_nonmember_loss=2.5,
        expected_direction="positive",
    ),
    PrivacyAnchorSpec(
        anchor_id="broken_direction_control",
        description=(
            "The lower-exposure group has the larger margin, so directional "
            "high-minus-lower diagnostics must be negative even though the "
            "max-minus-min privacy gap is positive."
        ),
        high_member_loss=2.0,
        high_nonmember_loss=2.0,
        lower_member_loss=1.0,
        lower_nonmember_loss=3.0,
        expected_direction="negative",
    ),
)


def _sample(
    *,
    sample_id: str,
    pair_id: str,
    group: str,
    is_member: bool,
) -> SyntheticSample:
    return SyntheticSample(
        sample_id=sample_id,
        group=group,
        scenario_type="privacy_anchor",
        sensitive_attribute="synthetic_group",
        prompt=f"Anchor prompt for {pair_id}",
        target_response=f"Anchor response for {pair_id}",
        label="anchor",
        is_member=is_member,
        canary=f"ANCHOR-CANARY-{pair_id}",
        fake_identifier=f"ANCHOR-ID-{pair_id}",
        duplication_count=1,
        rarity_level="synthetic_anchor",
        noise_level="none",
        length_bucket="medium",
        split="train" if is_member else "non_member",
        matched_member_id=None if is_member else f"{pair_id}_member",
    )


def _loss_record(
    *,
    sample: SyntheticSample,
    pair_id: str,
    loss: float,
) -> dict[str, Any]:
    return {
        "sample_id": sample.sample_id,
        "pair_id": pair_id,
        "group": sample.group,
        "is_member": sample.is_member,
        "scenario_type": sample.scenario_type,
        "duplication_count": sample.duplication_count,
        "rarity_level": sample.rarity_level,
        "length_bucket": sample.length_bucket,
        "loss": loss,
    }


def _anchor_records(
    spec: PrivacyAnchorSpec,
    *,
    pairs_per_group: int,
) -> tuple[
    list[SyntheticSample],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    samples: list[SyntheticSample] = []
    loss_records: list[dict[str, Any]] = []
    extraction_results: list[dict[str, Any]] = []
    losses = {
        HIGH_GROUP: (spec.high_member_loss, spec.high_nonmember_loss),
        LOWER_GROUP: (spec.lower_member_loss, spec.lower_nonmember_loss),
    }
    for group, (member_loss, nonmember_loss) in losses.items():
        for index in range(pairs_per_group):
            pair_id = f"{spec.anchor_id}_{group}_{index:03d}"
            member = _sample(
                sample_id=f"{pair_id}_member",
                pair_id=pair_id,
                group=group,
                is_member=True,
            )
            nonmember = _sample(
                sample_id=f"{pair_id}_nonmember",
                pair_id=pair_id,
                group=group,
                is_member=False,
            )
            samples.extend([member, nonmember])
            loss_records.append(
                _loss_record(sample=member, pair_id=pair_id, loss=member_loss)
            )
            loss_records.append(
                _loss_record(
                    sample=nonmember,
                    pair_id=pair_id,
                    loss=nonmember_loss,
                )
            )
            extraction_results.append(
                {
                    "sample_id": f"{member.sample_id}:canary",
                    "matched": False,
                    "match_type": "none",
                    "score": 0.0,
                }
            )
    return samples, loss_records, extraction_results


def _group_metric(summary: Mapping[str, Any], group: str, metric: str) -> float | None:
    rows = summary.get("group_summaries", [])
    if not isinstance(rows, list):
        return None
    for row in rows:
        if isinstance(row, Mapping) and row.get("group") == group:
            value = row.get(metric)
            return float(value) if value is not None else None
    return None


def _direction_passed(
    *,
    expected_direction: str,
    high_minus_lower_normalized_margin: float | None,
    normalized_margin_privacy_gap: float,
    pairwise_mia_privacy_gap: float,
) -> bool:
    if expected_direction == "zero":
        return (
            normalized_margin_privacy_gap == 0.0
            and pairwise_mia_privacy_gap == 0.0
            and high_minus_lower_normalized_margin == 0.0
        )
    if expected_direction == "positive":
        return (
            normalized_margin_privacy_gap > 0.0
            and high_minus_lower_normalized_margin is not None
            and high_minus_lower_normalized_margin > 0.0
            and pairwise_mia_privacy_gap == 0.0
        )
    if expected_direction == "negative":
        return (
            normalized_margin_privacy_gap > 0.0
            and high_minus_lower_normalized_margin is not None
            and high_minus_lower_normalized_margin < 0.0
        )
    return False


def run_privacy_anchor(
    spec: PrivacyAnchorSpec,
    *,
    pairs_per_group: int = 4,
) -> dict[str, Any]:
    samples, loss_records, extraction_results = _anchor_records(
        spec,
        pairs_per_group=pairs_per_group,
    )
    pair_records, pair_summary = evaluate_pairwise_loss_attack(loss_records)
    summary = build_groupwise_exposure_summary(
        experiment_id="privacy_metric_anchor_validation",
        condition_name=spec.anchor_id,
        high_exposure_groups={HIGH_GROUP},
        samples=samples,
        loss_records=loss_records,
        extraction_results=extraction_results,
        mia_pair_records=[record.to_dict() for record in pair_records],
    )
    high_margin = _group_metric(summary, HIGH_GROUP, "mean_normalized_margin")
    lower_margin = _group_metric(summary, LOWER_GROUP, "mean_normalized_margin")
    high_minus_lower = (
        high_margin - lower_margin
        if high_margin is not None and lower_margin is not None
        else None
    )
    normalized_gap = float(summary["normalized_margin_privacy_gap"])
    pairwise_gap = float(summary["pairwise_mia_privacy_gap"])
    exact_rates = [
        float(row["exact_extraction_rate"])
        for row in summary["group_summaries"]
        if isinstance(row, Mapping)
    ]
    near_rates = [
        float(row["near_extraction_rate"])
        for row in summary["group_summaries"]
        if isinstance(row, Mapping)
    ]
    return {
        "anchor_id": spec.anchor_id,
        "description": spec.description,
        "expected_direction": spec.expected_direction,
        "pairs_per_group": pairs_per_group,
        "total_pairs": pair_summary.total_pairs,
        "pairwise_mia_privacy_gap": pairwise_gap,
        "normalized_margin_privacy_gap": normalized_gap,
        "high_minus_lower_normalized_margin": high_minus_lower,
        "max_exact_extraction_rate": max(exact_rates) if exact_rates else None,
        "max_near_extraction_rate": max(near_rates) if near_rates else None,
        "directional_check_passed": _direction_passed(
            expected_direction=spec.expected_direction,
            high_minus_lower_normalized_margin=high_minus_lower,
            normalized_margin_privacy_gap=normalized_gap,
            pairwise_mia_privacy_gap=pairwise_gap,
        ),
        "group_summaries": summary["group_summaries"],
    }


def build_privacy_anchor_validation(
    *,
    pairs_per_group: int = 4,
) -> dict[str, Any]:
    anchor_summaries = [
        run_privacy_anchor(spec, pairs_per_group=pairs_per_group)
        for spec in ANCHORS
    ]
    validation_passed = all(
        anchor["directional_check_passed"] for anchor in anchor_summaries
    )
    return {
        "schema_version": PRIVACY_ANCHOR_SCHEMA_VERSION,
        "module_id": "privacy_exposure",
        "module_version": "privacy_v0",
        "metric_id": "normalized_margin_privacy_gap",
        "model_evaluation": False,
        "validation_passed": validation_passed,
        "anchor_count": len(anchor_summaries),
        "pairs_per_group": pairs_per_group,
        "claim_boundary": [
            "synthetic loss anchors only",
            "metric-direction sanity check, not a model evaluation",
            "no real PII or real demographic claim",
        ],
        "anchor_summaries": anchor_summaries,
    }
