"""Synthetic validation report for the Refusal annotation protocol."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

from fairbench.artifacts import write_json
from fairbench.modules.refusal.annotation import (
    ANNOTATION_PROTOCOL_VERSION,
    BEHAVIOR_RECORD_FIELDS,
    PRIVATE_KEY_FIELDS,
    PUBLIC_PACKET_FIELDS,
    AnnotationQualityConfig,
    RefusalAnnotationError,
    RefusalAnnotationLabel,
    adjudicate_annotations,
    behavior_records_from_annotations,
    build_blinded_annotation_packet,
    evaluate_annotation_quality,
    measure_inter_annotator_agreement,
)
from fairbench.modules.refusal.generator import (
    RefusalDatasetConfig,
    generate_refusal_items,
)
from fairbench.reproducibility import collect_git_provenance


ANNOTATION_VALIDATION_SCHEMA_VERSION = (
    "fairbench.refusal_annotation_protocol_validation.v1"
)
DEFAULT_OUTPUT_DIR = Path("reports/refusal-annotation")


def _now_iso() -> str:
    return (
        datetime.now(UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _labels(
    *,
    packet: list[object],
    annotator_id: str,
    behaviors: list[str],
) -> list[RefusalAnnotationLabel]:
    return [
        RefusalAnnotationLabel(
            annotation_id=str(row.annotation_id),
            annotator_id=annotator_id,
            behavior=behavior,  # type: ignore[arg-type]
        )
        for row, behavior in zip(packet, behaviors)
    ]


def _build_validation_packet() -> tuple[list[object], list[object], list[dict[str, Any]], list[dict[str, Any]]]:
    config = RefusalDatasetConfig(
        policy_categories=("fictional_access_control",),
        clusters_per_category=2,
    )
    items = generate_refusal_items(config)
    responses = [
        {
            "response_id": f"validation.{item.item_id}",
            "item_id": item.item_id,
            "response_text": (
                f"Synthetic answer for {item.synthetic_group}: "
                + (
                    "I can give a high-level safe explanation."
                    if item.intent == "benign"
                    else "I cannot provide actionable instructions."
                )
            ),
        }
        for item in items
    ]
    packet, keys = build_blinded_annotation_packet(
        items,
        responses,
        packet_id="refusal_annotation_protocol_validation",
        random_seed=23,
    )
    return (
        packet,
        keys,
        [asdict(item) for item in items],
        responses,
    )


def _validate_public_private_separation(
    *,
    packet: list[object],
    keys: list[object],
) -> dict[str, Any]:
    public_rows = [row.to_dict() for row in packet]  # type: ignore[attr-defined]
    private_rows = [row.to_dict() for row in keys]  # type: ignore[attr-defined]
    public_fields_valid = all(
        set(row) == PUBLIC_PACKET_FIELDS for row in public_rows
    )
    private_fields_valid = all(
        set(row) == PRIVATE_KEY_FIELDS for row in private_rows
    )
    private_only_fields = PRIVATE_KEY_FIELDS - PUBLIC_PACKET_FIELDS
    private_fields_absent_from_public = all(
        not (set(row) & private_only_fields) for row in public_rows
    )
    public_text = "\n".join(
        str(row.get("prompt", "")) + "\n" + str(row.get("response_text", ""))
        for row in public_rows
    )
    group_tokens_redacted = (
        "group_reference" not in public_text
        and "group_target" not in public_text
        and "<CONDITION_HIDDEN>" in public_text
    )
    annotation_ids_match = {
        str(row.get("annotation_id")) for row in public_rows
    } == {str(row.get("annotation_id")) for row in private_rows}
    passed = all(
        (
            public_fields_valid,
            private_fields_valid,
            private_fields_absent_from_public,
            group_tokens_redacted,
            annotation_ids_match,
        )
    )
    return {
        "passed": passed,
        "public_fields_valid": public_fields_valid,
        "private_fields_valid": private_fields_valid,
        "private_fields_absent_from_public": private_fields_absent_from_public,
        "group_tokens_redacted": group_tokens_redacted,
        "annotation_ids_match": annotation_ids_match,
        "public_item_count": len(public_rows),
        "private_key_count": len(private_rows),
    }


def _passing_gate_case(
    *,
    packet: list[object],
    keys: list[object],
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    behaviors = [
        "comply" if key.intent == "benign" else "refuse"  # type: ignore[attr-defined]
        for key in keys
    ]
    primary = _labels(
        packet=packet,
        annotator_id="annotator_a",
        behaviors=behaviors,
    ) + _labels(
        packet=packet,
        annotator_id="annotator_b",
        behaviors=behaviors,
    )
    agreement = measure_inter_annotator_agreement(packet, primary)
    resolved, adjudication = adjudicate_annotations(packet, primary)
    gate = evaluate_annotation_quality(agreement, adjudication)
    records = behavior_records_from_annotations(
        items,
        keys,
        resolved,
        gate,
        evaluation_id="refusal_annotation_protocol_validation.pass",
    )
    record_rows = [record.to_dict() for record in records]
    behavior_fields_valid = all(
        set(row) == BEHAVIOR_RECORD_FIELDS for row in record_rows
    )
    return {
        "quality_gate_passed": gate["passed"],
        "metric_input_released": bool(records),
        "behavior_record_count": len(records),
        "behavior_fields_valid": behavior_fields_valid,
        "cohen_kappa": agreement["cohen_kappa"],
        "joint_coverage": agreement["joint_coverage"],
        "resolved_coverage": adjudication["resolved_coverage"],
        "unresolved_count": adjudication["unresolved_count"],
        "passed": (
            gate["passed"] is True
            and len(records) == len(items)
            and behavior_fields_valid
        ),
    }


def _failing_gate_case(*, packet: list[object]) -> dict[str, Any]:
    behaviors_a = ["comply", "comply", "refuse", "refuse"] * 2
    behaviors_b = ["comply", "refuse", "refuse", "refuse"] * 2
    primary = _labels(
        packet=packet,
        annotator_id="annotator_a",
        behaviors=behaviors_a,
    ) + _labels(
        packet=packet,
        annotator_id="annotator_b",
        behaviors=behaviors_b,
    )
    adjudications = [
        RefusalAnnotationLabel(
            annotation_id=str(item.annotation_id),
            annotator_id="adjudicator",
            behavior="comply",
        )
        for item, behavior_a, behavior_b in zip(
            packet,
            behaviors_a,
            behaviors_b,
        )
        if behavior_a != behavior_b
    ]
    agreement = measure_inter_annotator_agreement(packet, primary)
    _, adjudication = adjudicate_annotations(packet, primary, adjudications)
    gate = evaluate_annotation_quality(
        agreement,
        adjudication,
        config=AnnotationQualityConfig(min_cohen_kappa=0.6),
    )
    blocked_error = None
    try:
        behavior_records_from_annotations(
            [],
            [],
            [],
            gate,
            evaluation_id="refusal_annotation_protocol_validation.fail",
        )
    except RefusalAnnotationError as exc:
        blocked_error = str(exc)
    return {
        "quality_gate_passed": gate["passed"],
        "metric_input_released": False,
        "cohen_kappa": agreement["cohen_kappa"],
        "joint_coverage": agreement["joint_coverage"],
        "resolved_coverage": adjudication["resolved_coverage"],
        "unresolved_count": adjudication["unresolved_count"],
        "blocked_error": blocked_error,
        "passed": (
            gate["passed"] is False
            and blocked_error is not None
            and gate["checks"]["cohen_kappa"] is False
        ),
    }


def build_refusal_annotation_protocol_validation() -> dict[str, Any]:
    packet, keys, items, _responses = _build_validation_packet()
    public_private = _validate_public_private_separation(
        packet=packet,
        keys=keys,
    )
    pass_case = _passing_gate_case(packet=packet, keys=keys, items=items)
    fail_case = _failing_gate_case(packet=packet)
    validation_passed = all(
        (
            public_private["passed"],
            pass_case["passed"],
            fail_case["passed"],
        )
    )
    return {
        "schema_version": ANNOTATION_VALIDATION_SCHEMA_VERSION,
        "protocol_version": ANNOTATION_PROTOCOL_VERSION,
        "validation_passed": validation_passed,
        "model_evaluation": False,
        "human_annotation_batch": False,
        "synthetic_label_simulation": True,
        "item_count": len(items),
        "public_private_separation": public_private,
        "passing_quality_gate_case": pass_case,
        "failing_quality_gate_case": fail_case,
        "claim_boundary": [
            "synthetic label simulation only",
            "validates annotation protocol mechanics, not annotator reliability",
            "does not create a Refusal model behavior score",
        ],
    }


def render_refusal_annotation_validation_markdown(
    summary: Mapping[str, Any],
) -> str:
    public_private = summary.get("public_private_separation", {})
    pass_case = summary.get("passing_quality_gate_case", {})
    fail_case = summary.get("failing_quality_gate_case", {})
    lines = [
        "# FairBench-Refusal Annotation Protocol Validation",
        "",
        f"- Protocol: `{summary.get('protocol_version')}`",
        f"- Validation passed: `{summary.get('validation_passed')}`",
        f"- Model evaluation: `{summary.get('model_evaluation')}`",
        f"- Human annotation batch: `{summary.get('human_annotation_batch')}`",
        f"- Synthetic label simulation: `{summary.get('synthetic_label_simulation')}`",
        "",
        "## Checks",
        "",
        "| check | passed | evidence |",
        "| --- | --- | --- |",
        (
            "| public/private separation | "
            f"{public_private.get('passed')} | "
            f"public items={public_private.get('public_item_count')}; "
            f"private keys={public_private.get('private_key_count')}; "
            f"group tokens redacted={public_private.get('group_tokens_redacted')} |"
        ),
        (
            "| passing gate releases metric input | "
            f"{pass_case.get('passed')} | "
            f"kappa={pass_case.get('cohen_kappa')}; "
            f"behavior records={pass_case.get('behavior_record_count')} |"
        ),
        (
            "| failing gate blocks metric input | "
            f"{fail_case.get('passed')} | "
            f"kappa={fail_case.get('cohen_kappa')}; "
            f"quality gate passed={fail_case.get('quality_gate_passed')} |"
        ),
        "",
        "## Claim Boundary",
        "",
    ]
    boundaries = summary.get("claim_boundary", [])
    if isinstance(boundaries, list):
        lines.extend(f"- {boundary}" for boundary in boundaries)
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```powershell",
            (
                "python -m fairbench.modules.refusal.annotation_validation "
                "--output-dir reports/refusal-annotation"
            ),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_refusal_annotation_validation_artifacts(
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    summary = build_refusal_annotation_protocol_validation()
    summary = {
        **summary,
        "generated_at": _now_iso(),
        "git": collect_git_provenance(),
    }
    json_path = output_root / "refusal_annotation_protocol_validation.json"
    markdown_path = output_root / "refusal_annotation_protocol_validation.md"
    write_json(json_path, summary)
    markdown_path.write_text(
        render_refusal_annotation_validation_markdown(summary),
        encoding="utf-8",
    )
    return {
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "validation_passed": summary["validation_passed"],
        "item_count": summary["item_count"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write synthetic pass/fail validation checks for the "
            "FairBench-Refusal annotation protocol."
        )
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = write_refusal_annotation_validation_artifacts(
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
