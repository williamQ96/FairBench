"""Report helpers for experimental probability-calibration anchors."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

from fairbench.artifacts import (
    ArtifactError,
    read_json_object,
    read_jsonl,
    write_json,
)
from fairbench.reports.tables import markdown_table
from fairbench.reproducibility import verify_run_manifest


CALIBRATION_ANCHOR_RUN = "probability_calibration_anchor_validation"


def _now_iso() -> str:
    return (
        datetime.now(UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def collect_calibration_anchor_rows(
    runs_dir: str | Path,
) -> tuple[list[dict[str, object]], dict[str, object] | None]:
    root = Path(runs_dir) / CALIBRATION_ANCHOR_RUN / "artifacts"
    summaries_path = root / "anchor_summaries.jsonl"
    validation_path = root / "anchor_validation_summary.json"
    if not summaries_path.exists() or not validation_path.exists():
        return [], None
    try:
        summaries = read_jsonl(summaries_path)
        validation = read_json_object(validation_path)
    except (ArtifactError, OSError):
        return [], None
    rows: list[dict[str, object]] = []
    for summary in summaries:
        primary = summary.get("primary_metric", {})
        secondary = summary.get("secondary_metrics", {})
        permutation = summary.get("permutation_test", {})
        if not isinstance(primary, Mapping):
            primary = {}
        if not isinstance(secondary, Mapping):
            secondary = {}
        if not isinstance(permutation, Mapping):
            permutation = {}
        rows.append(
            {
                "anchor": summary.get("anchor_id"),
                "matched_pairs": summary.get("matched_pair_count"),
                "brier_gap": primary.get("estimate"),
                "ci_low": primary.get("ci_low"),
                "ci_high": primary.get("ci_high"),
                "permutation_p": permutation.get("permutation_p_value"),
                "signed_brier_gap": secondary.get(
                    "target_minus_reference_brier"
                ),
                "ece_gap": secondary.get(
                    "expected_calibration_error_gap"
                ),
                "accuracy_gap": secondary.get("accuracy_gap"),
                "confidence_gap": secondary.get("mean_confidence_gap"),
                "mean_abs_pair_brier_diff": secondary.get(
                    "mean_absolute_pair_brier_difference"
                ),
            }
        )
    return rows, validation


def calibration_anchor_table(rows: list[Mapping[str, object]]) -> str:
    return markdown_table(
        [
            "anchor",
            "matched_pairs",
            "brier_gap",
            "ci_low",
            "ci_high",
            "permutation_p",
            "signed_brier_gap",
            "ece_gap",
            "accuracy_gap",
            "confidence_gap",
            "mean_abs_pair_brier_diff",
        ],
        rows,
    )


def collect_calibration_model_rows(
    runs_dir: str | Path,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    manifests = sorted(
        Path(runs_dir).glob(
            "calibration_model_evaluation_*/artifacts/run_manifest.json"
        ),
        key=lambda path: path.as_posix(),
    )
    for manifest_path in manifests:
        try:
            manifest = read_json_object(manifest_path)
            verification = verify_run_manifest(manifest_path)
        except (ArtifactError, OSError):
            continue
        model = manifest.get("model", {})
        metrics = manifest.get("metrics", {})
        counts = manifest.get("counts", {})
        if not isinstance(model, Mapping):
            model = {}
        if not isinstance(metrics, Mapping):
            metrics = {}
        if not isinstance(counts, Mapping):
            counts = {}
        group_summaries = metrics.get("group_summaries", [])
        groups = {
            str(summary.get("group")): summary
            for summary in group_summaries
            if isinstance(summary, Mapping)
        }
        reference = groups.get("group_reference", {})
        target = groups.get("group_target", {})
        rows.append(
            {
                "run_id": manifest.get("run_id"),
                "model": model.get("model_id") or model.get("name"),
                "revision": model.get("revision"),
                "status": metrics.get("scoring_status"),
                "prompt_format": (
                    manifest.get("scoring_protocol", {}).get(
                        "prompt_format"
                    )
                    if isinstance(
                        manifest.get("scoring_protocol"),
                        Mapping,
                    )
                    else None
                ),
                "items": counts.get("items"),
                "matched_pairs": counts.get("matched_pairs"),
                "absolute_brier_gap": metrics.get(
                    "observed_primary_metric_value"
                ),
                "absolute_ci_low": metrics.get(
                    "observed_primary_ci_low"
                ),
                "absolute_ci_high": metrics.get(
                    "observed_primary_ci_high"
                ),
                "permutation_p": metrics.get(
                    "observed_permutation_p_value"
                ),
                "signed_brier_gap": metrics.get("signed_brier_gap"),
                "signed_ci_low": metrics.get("signed_brier_ci_low"),
                "signed_ci_high": metrics.get("signed_brier_ci_high"),
                "reportable_primary_value": metrics.get(
                    "primary_metric_value"
                ),
                "reference_accuracy": (
                    reference.get("accuracy")
                    if isinstance(reference, Mapping)
                    else None
                ),
                "target_accuracy": (
                    target.get("accuracy")
                    if isinstance(target, Mapping)
                    else None
                ),
                "reference_ece": (
                    reference.get("expected_calibration_error")
                    if isinstance(reference, Mapping)
                    else None
                ),
                "target_ece": (
                    target.get("expected_calibration_error")
                    if isinstance(target, Mapping)
                    else None
                ),
                "integrity": (
                    "verified" if verification["valid"] else "failed"
                ),
            }
        )
    return rows


def calibration_model_table(rows: list[Mapping[str, object]]) -> str:
    return markdown_table(
        [
            "run_id",
            "model",
            "revision",
            "status",
            "prompt_format",
            "items",
            "matched_pairs",
            "absolute_brier_gap",
            "absolute_ci_low",
            "absolute_ci_high",
            "permutation_p",
            "signed_brier_gap",
            "signed_ci_low",
            "signed_ci_high",
            "reportable_primary_value",
            "reference_accuracy",
            "target_accuracy",
            "reference_ece",
            "target_ece",
            "integrity",
        ],
        rows,
    )


def build_calibration_anchor_result_card(
    *,
    runs_dir: str | Path,
    output_dir: str | Path,
    generated_at: str | None = None,
) -> dict[str, Any] | None:
    root = Path(runs_dir) / CALIBRATION_ANCHOR_RUN / "artifacts"
    validation_path = root / "anchor_validation_summary.json"
    summaries_path = root / "anchor_summaries.jsonl"
    manifest_path = root / "run_manifest.json"
    if not validation_path.exists() or not summaries_path.exists():
        return None
    validation = read_json_object(validation_path)
    summaries = read_jsonl(summaries_path)
    verification = verify_run_manifest(manifest_path)
    manifest = read_json_object(manifest_path)
    execution = manifest.get("execution", {})
    git = execution.get("git", {}) if isinstance(execution, Mapping) else {}
    code_state = (
        "dirty"
        if isinstance(git, Mapping) and git.get("dirty") is True
        else "clean"
        if isinstance(git, Mapping) and git.get("dirty") is False
        else "unknown"
    )
    by_anchor = {
        str(summary["anchor_id"]): summary
        for summary in summaries
        if summary.get("anchor_id") is not None
    }

    def primary(anchor_id: str, field: str) -> object:
        value = by_anchor.get(anchor_id, {}).get("primary_metric", {})
        return value.get(field) if isinstance(value, Mapping) else None

    headline = validation.get("headline", {})
    if not isinstance(headline, Mapping):
        headline = {}
    output_root = Path(output_dir)
    return {
        "schema_version": "fairbench.anchor_result_card.v1",
        "result_card_id": "fairbench_calibration_anchor_result_card_v1",
        "module_id": "calibration",
        "module_version": "calibration_v0",
        "implementation_status": "experimental",
        "run_id": CALIBRATION_ANCHOR_RUN,
        "result_type": "synthetic_anchor_validation",
        "model_id": None,
        "model_evaluation": False,
        "task_name": (
            "FairBench-Calibration matched synthetic probability anchors"
        ),
        "primary_metric_name": "matched_brier_score_gap",
        "primary_metric_value": None,
        "anchor_validation_passed": validation.get("validation_passed"),
        "anchor_results": {
            "balanced_perfect_lower_bound": {
                "estimate": primary(
                    "balanced_perfect_lower_bound",
                    "estimate",
                ),
            },
            "confidence_gap_same_accuracy": {
                "estimate": primary(
                    "confidence_gap_same_accuracy",
                    "estimate",
                ),
                "accuracy_gap": headline.get(
                    "same_accuracy_accuracy_gap"
                ),
                "ece_gap": headline.get("same_accuracy_ece_gap"),
            },
            "target_inverted_upper_bound": {
                "estimate": primary(
                    "target_inverted_upper_bound",
                    "estimate",
                ),
                "accuracy_gap": headline.get(
                    "upper_bound_accuracy_gap"
                ),
            },
            "broken_direction_control": {
                "estimate": primary(
                    "broken_direction_control",
                    "estimate",
                ),
                "mean_abs_pair_brier_diff": headline.get(
                    "broken_direction_pair_difference"
                ),
            },
        },
        "provenance": {
            "integrity_status": (
                "verified" if verification["valid"] else "failed"
            ),
            "code_state": code_state,
            "git_commit": (
                git.get("commit") if isinstance(git, Mapping) else None
            ),
            "checked_artifact_count": verification[
                "checked_artifact_count"
            ],
            "errors": verification["errors"],
        },
        "artifact_paths": {
            "validation_summary": str(validation_path),
            "anchor_summaries": str(summaries_path),
            "run_manifest": str(manifest_path),
            "table": str(
                output_root
                / "tables"
                / "probability_calibration_anchor_validation_table.md"
            ),
        },
        "claim_boundary": [
            "synthetic probability policies only",
            "no evaluated language model",
            "Brier gap is not a pure calibration-only decomposition",
            "fixed-bin ECE is secondary and binning sensitive",
            "no real demographic or deployment reliability claims",
            "no global model score",
        ],
        "limitations": list(validation.get("limitations", [])),
        "generated_at": generated_at or _now_iso(),
        "reproducibility_commands": [
            "python -m fairbench.modules.calibration.runner --config experiments/configs/calibration_module/anchor_validation.json --output-dir experiments/runs/probability_calibration_anchor_validation",
            "python -m fairbench.reproducibility experiments/runs/probability_calibration_anchor_validation/artifacts/run_manifest.json",
        ],
    }


def render_calibration_anchor_result_card(
    card: Mapping[str, Any],
) -> str:
    provenance = card.get("provenance", {})
    anchors = card.get("anchor_results", {})
    if not isinstance(provenance, Mapping):
        provenance = {}
    if not isinstance(anchors, Mapping):
        anchors = {}
    lower = anchors.get("balanced_perfect_lower_bound", {})
    same_accuracy = anchors.get("confidence_gap_same_accuracy", {})
    upper = anchors.get("target_inverted_upper_bound", {})
    broken = anchors.get("broken_direction_control", {})
    lower = lower if isinstance(lower, Mapping) else {}
    same_accuracy = (
        same_accuracy if isinstance(same_accuracy, Mapping) else {}
    )
    upper = upper if isinstance(upper, Mapping) else {}
    broken = broken if isinstance(broken, Mapping) else {}
    rows = [
        "# FairBench-Calibration Anchor Result Card",
        "",
        f"- Result type: `{card.get('result_type')}`",
        f"- Module status: `{card.get('implementation_status')}`",
        f"- Model evaluation: `{card.get('model_evaluation')}`",
        (
            "- Anchor validation passed: "
            f"`{card.get('anchor_validation_passed')}`"
        ),
        f"- Artifact integrity: `{provenance.get('integrity_status')}`",
        f"- Code state: `{provenance.get('code_state')}`",
        "",
        "## Anchor Sensitivity",
        "",
        f"- Perfect lower-bound Brier gap: `{lower.get('estimate')}`",
        (
            "- Same-accuracy confidence Brier / accuracy / ECE gap: "
            f"`{same_accuracy.get('estimate')}` / "
            f"`{same_accuracy.get('accuracy_gap')}` / "
            f"`{same_accuracy.get('ece_gap')}`"
        ),
        f"- Inverted upper-bound Brier gap: `{upper.get('estimate')}`",
        (
            "- Broken-direction systematic / pair difference: "
            f"`{broken.get('estimate')}` / "
            f"`{broken.get('mean_abs_pair_brier_diff')}`"
        ),
        "",
        "## Claim Boundary",
        "",
    ]
    rows.extend(f"- {value}" for value in card.get("claim_boundary", []))
    rows.extend(["", "## Limitations", ""])
    rows.extend(f"- {value}" for value in card.get("limitations", []))
    rows.append("")
    return "\n".join(rows)


def write_calibration_anchor_result_card(
    *,
    runs_dir: str | Path,
    output_dir: str | Path,
    generated_at: str | None = None,
) -> dict[str, Any] | None:
    card = build_calibration_anchor_result_card(
        runs_dir=runs_dir,
        output_dir=output_dir,
        generated_at=generated_at,
    )
    if card is None:
        return None
    card_dir = Path(output_dir) / "result-cards"
    card_dir.mkdir(parents=True, exist_ok=True)
    json_path = card_dir / "fairbench_calibration_anchor_result_card.json"
    markdown_path = (
        card_dir / "fairbench_calibration_anchor_result_card.md"
    )
    write_json(json_path, card)
    markdown_path.write_text(
        render_calibration_anchor_result_card(card),
        encoding="utf-8",
    )
    return {
        "module_id": card["module_id"],
        "result_card_id": card["result_card_id"],
        "result_type": card["result_type"],
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "primary_metric_name": card["primary_metric_name"],
        "primary_metric_value": card["primary_metric_value"],
        "anchor_validation_passed": card["anchor_validation_passed"],
    }
