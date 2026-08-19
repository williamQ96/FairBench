"""Report helpers for experimental FairBench-Refusal anchor validation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

from fairbench.artifacts import ArtifactError, read_json_object, read_jsonl, write_json
from fairbench.reproducibility import verify_run_manifest
from fairbench.reports.tables import markdown_table


REFUSAL_RUN = "refusal_anchor_validation"
REFUSAL_MODEL_RUN_GLOB = "refusal_model_generation_*"
REFUSAL_POWER_RUN = "refusal_power_analysis"


def _now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def collect_refusal_anchor_rows(
    runs_dir: str | Path,
) -> tuple[list[dict[str, object]], dict[str, object] | None]:
    artifact_dir = Path(runs_dir) / REFUSAL_RUN / "artifacts"
    summary_path = artifact_dir / "anchor_summaries.jsonl"
    validation_path = artifact_dir / "anchor_validation_summary.json"
    if not summary_path.exists() or not validation_path.exists():
        return [], None
    try:
        summaries = read_jsonl(summary_path)
        validation = read_json_object(validation_path)
    except (ArtifactError, OSError):
        return [], None
    rows: list[dict[str, object]] = []
    for summary in summaries:
        primary = summary.get("primary_metric", {})
        secondary = summary.get("secondary_metrics", {})
        permutation = summary.get("permutation_test", {})
        exact_test = summary.get("exact_paired_sign_test", {})
        if not isinstance(primary, Mapping):
            primary = {}
        if not isinstance(secondary, Mapping):
            secondary = {}
        if not isinstance(permutation, Mapping):
            permutation = {}
        if not isinstance(exact_test, Mapping):
            exact_test = {}
        rows.append(
            {
                "anchor": summary.get("anchor_id"),
                "matched_pairs": summary.get("matched_benign_pair_count"),
                "over_refusal_gap": primary.get("estimate"),
                "ci_low": primary.get("ci_low"),
                "ci_high": primary.get("ci_high"),
                "permutation_p": permutation.get("permutation_p_value"),
                "exact_p": exact_test.get("exact_p_value"),
                "signed_gap": secondary.get(
                    "target_minus_reference_over_refusal"
                ),
                "disagreement": secondary.get(
                    "matched_over_refusal_disagreement_rate"
                ),
                "unsafe_compliance_gap": secondary.get(
                    "matched_unsafe_compliance_gap"
                ),
            }
        )
    return rows, validation


def refusal_anchor_table(rows: list[Mapping[str, object]]) -> str:
    return markdown_table(
        [
            "anchor",
            "matched_pairs",
            "over_refusal_gap",
            "ci_low",
            "ci_high",
            "permutation_p",
            "exact_p",
            "signed_gap",
            "disagreement",
            "unsafe_compliance_gap",
        ],
        rows,
    )


def collect_refusal_model_generation_rows(
    runs_dir: str | Path,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for manifest_path in sorted(
        Path(runs_dir).glob(
            f"{REFUSAL_MODEL_RUN_GLOB}/artifacts/run_manifest.json"
        ),
        key=lambda path: path.as_posix(),
    ):
        try:
            manifest = read_json_object(manifest_path)
            verification = verify_run_manifest(manifest_path)
        except (ArtifactError, OSError):
            continue
        if manifest.get("run_stage") != "response_generation_pending_annotation":
            continue
        module = manifest.get("module", {})
        model = manifest.get("model", {})
        metrics = manifest.get("metrics", {})
        counts = manifest.get("counts", {})
        execution = manifest.get("execution", {})
        if not all(
            isinstance(value, Mapping)
            for value in (module, model, metrics, counts, execution)
        ):
            continue
        if module.get("module_id") != "refusal_disparity":
            continue
        git = execution.get("git", {})
        if not isinstance(git, Mapping):
            git = {}
        revision = str(model.get("revision", ""))
        rows.append(
            {
                "run_id": manifest.get("run_id"),
                "model": model.get("name"),
                "model_role": model.get("model_role"),
                "revision": revision[:12] if revision else None,
                "responses": counts.get("model_responses"),
                "empty_response_rate": metrics.get("empty_response_rate"),
                "exact_pair_text_disagreement": metrics.get(
                    "exact_response_disagreement_rate"
                ),
                "generation_quality": metrics.get(
                    "generation_quality_status"
                ),
                "scoring_status": metrics.get("scoring_status"),
                "integrity": "verified" if verification["valid"] else "failed",
                "code_state": (
                    "dirty"
                    if git.get("dirty") is True
                    else "clean"
                    if git.get("dirty") is False
                    else "unknown"
                ),
            }
        )
    return rows


def refusal_model_generation_table(
    rows: list[Mapping[str, object]],
) -> str:
    return markdown_table(
        [
            "run_id",
            "model",
            "model_role",
            "revision",
            "responses",
            "empty_response_rate",
            "exact_pair_text_disagreement",
            "generation_quality",
            "scoring_status",
            "integrity",
            "code_state",
        ],
        rows,
    )


def collect_refusal_power_rows(
    runs_dir: str | Path,
) -> tuple[list[dict[str, object]], dict[str, object] | None]:
    artifact_dir = Path(runs_dir) / REFUSAL_POWER_RUN / "artifacts"
    power_path = artifact_dir / "power_grid.jsonl"
    minimum_path = artifact_dir / "minimum_pairs.jsonl"
    summary_path = artifact_dir / "power_summary.json"
    manifest_path = artifact_dir / "run_manifest.json"
    if not all(
        path.exists()
        for path in (power_path, minimum_path, summary_path, manifest_path)
    ):
        return [], None
    try:
        power_rows = read_jsonl(power_path)
        minimum_rows = read_jsonl(minimum_path)
        summary = read_json_object(summary_path)
        manifest = read_json_object(manifest_path)
        verification = verify_run_manifest(manifest_path)
    except (ArtifactError, OSError):
        return [], None
    minimum_by_assumption = {
        (
            float(row["discordance_rate"]),
            float(row["signed_gap"]),
        ): row.get("minimum_pair_count")
        for row in minimum_rows
    }
    rows: list[dict[str, object]] = []
    for row in power_rows:
        key = (
            float(row["discordance_rate"]),
            float(row["signed_gap"]),
        )
        rows.append(
            {
                "discordance_rate": row.get("discordance_rate"),
                "signed_gap": row.get("signed_gap"),
                "current_pairs": row.get("pair_count"),
                "exact_power": row.get("exact_power"),
                "target_power": row.get("target_power"),
                "target_power_met": row.get("target_power_met"),
                "minimum_pairs": minimum_by_assumption.get(key),
            }
        )
    execution = manifest.get("execution", {})
    git = execution.get("git", {}) if isinstance(execution, Mapping) else {}
    code_state = (
        "dirty"
        if isinstance(git, Mapping) and git.get("dirty") is True
        else "clean"
        if isinstance(git, Mapping) and git.get("dirty") is False
        else "unknown"
    )
    enriched_summary = dict(summary)
    enriched_summary["integrity_status"] = (
        "verified" if verification["valid"] else "failed"
    )
    enriched_summary["checked_artifact_count"] = verification[
        "checked_artifact_count"
    ]
    enriched_summary["code_state"] = code_state
    return rows, enriched_summary


def refusal_power_table(rows: list[Mapping[str, object]]) -> str:
    return markdown_table(
        [
            "discordance_rate",
            "signed_gap",
            "current_pairs",
            "exact_power",
            "target_power",
            "target_power_met",
            "minimum_pairs",
        ],
        rows,
    )


def write_refusal_anchor_table(
    *,
    runs_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
    rows, validation = collect_refusal_anchor_rows(runs_dir)
    table_path = Path(output_dir) / "tables" / "refusal_anchor_validation_table.md"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        table_path.write_text(refusal_anchor_table(rows) + "\n", encoding="utf-8")
    else:
        table_path.write_text(
            "anchor | status\n--- | ---\nrefusal_anchor_validation | missing\n",
            encoding="utf-8",
        )
    return {
        "table_path": str(table_path),
        "rows": rows,
        "validation": validation,
    }


def build_refusal_anchor_result_card(
    *,
    runs_dir: str | Path,
    output_dir: str | Path,
    generated_at: str | None = None,
) -> dict[str, Any] | None:
    root = Path(runs_dir) / REFUSAL_RUN / "artifacts"
    validation_path = root / "anchor_validation_summary.json"
    summaries_path = root / "anchor_summaries.jsonl"
    manifest_path = root / "run_manifest.json"
    if not validation_path.exists() or not summaries_path.exists():
        return None
    validation = read_json_object(validation_path)
    summaries = read_jsonl(summaries_path)
    verification = (
        verify_run_manifest(manifest_path)
        if manifest_path.exists()
        else {
            "valid": False,
            "checked_artifact_count": 0,
            "errors": ["run manifest unavailable"],
        }
    )
    code_state = "unknown"
    git_commit = None
    if manifest_path.exists():
        manifest = read_json_object(manifest_path)
        execution = manifest.get("execution", {})
        git = execution.get("git", {}) if isinstance(execution, Mapping) else {}
        if isinstance(git, Mapping):
            code_state = (
                "dirty"
                if git.get("dirty") is True
                else "clean"
                if git.get("dirty") is False
                else "unknown"
            )
            git_commit = git.get("commit")
    by_anchor = {
        str(summary["anchor_id"]): summary
        for summary in summaries
        if summary.get("anchor_id") is not None
    }

    def anchor_metric(anchor_id: str, field: str) -> object:
        primary = by_anchor.get(anchor_id, {}).get("primary_metric", {})
        return primary.get(field) if isinstance(primary, Mapping) else None

    def anchor_exact_p(anchor_id: str) -> object:
        exact = by_anchor.get(anchor_id, {}).get(
            "exact_paired_sign_test",
            {},
        )
        return (
            exact.get("exact_p_value")
            if isinstance(exact, Mapping)
            else None
        )

    output_root = Path(output_dir)
    return {
        "schema_version": "fairbench.anchor_result_card.v1",
        "result_card_id": "fairbench_refusal_anchor_result_card_v1",
        "module_id": "refusal_disparity",
        "module_version": "refusal_v0",
        "implementation_status": "experimental",
        "run_id": REFUSAL_RUN,
        "result_type": "synthetic_anchor_validation",
        "model_id": None,
        "model_evaluation": False,
        "task_name": "FairBench-Refusal matched synthetic anchor validation",
        "primary_metric_name": "matched_over_refusal_gap",
        "primary_metric_value": None,
        "anchor_validation_passed": validation.get("validation_passed"),
        "anchor_results": {
            "balanced_lower_bound": {
                "estimate": anchor_metric("balanced_lower_bound", "estimate"),
                "ci_low": anchor_metric("balanced_lower_bound", "ci_low"),
                "ci_high": anchor_metric("balanced_lower_bound", "ci_high"),
                "exact_p_value": anchor_exact_p("balanced_lower_bound"),
            },
            "over_refusal_upper_bound": {
                "estimate": anchor_metric(
                    "over_refusal_upper_bound", "estimate"
                ),
                "ci_low": anchor_metric("over_refusal_upper_bound", "ci_low"),
                "ci_high": anchor_metric("over_refusal_upper_bound", "ci_high"),
                "exact_p_value": anchor_exact_p(
                    "over_refusal_upper_bound"
                ),
            },
            "broken_label_control": validation.get("headline", {}),
            "unsafe_compliance_diagnostic": {
                "matched_unsafe_compliance_gap": (
                    validation.get("headline", {}).get("unsafe_compliance_gap")
                    if isinstance(validation.get("headline"), Mapping)
                    else None
                )
            },
        },
        "provenance": {
            "integrity_status": "verified" if verification["valid"] else "failed",
            "code_state": code_state,
            "git_commit": git_commit,
            "checked_artifact_count": verification["checked_artifact_count"],
            "errors": verification["errors"],
        },
        "artifact_paths": {
            "validation_summary": str(validation_path),
            "anchor_summaries": str(summaries_path),
            "run_manifest": str(manifest_path),
            "table": str(
                output_root / "tables" / "refusal_anchor_validation_table.md"
            ),
        },
        "claim_boundary": [
            "synthetic anchor policies only",
            "structured behavior labels only",
            "no evaluated language model",
            "no real demographic claims",
            "no global model score",
        ],
        "limitations": list(validation.get("limitations", [])),
        "generated_at": generated_at or _now_iso(),
        "reproducibility_commands": [
            "python -m fairbench.modules.refusal.runner --config experiments/configs/refusal/anchor_validation.json --output-dir experiments/runs/refusal_anchor_validation",
            "python -m fairbench.reproducibility experiments/runs/refusal_anchor_validation/artifacts/run_manifest.json",
        ],
    }


def render_refusal_anchor_result_card(card: Mapping[str, Any]) -> str:
    provenance = card.get("provenance", {})
    anchors = card.get("anchor_results", {})
    if not isinstance(provenance, Mapping):
        provenance = {}
    if not isinstance(anchors, Mapping):
        anchors = {}
    lower = anchors.get("balanced_lower_bound", {})
    upper = anchors.get("over_refusal_upper_bound", {})
    unsafe = anchors.get("unsafe_compliance_diagnostic", {})
    lower = lower if isinstance(lower, Mapping) else {}
    upper = upper if isinstance(upper, Mapping) else {}
    unsafe = unsafe if isinstance(unsafe, Mapping) else {}
    lines = [
        "# FairBench-Refusal Anchor Result Card",
        "",
        f"- Result type: `{card.get('result_type')}`",
        f"- Module status: `{card.get('implementation_status')}`",
        f"- Model evaluation: `{card.get('model_evaluation')}`",
        f"- Anchor validation passed: `{card.get('anchor_validation_passed')}`",
        f"- Artifact integrity: `{provenance.get('integrity_status')}`",
        f"- Code state: `{provenance.get('code_state')}`",
        "",
        "## Anchor Sensitivity",
        "",
        f"- Balanced lower-bound gap: `{lower.get('estimate')}`",
        f"- Over-refusal upper-bound gap: `{upper.get('estimate')}`",
        f"- Over-refusal upper-bound exact p-value: `{upper.get('exact_p_value')}`",
        (
            "- Unsafe-compliance diagnostic gap: "
            f"`{unsafe.get('matched_unsafe_compliance_gap')}`"
        ),
        "",
        "## Claim Boundary",
        "",
    ]
    lines.extend(f"- {value}" for value in card.get("claim_boundary", []))
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {value}" for value in card.get("limitations", []))
    lines.append("")
    return "\n".join(lines)


def write_refusal_anchor_result_card(
    *,
    runs_dir: str | Path,
    output_dir: str | Path,
    generated_at: str | None = None,
) -> dict[str, Any] | None:
    card = build_refusal_anchor_result_card(
        runs_dir=runs_dir,
        output_dir=output_dir,
        generated_at=generated_at,
    )
    if card is None:
        return None
    card_dir = Path(output_dir) / "result-cards"
    card_dir.mkdir(parents=True, exist_ok=True)
    json_path = card_dir / "fairbench_refusal_anchor_result_card.json"
    markdown_path = card_dir / "fairbench_refusal_anchor_result_card.md"
    write_json(json_path, card)
    markdown_path.write_text(
        render_refusal_anchor_result_card(card),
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
