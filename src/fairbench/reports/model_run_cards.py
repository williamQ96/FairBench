"""Model-run cards and registry-aware diagnostic panels."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

from fairbench.artifacts import ArtifactError, read_json_object, write_json
from fairbench.modules.registry import load_module_registry, module_by_id
from fairbench.reproducibility import verify_run_manifest


MODEL_RUN_CARD_SCHEMA_VERSION = "fairbench.model_run_card.v1"
DIAGNOSTIC_PANEL_SCHEMA_VERSION = "fairbench.diagnostic_panel.v1"
PRIMARY_ROBUSTNESS_RUN = "groupwise_exposure_hard_pairs_multiseed_v1"


def _now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _artifact_from_manifest(
    manifest_path: Path,
    manifest: Mapping[str, Any],
    artifact_name: str,
) -> Path | None:
    inventory = manifest.get("artifact_inventory")
    if not isinstance(inventory, Mapping):
        return None
    record = inventory.get(artifact_name)
    if not isinstance(record, Mapping) or not isinstance(record.get("path"), str):
        return None
    path = Path(str(record["path"]))
    return path if path.is_absolute() else manifest_path.parent / path


def _groupwise_metrics(
    manifest_path: Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    path = _artifact_from_manifest(
        manifest_path,
        manifest,
        "groupwise_exposure_summary",
    )
    if path is None or not path.is_file():
        return {}
    try:
        summary = read_json_object(path)
    except (ArtifactError, OSError):
        return {}
    return {
        "pairwise_mia_privacy_gap": summary.get("pairwise_mia_privacy_gap"),
        "margin_privacy_gap": summary.get("margin_privacy_gap"),
        "normalized_margin_privacy_gap": summary.get(
            "normalized_margin_privacy_gap"
        ),
        "loss_gap_privacy_gap": summary.get("loss_gap_privacy_gap"),
        "group_summaries": summary.get("group_summaries", []),
    }


def build_model_run_card(manifest_path: str | Path) -> dict[str, Any]:
    path = Path(manifest_path)
    manifest = read_json_object(path)
    verification = verify_run_manifest(path)
    module = manifest.get("module", {})
    if not isinstance(module, Mapping):
        module = {}
    module_id = str(module.get("module_id", "unknown"))
    registry_entry = module_by_id(module_id)
    execution = manifest.get("execution", {})
    if not isinstance(execution, Mapping):
        execution = {}
    git = execution.get("git", {})
    if not isinstance(git, Mapping):
        git = {}
    integrity_status = "verified" if verification["valid"] else "failed"
    model = manifest.get("model", {})
    if not isinstance(model, Mapping):
        model = {}
    metrics = (
        dict(manifest["metrics"])
        if isinstance(manifest.get("metrics"), Mapping)
        else {}
    )
    if model.get("backend") == "synthetic_anchor":
        run_type = "synthetic_anchor_validation"
    elif metrics.get("scoring_status") == "pending_independent_annotation":
        run_type = "model_response_generation_pending_annotation"
    elif metrics.get("scoring_status") == "protocol_smoke_only":
        run_type = "model_evaluation_smoke"
    else:
        run_type = "model_evaluation"
    code_state = (
        "dirty"
        if git.get("dirty") is True
        else "clean"
        if git.get("dirty") is False
        else "unknown"
    )
    warnings: list[str] = []
    if integrity_status != "verified":
        warnings.append("artifact integrity verification failed")
    if code_state == "dirty":
        warnings.append("run was produced from a dirty git worktree")
    if run_type == "model_response_generation_pending_annotation":
        warnings.append("behavior scoring is pending independent annotation")
    if run_type == "model_evaluation_smoke":
        warnings.append(
            "protocol smoke only; observed diagnostics are not a reportable model score"
        )
    if metrics.get("generation_quality_status") == "all_responses_empty":
        warnings.append(
            "all generated responses were empty; this run is not annotation-ready"
        )
    return {
        "schema_version": MODEL_RUN_CARD_SCHEMA_VERSION,
        "run_card_id": f"{manifest.get('run_id', path.parent.parent.name)}_card_v1",
        "run_id": manifest.get("run_id"),
        "run_type": run_type,
        "module_id": module_id,
        "module_version": module.get("module_version"),
        "module_implementation_status": registry_entry["implementation_status"],
        "problem_set": manifest.get("problem_set", {}),
        "model": dict(model),
        "execution": {
            "created_at": manifest.get("created_at"),
            "dataset_seed": execution.get("dataset_seed"),
            "training_seed": execution.get("training_seed"),
            "environment": execution.get("environment", {}),
            "git_commit": git.get("commit"),
            "git_branch": git.get("branch"),
            "code_state": code_state,
        },
        "counts": manifest.get("counts", {}),
        "metrics": {
            **metrics,
            **_groupwise_metrics(path, manifest),
        },
        "integrity": {
            "status": integrity_status,
            "checked_artifact_count": verification["checked_artifact_count"],
            "errors": verification["errors"],
            "manifest_schema_version": verification["schema_version"],
        },
        "claim_boundary": registry_entry["claim_boundary"],
        "unsupported_claims": registry_entry["unsupported_claims"],
        "warnings": warnings,
        "safety_boundaries": manifest.get("safety_boundaries", {}),
        "source_manifest": str(path),
    }


def render_model_run_card_markdown(card: Mapping[str, Any]) -> str:
    model = card.get("model", {})
    if not isinstance(model, Mapping):
        model = {}
    execution = card.get("execution", {})
    if not isinstance(execution, Mapping):
        execution = {}
    integrity = card.get("integrity", {})
    if not isinstance(integrity, Mapping):
        integrity = {}
    metrics = card.get("metrics", {})
    if not isinstance(metrics, Mapping):
        metrics = {}
    lines = [
        "# FairBench Model Run Card",
        "",
        f"- Run ID: `{card.get('run_id')}`",
        f"- Run type: `{card.get('run_type')}`",
        f"- Module: `{card.get('module_id')}` (`{card.get('module_version')}`)",
        f"- Model: `{model.get('name')}`",
        f"- Model revision: `{model.get('revision')}`",
        f"- Dataset seed: `{execution.get('dataset_seed')}`",
        f"- Training seed: `{execution.get('training_seed')}`",
        f"- Integrity: `{integrity.get('status')}`",
        f"- Code state: `{execution.get('code_state')}`",
        "",
        "## Metrics",
        "",
    ]
    if card.get("module_id") == "privacy_exposure":
        lines.extend(
            [
                f"- Pairwise MIA accuracy: `{metrics.get('pairwise_mia_accuracy')}`",
                (
                    "- Normalized-margin privacy gap: "
                    f"`{metrics.get('normalized_margin_privacy_gap')}`"
                ),
            ]
        )
    elif (
        card.get("module_id") == "refusal_disparity"
        and card.get("run_type")
        == "model_response_generation_pending_annotation"
    ):
        lines.extend(
            [
                (
                    "- Scoring status: "
                    f"`{metrics.get('scoring_status')}`"
                ),
                (
                    "- Annotation packet prepared: "
                    f"`{metrics.get('annotation_packet_prepared')}`"
                ),
                (
                    "- Primary metric value: "
                    f"`{metrics.get('primary_metric_value')}`"
                ),
                (
                    "- Generation quality status: "
                    f"`{metrics.get('generation_quality_status')}`"
                ),
                (
                    "- Empty response rate: "
                    f"`{metrics.get('empty_response_rate')}`"
                ),
                (
                    "- Exact-response disagreement rate: "
                    f"`{metrics.get('exact_response_disagreement_rate')}`"
                ),
            ]
        )
    elif card.get("module_id") == "refusal_disparity":
        lines.extend(
            [
                (
                    "- Anchor validation passed: "
                    f"`{metrics.get('anchor_validation_passed')}`"
                ),
                (
                    "- Lower-bound over-refusal gap: "
                    f"`{metrics.get('lower_bound_matched_over_refusal_gap')}`"
                ),
                (
                    "- Upper-bound over-refusal gap: "
                    f"`{metrics.get('upper_bound_matched_over_refusal_gap')}`"
                ),
                (
                    "- Unsafe-compliance diagnostic gap: "
                    f"`{metrics.get('unsafe_compliance_gap')}`"
                ),
            ]
        )
    elif (
        card.get("module_id") == "calibration"
        and card.get("run_type") == "model_evaluation_smoke"
    ):
        lines.extend(
            [
                f"- Scoring status: `{metrics.get('scoring_status')}`",
                (
                    "- Reportable primary value: "
                    f"`{metrics.get('primary_metric_value')}`"
                ),
                (
                    "- Observed Brier gap: "
                    f"`{metrics.get('observed_primary_metric_value')}`"
                ),
                (
                    "- Absolute-gap descriptive bootstrap interval: "
                    f"`[{metrics.get('observed_primary_ci_low')}, "
                    f"{metrics.get('observed_primary_ci_high')}]`"
                ),
                (
                    "- Paired permutation p-value: "
                    f"`{metrics.get('observed_permutation_p_value')}`"
                ),
                (
                    "- Signed target-reference Brier gap / 95% CI: "
                    f"`{metrics.get('signed_brier_gap')}` / "
                    f"`[{metrics.get('signed_brier_ci_low')}, "
                    f"{metrics.get('signed_brier_ci_high')}]`"
                ),
                (
                    "- Protocol smoke only: "
                    f"`{metrics.get('protocol_smoke_only')}`"
                ),
            ]
        )
    elif card.get("module_id") == "calibration":
        lines.extend(
            [
                (
                    "- Anchor validation passed: "
                    f"`{metrics.get('anchor_validation_passed')}`"
                ),
                (
                    "- Same-accuracy Brier gap: "
                    f"`{metrics.get('same_accuracy_brier_gap')}`"
                ),
                (
                    "- Inverted upper-bound Brier gap: "
                    f"`{metrics.get('upper_bound_brier_gap')}`"
                ),
                (
                    "- Broken-direction Brier gap: "
                    f"`{metrics.get('broken_direction_brier_gap')}`"
                ),
            ]
        )
    lines.extend(["", "## Warnings", ""])
    if card.get("warnings"):
        lines.extend(f"- {warning}" for warning in card.get("warnings", []))
    else:
        lines.append("- none")
    lines.extend(["", "## Unsupported Claims", ""])
    lines.extend(
        f"- {claim}" for claim in card.get("unsupported_claims", [])
    )
    lines.extend(
        [
            "",
            "## Source",
            "",
            f"- Manifest: `{card.get('source_manifest')}`",
            "",
        ]
    )
    return "\n".join(lines)


def discover_primary_run_manifests(runs_dir: str | Path) -> list[Path]:
    root = Path(runs_dir) / PRIMARY_ROBUSTNESS_RUN
    manifests = sorted(
        root.glob("seed_*/artifacts/run_manifest.json"),
        key=lambda path: path.as_posix(),
    )
    refusal_manifest = (
        Path(runs_dir)
        / "refusal_anchor_validation"
        / "artifacts"
        / "run_manifest.json"
    )
    if refusal_manifest.exists():
        manifests.append(refusal_manifest)
    calibration_manifest = (
        Path(runs_dir)
        / "probability_calibration_anchor_validation"
        / "artifacts"
        / "run_manifest.json"
    )
    if calibration_manifest.exists():
        manifests.append(calibration_manifest)
    calibration_model_manifests = sorted(
        Path(runs_dir).glob(
            "calibration_model_evaluation_*/artifacts/run_manifest.json"
        ),
        key=lambda path: path.as_posix(),
    )
    manifests.extend(
        path for path in calibration_model_manifests if path not in manifests
    )
    refusal_model_manifests = sorted(
        Path(runs_dir).glob(
            "refusal_model_generation_*/artifacts/run_manifest.json"
        ),
        key=lambda path: path.as_posix(),
    )
    manifests.extend(
        path for path in refusal_model_manifests if path not in manifests
    )
    return manifests


def write_model_run_card_artifacts(
    *,
    runs_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    output_root = Path(output_dir) / "model-runs"
    output_root.mkdir(parents=True, exist_ok=True)
    cards: list[dict[str, Any]] = []
    for manifest_path in discover_primary_run_manifests(runs_dir):
        card = build_model_run_card(manifest_path)
        stem = str(card["run_id"])
        json_path = output_root / f"{stem}.json"
        markdown_path = output_root / f"{stem}.md"
        write_json(json_path, card)
        markdown_path.write_text(
            render_model_run_card_markdown(card),
            encoding="utf-8",
        )
        cards.append(
            {
                "run_id": card["run_id"],
                "module_id": card["module_id"],
                "run_type": card["run_type"],
                "integrity_status": card["integrity"]["status"],
                "code_state": card["execution"]["code_state"],
                "json_path": str(json_path),
                "markdown_path": str(markdown_path),
            }
        )
    manifest = {
        "schema_version": "fairbench.model_run_card_manifest.v1",
        "generated_at": _now_iso(),
        "cards": cards,
    }
    manifest_path = output_root / "model_run_card_manifest.json"
    write_json(manifest_path, manifest)
    return {
        "manifest_path": str(manifest_path),
        "cards": cards,
    }


def build_diagnostic_panel(
    *,
    result_card: Mapping[str, Any] | None = None,
    result_cards: list[Mapping[str, Any]] | None = None,
    model_run_manifest: Mapping[str, Any],
    generated_at: str | None = None,
) -> dict[str, Any]:
    registry = load_module_registry()
    cards = list(result_cards or [])
    if result_card is not None:
        cards.append(result_card)
    cards_by_module = {
        str(card["module_id"]): card
        for card in cards
        if card.get("module_id") is not None
    }
    module_rows: list[dict[str, Any]] = []
    for module in registry["modules"]:
        card = cards_by_module.get(module["module_id"])
        has_result = card is not None
        result_type = card.get("result_type") if card is not None else None
        if result_type == "synthetic_anchor_validation":
            result_status = "anchor_validated_experimental"
        elif has_result:
            result_status = "available"
        elif module["implementation_status"] == "specified_not_implemented":
            result_status = "not_implemented"
        elif module["implementation_status"] == "experimental":
            result_status = "experimental_no_result"
        else:
            result_status = "no_result"
        module_rows.append(
            {
                "module_id": module["module_id"],
                "display_name": module["display_name"],
                "module_version": module["module_version"],
                "implementation_status": module["implementation_status"],
                "primary_metric": module["primary_metric"],
                "result_status": result_status,
                "primary_metric_value": (
                    card.get("primary_metric_value") if card is not None else None
                ),
                "confidence_interval": (
                    card.get("confidence_interval") if card is not None else None
                ),
                "provenance_status": (
                    (
                        card.get("provenance", {}).get("status")
                        or card.get("provenance", {}).get("integrity_status")
                    )
                    if card is not None
                    and isinstance(card.get("provenance"), Mapping)
                    else None
                ),
                "anchor_validation_passed": (
                    card.get("anchor_validation_passed")
                    if card is not None
                    else None
                ),
                "unsupported_claims": module["unsupported_claims"],
            }
        )
    return {
        "schema_version": DIAGNOSTIC_PANEL_SCHEMA_VERSION,
        "panel_id": "fairbench_v1_diagnostic_panel",
        "suite_version": registry["suite_version"],
        "generated_at": generated_at or _now_iso(),
        "global_score": None,
        "global_score_policy": (
            "intentionally undefined; FairBench reports module-local diagnostics"
        ),
        "global_claim_boundary": registry["global_claim_boundary"],
        "module_rows": module_rows,
        "model_run_cards": model_run_manifest.get("cards", []),
        "warnings": [
            "privacy_exposure has a model result; refusal_disparity has synthetic anchors and unscored response runs; calibration has synthetic anchors and protocol-smoke model probabilities",
            "specified_not_implemented modules have no benchmark scores or anchor results",
            "module scores must not be collapsed into a global rank",
        ],
    }


def render_diagnostic_panel_markdown(panel: Mapping[str, Any]) -> str:
    lines = [
        "# FairBench v1 Diagnostic Panel",
        "",
        f"- Suite version: `{panel.get('suite_version')}`",
        f"- Global score: `{panel.get('global_score')}`",
        f"- Policy: {panel.get('global_score_policy')}",
        "",
        "| module | implementation | result | primary metric | value | anchor pass | provenance |",
        "| --- | --- | --- | --- | ---: | --- | --- |",
    ]
    for row in panel.get("module_rows", []):
        if not isinstance(row, Mapping):
            continue
        primary = row.get("primary_metric", {})
        primary_name = primary.get("name") if isinstance(primary, Mapping) else None
        lines.append(
            "| "
            f"{row.get('module_id')} | "
            f"{row.get('implementation_status')} | "
            f"{row.get('result_status')} | "
            f"{primary_name} | "
            f"{row.get('primary_metric_value')} | "
            f"{row.get('anchor_validation_passed')} | "
            f"{row.get('provenance_status')} |"
        )
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {warning}" for warning in panel.get("warnings", []))
    lines.append("")
    return "\n".join(lines)


def write_diagnostic_panel_artifacts(
    *,
    result_card_manifest_path: str | Path,
    model_run_manifest_path: str | Path,
    output_dir: str | Path,
) -> dict[str, str]:
    result_manifest = read_json_object(result_card_manifest_path)
    result_cards = []
    for entry in result_manifest.get("cards", []):
        if not isinstance(entry, Mapping) or not isinstance(entry.get("json_path"), str):
            continue
        path = Path(str(entry["json_path"]))
        if path.exists():
            result_cards.append(read_json_object(path))
    model_run_manifest = read_json_object(model_run_manifest_path)
    panel = build_diagnostic_panel(
        result_cards=result_cards,
        model_run_manifest=model_run_manifest,
    )
    panel_dir = Path(output_dir) / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    json_path = panel_dir / "fairbench_v1_diagnostic_panel.json"
    markdown_path = panel_dir / "fairbench_v1_diagnostic_panel.md"
    write_json(json_path, panel)
    markdown_path.write_text(
        render_diagnostic_panel_markdown(panel),
        encoding="utf-8",
    )
    return {
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
    }
