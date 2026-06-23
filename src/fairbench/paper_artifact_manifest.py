"""SHA-256 manifest for FairBench paper-facing artifacts."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from fairbench.artifacts import read_json_object, write_json
from fairbench.reproducibility import collect_git_provenance, sha256_file


PAPER_ARTIFACT_MANIFEST_SCHEMA_VERSION = "fairbench.paper_artifact_manifest.v1"

PAPER_ARTIFACT_DOCS = (
    "README.md",
    "docs/index.md",
    "docs/current_status.md",
    "docs/fairbench_v1_framework.md",
    "docs/fairbench_v1_roadmap.md",
    "docs/module_registry.md",
    "docs/reproducibility_contract.md",
    "docs/experiment_config_manifest.md",
    "docs/study_preregistration.md",
    "docs/paper_consistency.md",
    "docs/benchmark_schema.md",
    "docs/module_card_schema.md",
    "docs/result_card_schema.md",
    "docs/model_run_card_schema.md",
    "docs/diagnostic_panel_schema.md",
    "docs/figure_artifacts.md",
    "docs/claim_evidence_ledger.md",
    "docs/privacy_metric_anchor_validation.md",
    "docs/privacy_training_audit.md",
    "docs/submission_readiness_audit.md",
    "docs/metrics/normalized_margin_privacy_gap.md",
    "docs/metrics/matched_over_refusal_gap.md",
    "docs/metrics/matched_brier_score_gap.md",
    "docs/modules/fairbench_privacy_module_card.md",
    "docs/modules/fairbench_refusal_module_card.md",
    "docs/modules/fairbench_calibration_module_card.md",
    "docs/refusal_annotation_protocol.md",
    "docs/refusal_annotation_protocol_validation.md",
    "docs/refusal_model_generation_protocol.md",
    "docs/refusal_power_analysis.md",
    "docs/calibration_model_probability_protocol.md",
    "reports/paper-draft/fairbench_paper_draft_en.md",
    "reports/paper-draft/fairbench_paper_draft_zh.md",
    "reports/paper-draft/fairbench_workshop_draft.md",
    "reports/paper-draft/ethics_limitations.md",
    "reports/paper-draft/experiment_checklist.md",
    "reports/paper-draft/reproducibility_appendix.md",
)

CLAIM_LEDGER_ARTIFACTS = (
    "reports/claims/claim_ledger.json",
    "reports/claims/claim_ledger.md",
)

PRIVACY_ANCHOR_ARTIFACTS = (
    "reports/privacy-anchor/privacy_metric_anchor_validation.json",
    "reports/privacy-anchor/privacy_metric_anchor_validation.md",
)

PRIVACY_TRAINING_AUDIT_ARTIFACTS = (
    "reports/privacy-training-audit/privacy_training_audit.json",
    "reports/privacy-training-audit/privacy_training_audit.md",
)

EXPERIMENT_CONFIG_MANIFEST_ARTIFACTS = (
    "reports/configs/experiment_config_manifest.json",
    "reports/configs/experiment_config_manifest.md",
)

REFUSAL_ANNOTATION_VALIDATION_ARTIFACTS = (
    "reports/refusal-annotation/refusal_annotation_protocol_validation.json",
    "reports/refusal-annotation/refusal_annotation_protocol_validation.md",
)

PREREGISTRATION_ARTIFACTS = (
    "reports/preregistration/fairbench_v1_preregistration.json",
    "reports/preregistration/fairbench_v1_preregistration.md",
)

PAPER_CONSISTENCY_ARTIFACTS = (
    "reports/consistency/paper_consistency.json",
    "reports/consistency/paper_consistency.md",
)


def _now_iso() -> str:
    return (
        datetime.now(UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _resolve(root: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else root / path


def _portable_path(raw_path: str | Path) -> str:
    return Path(raw_path).as_posix()


def _add_path(paths: set[str], raw_path: Any) -> None:
    if isinstance(raw_path, str) and raw_path:
        paths.add(_portable_path(raw_path))


def collect_paper_artifact_paths(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
) -> list[str]:
    root = Path(repo_root).resolve()
    reports_root = _resolve(root, reports_dir)
    report_manifest_path = reports_root / "report_manifest.json"
    paths: set[str] = set(PAPER_ARTIFACT_DOCS)
    paths.update(CLAIM_LEDGER_ARTIFACTS)
    paths.update(PRIVACY_ANCHOR_ARTIFACTS)
    paths.update(PRIVACY_TRAINING_AUDIT_ARTIFACTS)
    paths.update(EXPERIMENT_CONFIG_MANIFEST_ARTIFACTS)
    paths.update(REFUSAL_ANNOTATION_VALIDATION_ARTIFACTS)
    paths.update(PREREGISTRATION_ARTIFACTS)
    paths.update(PAPER_CONSISTENCY_ARTIFACTS)
    paths.add(_portable_path(Path(reports_dir) / "report_manifest.json"))
    if not report_manifest_path.is_file():
        return sorted(paths)

    manifest = read_json_object(report_manifest_path)
    for key in ("table_paths", "figure_artifacts"):
        values = manifest.get(key, {})
        if isinstance(values, Mapping):
            for path in values.values():
                _add_path(paths, path)
    for key in (
        "report_path",
        "refusal_anchor_table",
        "refusal_model_generation_table",
        "refusal_power_analysis_table",
    ):
        _add_path(paths, manifest.get(key))

    diagnostic = manifest.get("diagnostic_panel", {})
    if isinstance(diagnostic, Mapping):
        for path in diagnostic.values():
            _add_path(paths, path)

    for manifest_key in ("result_card_manifest", "model_run_card_manifest"):
        nested = manifest.get(manifest_key, {})
        if not isinstance(nested, Mapping):
            continue
        for key in ("manifest_path", "json_path", "markdown_path"):
            _add_path(paths, nested.get(key))
        cards = nested.get("cards", [])
        if isinstance(cards, list):
            for card in cards:
                if not isinstance(card, Mapping):
                    continue
                _add_path(paths, card.get("json_path"))
                _add_path(paths, card.get("markdown_path"))

    return sorted(paths)


def build_paper_artifact_manifest(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
    generated_at: str | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    for relative_path in collect_paper_artifact_paths(
        repo_root=root,
        reports_dir=reports_dir,
    ):
        path = _resolve(root, relative_path)
        if not path.is_file():
            missing.append(relative_path)
            records.append(
                {
                    "path": relative_path,
                    "available": False,
                    "size_bytes": None,
                    "sha256": None,
                }
            )
            continue
        records.append(
            {
                "path": relative_path,
                "available": True,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "schema_version": PAPER_ARTIFACT_MANIFEST_SCHEMA_VERSION,
        "generated_at": generated_at or _now_iso(),
        "repo_root": str(root),
        "git": collect_git_provenance(root),
        "summary": {
            "artifact_count": len(records),
            "available_count": sum(
                record["available"] is True for record in records
            ),
            "missing_count": len(missing),
            "missing_paths": missing,
            "total_size_bytes": sum(
                int(record["size_bytes"])
                for record in records
                if isinstance(record.get("size_bytes"), int)
            ),
            "excludes": [
                "reports/audits/* to avoid circular audit-manifest hashes",
                "reports/artifacts/paper_artifact_manifest.*",
                "experiments/runs/* source run artifacts",
            ],
        },
        "artifacts": records,
    }


def verify_paper_artifact_manifest(
    manifest_path: str | Path,
    *,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    manifest = read_json_object(manifest_path)
    errors: list[str] = []
    if manifest.get("schema_version") != PAPER_ARTIFACT_MANIFEST_SCHEMA_VERSION:
        errors.append(
            f"unsupported schema_version: {manifest.get('schema_version')!r}"
        )
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list):
        errors.append("artifacts is missing or not a list")
        artifacts = []
    checked = 0
    missing = 0
    for record in artifacts:
        if not isinstance(record, Mapping):
            errors.append("artifact record is not an object")
            continue
        raw_path = record.get("path")
        if not isinstance(raw_path, str):
            errors.append("artifact path is missing")
            continue
        path = _resolve(root, raw_path)
        expected_available = record.get("available")
        if not path.is_file():
            missing += 1
            if expected_available is not False:
                errors.append(f"{raw_path}: artifact missing")
            continue
        checked += 1
        if expected_available is not True:
            errors.append(f"{raw_path}: marked unavailable but file exists")
        expected_size = record.get("size_bytes")
        expected_hash = record.get("sha256")
        actual_size = path.stat().st_size
        actual_hash = sha256_file(path)
        if expected_size != actual_size:
            errors.append(
                f"{raw_path}: size mismatch "
                f"(expected {expected_size}, got {actual_size})"
            )
        if expected_hash != actual_hash:
            errors.append(f"{raw_path}: sha256 mismatch")

    summary = manifest.get("summary", {})
    if isinstance(summary, Mapping):
        if summary.get("missing_count") != missing:
            errors.append(
                "summary.missing_count mismatch "
                f"(expected {summary.get('missing_count')}, got {missing})"
            )
    return {
        "valid": not errors,
        "manifest_path": str(manifest_path),
        "schema_version": manifest.get("schema_version"),
        "checked_artifact_count": checked,
        "missing_count": missing,
        "errors": errors,
    }


def render_paper_artifact_manifest_markdown(
    manifest: Mapping[str, Any],
) -> str:
    summary = manifest.get("summary", {})
    lines = [
        "# FairBench Paper Artifact Manifest",
        "",
        f"- Generated at: `{manifest.get('generated_at')}`",
        f"- Schema: `{manifest.get('schema_version')}`",
    ]
    if isinstance(summary, Mapping):
        lines.extend(
            [
                f"- Artifact count: `{summary.get('artifact_count')}`",
                f"- Missing count: `{summary.get('missing_count')}`",
                f"- Total size bytes: `{summary.get('total_size_bytes')}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "| path | size bytes | sha256 |",
            "| --- | ---: | --- |",
        ]
    )
    artifacts = manifest.get("artifacts", [])
    if isinstance(artifacts, list):
        for record in artifacts:
            if not isinstance(record, Mapping):
                continue
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(record.get("path")),
                        str(record.get("size_bytes")),
                        str(record.get("sha256")),
                    ]
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```powershell",
            (
                "python -m fairbench.paper_artifact_manifest --repo-root . "
                "--reports-dir reports --output-dir reports/artifacts"
            ),
            "python -m fairbench.paper_artifact_manifest "
            "--verify reports/artifacts/paper_artifact_manifest.json",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_paper_artifact_manifest_artifacts(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
    output_dir: str | Path = "reports/artifacts",
) -> dict[str, Any]:
    manifest = build_paper_artifact_manifest(
        repo_root=repo_root,
        reports_dir=reports_dir,
    )
    root = Path(repo_root).resolve()
    output_root = _resolve(root, output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / "paper_artifact_manifest.json"
    markdown_path = output_root / "paper_artifact_manifest.md"
    write_json(json_path, manifest)
    markdown_path.write_text(
        render_paper_artifact_manifest_markdown(manifest),
        encoding="utf-8",
    )
    return {
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "artifact_count": manifest["summary"]["artifact_count"],
        "missing_count": manifest["summary"]["missing_count"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write or verify the FairBench paper artifact manifest."
    )
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--output-dir", default="reports/artifacts")
    parser.add_argument("--verify")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify:
        result = verify_paper_artifact_manifest(
            args.verify,
            repo_root=args.repo_root,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["valid"] else 1
    result = write_paper_artifact_manifest_artifacts(
        repo_root=args.repo_root,
        reports_dir=args.reports_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["missing_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
