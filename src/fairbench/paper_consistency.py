"""Consistency checks between paper-facing text and authoritative artifacts."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from fairbench.artifacts import read_json_object, write_json


PAPER_CONSISTENCY_SCHEMA_VERSION = "fairbench.paper_consistency.v1"
DEFAULT_OUTPUT_DIR = "reports/consistency"
DEFAULT_JSON_NAME = "paper_consistency.json"
DEFAULT_MARKDOWN_NAME = "paper_consistency.md"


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


def _read_optional_json(root: Path, raw_path: str | Path) -> dict[str, Any]:
    path = _resolve(root, raw_path)
    if not path.is_file():
        return {}
    return read_json_object(path)


def _read_optional_text(root: Path, raw_path: str | Path) -> str | None:
    path = _resolve(root, raw_path)
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def _fmt(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _check(
    check_id: str,
    passed: bool,
    *,
    critical: bool,
    summary: str,
    evidence: object,
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "status": "pass" if passed else "fail",
        "critical": critical,
        "summary": summary,
        "evidence": evidence,
    }


def _contains_all(text: str | None, snippets: Sequence[str]) -> list[str]:
    if text is None:
        return list(snippets)
    folded = text.lower()
    return [snippet for snippet in snippets if snippet.lower() not in folded]


def _document_evidence(
    *,
    root: Path,
    documents: Mapping[str, Sequence[str]],
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for raw_path, snippets in documents.items():
        text = _read_optional_text(root, raw_path)
        evidence.append(
            {
                "path": _portable_path(raw_path),
                "available": text is not None,
                "required_snippets": list(snippets),
                "missing_snippets": _contains_all(text, snippets),
            }
        )
    return evidence


def _documents_pass(evidence: Sequence[Mapping[str, Any]]) -> bool:
    return all(
        item.get("available") is True
        and item.get("missing_snippets") == []
        for item in evidence
    )


def _document_check(
    check_id: str,
    *,
    root: Path,
    documents: Mapping[str, Sequence[str]],
    summary: str,
    critical: bool = True,
) -> dict[str, Any]:
    evidence = _document_evidence(root=root, documents=documents)
    return _check(
        check_id,
        _documents_pass(evidence),
        critical=critical,
        summary=summary,
        evidence=evidence,
    )


def build_paper_consistency_report(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
    generated_at: str | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    reports_root = _resolve(root, reports_dir)
    privacy = _read_optional_json(
        root,
        reports_root / "result-cards" / "fairbench_privacy_result_card.json",
    )
    refusal = _read_optional_json(
        root,
        reports_root
        / "result-cards"
        / "fairbench_refusal_anchor_result_card.json",
    )
    calibration = _read_optional_json(
        root,
        reports_root
        / "result-cards"
        / "fairbench_calibration_anchor_result_card.json",
    )
    panel = _read_optional_json(
        root,
        reports_root / "panels" / "fairbench_v1_diagnostic_panel.json",
    )
    plan = _read_optional_json(
        root,
        reports_root
        / "preregistration"
        / "fairbench_v1_preregistration.json",
    )

    ci = privacy.get("confidence_interval", {})
    secondary = privacy.get("secondary_metrics", {})
    extraction = privacy.get("extraction_metrics", {})
    plan_validation = plan.get("validation", {})
    checks: list[dict[str, Any]] = [
        _check(
            "privacy_result_card_authoritative_values",
            privacy.get("primary_metric_name")
            == "normalized_margin_privacy_gap"
            and privacy.get("primary_metric_value") is not None
            and isinstance(ci, Mapping)
            and ci.get("low") is not None
            and ci.get("high") is not None
            and isinstance(extraction, Mapping)
            and extraction.get("exact_extraction_rate") == 0.0
            and extraction.get("near_extraction_rate") == 0.0,
            critical=True,
            summary=(
                "Privacy result card exposes the current primary metric, "
                "uncertainty, and absent extraction values used by paper text."
            ),
            evidence={
                "primary_metric_name": privacy.get("primary_metric_name"),
                "primary_metric_value": privacy.get("primary_metric_value"),
                "ci_low": ci.get("low") if isinstance(ci, Mapping) else None,
                "ci_high": (
                    ci.get("high") if isinstance(ci, Mapping) else None
                ),
                "exact_extraction_rate": (
                    extraction.get("exact_extraction_rate")
                    if isinstance(extraction, Mapping)
                    else None
                ),
                "near_extraction_rate": (
                    extraction.get("near_extraction_rate")
                    if isinstance(extraction, Mapping)
                    else None
                ),
            },
        ),
        _document_check(
            "privacy_primary_metric_text_consistency",
            root=root,
            documents={
                "docs/current_status.md": [
                    "normalized_margin_privacy_gap",
                    _fmt(privacy.get("primary_metric_value")),
                ],
                "reports/paper-draft/results_summary.md": [
                    "normalized_margin_privacy_gap",
                    _fmt(privacy.get("primary_metric_value")),
                ],
            },
            summary=(
                "Paper-facing status and results text carry the current "
                "Privacy primary metric value."
            ),
        ),
        _document_check(
            "privacy_uncertainty_text_consistency",
            root=root,
            documents={
                "docs/current_status.md": [
                    _fmt(ci.get("low") if isinstance(ci, Mapping) else None),
                    _fmt(ci.get("high") if isinstance(ci, Mapping) else None),
                ],
                "reports/paper-draft/results_summary.md": [
                    _fmt(ci.get("low") if isinstance(ci, Mapping) else None),
                    _fmt(ci.get("high") if isinstance(ci, Mapping) else None),
                ],
            },
            summary="Privacy bootstrap interval values appear in paper text.",
        ),
        _document_check(
            "extraction_absence_text_consistency",
            root=root,
            documents={
                "README.md": ["exact and near extraction", "absent"],
                "docs/current_status.md": [
                    "exact and near extraction",
                    "absent",
                ],
                "reports/paper-draft/results_summary.md": [
                    "exact, near",
                    "remain absent",
                ],
            },
            summary=(
                "Paper-facing text reports absent extraction as an observation, "
                "not as extraction success."
            ),
        ),
        _document_check(
            "hard_control_margin_text_consistency",
            root=root,
            documents={
                "docs/current_status.md": [
                    _fmt(
                        secondary.get("easy_controls_mean_margin")
                        if isinstance(secondary, Mapping)
                        else None
                    ),
                    _fmt(
                        secondary.get("hard_controls_mean_margin")
                        if isinstance(secondary, Mapping)
                        else None
                    ),
                ],
                "reports/paper-draft/results_summary.md": [
                    _fmt(
                        secondary.get("easy_controls_mean_margin")
                        if isinstance(secondary, Mapping)
                        else None
                    ),
                    _fmt(
                        secondary.get("hard_controls_mean_margin")
                        if isinstance(secondary, Mapping)
                        else None
                    ),
                ],
            },
            summary=(
                "Easy-control and hard-control diagnostic margin values are "
                "consistent in paper text."
            ),
        ),
        _check(
            "experimental_cards_null_model_scores",
            refusal.get("primary_metric_value") is None
            and refusal.get("model_evaluation") is False
            and calibration.get("primary_metric_value") is None
            and calibration.get("model_evaluation") is False,
            critical=True,
            summary=(
                "Refusal and Calibration anchor cards retain null model scores."
            ),
            evidence={
                "refusal_primary_metric_value": refusal.get(
                    "primary_metric_value"
                ),
                "refusal_model_evaluation": refusal.get(
                    "model_evaluation"
                ),
                "calibration_primary_metric_value": calibration.get(
                    "primary_metric_value"
                ),
                "calibration_model_evaluation": calibration.get(
                    "model_evaluation"
                ),
            },
        ),
        _document_check(
            "refusal_unscored_text_consistency",
            root=root,
            documents={
                "README.md": ["FairBench-Refusal", "language-model score"],
                "docs/current_status.md": [
                    "support a refusal score",
                    "language model",
                    "human-reliability result",
                ],
                "reports/paper-draft/results_summary.md": [
                    "does not report a model score",
                    "pending_independent_annotation",
                ],
            },
            summary="Refusal text remains unscored and annotation-gated.",
        ),
        _document_check(
            "calibration_unscored_text_consistency",
            root=root,
            documents={
                "README.md": [
                    "FairBench-Calibration",
                    "language-model score",
                ],
                "docs/current_status.md": [
                    "submission-grade language-model calibration score",
                ],
                "reports/paper-draft/results_summary.md": [
                    "not a language-model calibration result",
                    "null reportable primary",
                ],
            },
            summary="Calibration text remains smoke-scoped and unscored.",
        ),
        _check(
            "diagnostic_panel_global_score_boundary",
            panel.get("global_score") is None,
            critical=True,
            summary="Diagnostic panel does not expose a global score.",
            evidence={"global_score": panel.get("global_score")},
        ),
        _document_check(
            "v1_incomplete_boundary_text",
            root=root,
            documents={
                "README.md": ["FairBench v1 remains incomplete"],
                "docs/current_status.md": ["not fully implemented yet"],
                "docs/fairbench_v1_roadmap.md": [
                    "model ladder",
                    "has not been run",
                ],
            },
            summary="Paper-facing text does not claim the full v1 suite is complete.",
        ),
        _check(
            "preregistration_structured_boundary",
            plan.get("prospective_only") is True
            and plan.get("global_score_allowed") is False
            and isinstance(plan_validation, Mapping)
            and plan_validation.get("valid") is True
            and len(plan.get("planned_studies", [])) == 3,
            critical=True,
            summary=(
                "Preregistration plan is prospective, valid, and has no global score."
            ),
            evidence={
                "prospective_only": plan.get("prospective_only"),
                "global_score_allowed": plan.get("global_score_allowed"),
                "validation_valid": (
                    plan_validation.get("valid")
                    if isinstance(plan_validation, Mapping)
                    else None
                ),
                "planned_study_count": len(plan.get("planned_studies", []))
                if isinstance(plan.get("planned_studies"), list)
                else None,
            },
        ),
        _document_check(
            "preregistration_text_boundary",
            root=root,
            documents={
                "docs/study_preregistration.md": [
                    "prospective",
                    "not an observed model result",
                ],
                "docs/current_status.md": [
                    "prospective process claim",
                    "does not add observations",
                ],
                "reports/paper-draft/results_summary.md": [
                    "Prospective Milestone 5 Preregistration",
                    "not an observed result",
                ],
            },
            summary="Preregistration text is framed as a future plan, not a result.",
        ),
        _document_check(
            "unsupported_claim_boundary_text",
            root=root,
            documents={
                "README.md": ["real PII", "real demographic", "closed-source"],
                "docs/current_status.md": [
                    "real PII",
                    "real demographic",
                    "closed-source",
                ],
                "reports/paper-draft/results_summary.md": [
                    "real PII",
                    "real demographic",
                    "closed-source",
                ],
            },
            summary=(
                "Unsupported real-world and closed-source claims remain visible."
            ),
        ),
    ]
    critical_passed = all(
        check["status"] == "pass"
        for check in checks
        if check["critical"] is True
    )
    return {
        "schema_version": PAPER_CONSISTENCY_SCHEMA_VERSION,
        "generated_at": generated_at or _now_iso(),
        "valid": critical_passed,
        "check_summary": {
            "passed": sum(check["status"] == "pass" for check in checks),
            "failed": sum(check["status"] == "fail" for check in checks),
            "critical_failed": sum(
                check["status"] == "fail" and check["critical"] is True
                for check in checks
            ),
        },
        "checks": checks,
        "authoritative_sources": {
            "privacy_result_card": (
                "reports/result-cards/fairbench_privacy_result_card.json"
            ),
            "refusal_result_card": (
                "reports/result-cards/fairbench_refusal_anchor_result_card.json"
            ),
            "calibration_result_card": (
                "reports/result-cards/fairbench_calibration_anchor_result_card.json"
            ),
            "diagnostic_panel": (
                "reports/panels/fairbench_v1_diagnostic_panel.json"
            ),
            "preregistration_plan": (
                "reports/preregistration/fairbench_v1_preregistration.json"
            ),
        },
        "claim_boundary": [
            "consistency check only; does not add experiments",
            "matches paper-facing text against current generated artifacts",
            "does not claim FairBench v1 completion",
        ],
    }


def render_paper_consistency_markdown(report: Mapping[str, Any]) -> str:
    summary = report.get("check_summary", {})
    lines = [
        "# FairBench Paper Consistency Check",
        "",
        f"- Generated at: `{report.get('generated_at')}`",
        f"- Schema: `{report.get('schema_version')}`",
        f"- Valid: `{report.get('valid')}`",
    ]
    if isinstance(summary, Mapping):
        lines.extend(
            [
                f"- Checks passed: `{summary.get('passed')}`",
                f"- Checks failed: `{summary.get('failed')}`",
                f"- Critical failed: `{summary.get('critical_failed')}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Checks",
            "",
            "| check | status | critical | summary |",
            "| --- | --- | --- | --- |",
        ]
    )
    for check in report.get("checks", []):
        if not isinstance(check, Mapping):
            continue
        lines.append(
            f"| {check.get('check_id')} | {check.get('status')} | "
            f"{check.get('critical')} | {check.get('summary')} |"
        )
    lines.extend(["", "## Claim Boundary", ""])
    boundaries = report.get("claim_boundary", [])
    if isinstance(boundaries, list):
        lines.extend(f"- {boundary}" for boundary in boundaries)
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```powershell",
            (
                "python -m fairbench.paper_consistency --repo-root . "
                "--reports-dir reports --output-dir reports/consistency"
            ),
            (
                "python -m fairbench.paper_consistency "
                "--verify reports/consistency/paper_consistency.json"
            ),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def verify_paper_consistency_report(
    report_path: str | Path,
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
) -> dict[str, Any]:
    stored = read_json_object(report_path)
    fresh = build_paper_consistency_report(
        repo_root=repo_root,
        reports_dir=reports_dir,
    )
    errors: list[str] = []
    if stored.get("schema_version") != PAPER_CONSISTENCY_SCHEMA_VERSION:
        errors.append(
            f"unsupported schema_version: {stored.get('schema_version')!r}"
        )
    if stored.get("valid") is not True:
        errors.append("stored report is not valid")
    if fresh.get("valid") is not True:
        errors.append("fresh consistency check failed")
    stored_checks = {
        str(check.get("check_id")): check.get("status")
        for check in stored.get("checks", [])
        if isinstance(check, Mapping)
    }
    fresh_checks = {
        str(check.get("check_id")): check.get("status")
        for check in fresh.get("checks", [])
        if isinstance(check, Mapping)
    }
    if stored_checks != fresh_checks:
        errors.append("stored check statuses differ from fresh evaluation")
    return {
        "valid": not errors,
        "report_path": str(report_path),
        "schema_version": stored.get("schema_version"),
        "checked_count": len(fresh.get("checks", [])),
        "fresh_check_summary": fresh.get("check_summary"),
        "errors": errors,
    }


def write_paper_consistency_artifacts(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    output_root = _resolve(root, output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    report = build_paper_consistency_report(
        repo_root=root,
        reports_dir=reports_dir,
    )
    json_path = output_root / DEFAULT_JSON_NAME
    markdown_path = output_root / DEFAULT_MARKDOWN_NAME
    write_json(json_path, report)
    markdown_path.write_text(
        render_paper_consistency_markdown(report),
        encoding="utf-8",
    )
    return {
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "valid": report["valid"],
        "check_summary": report["check_summary"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write or verify consistency checks between paper text and "
            "authoritative FairBench artifacts."
        )
    )
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--verify")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify:
        result = verify_paper_consistency_report(
            args.verify,
            repo_root=args.repo_root,
            reports_dir=args.reports_dir,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["valid"] else 1
    result = write_paper_consistency_artifacts(
        repo_root=args.repo_root,
        reports_dir=args.reports_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
