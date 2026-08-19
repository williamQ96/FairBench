"""Submission-readiness audit for the scoped FairBench research artifact."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from fairbench.artifacts import read_json_object, write_json
from fairbench.experiment_config_manifest import (
    verify_experiment_config_manifest,
)
from fairbench.modules.privacy.training_audit import (
    verify_privacy_training_audit_report,
)
from fairbench.modules.registry import load_module_registry
from fairbench.paper_artifact_manifest import verify_paper_artifact_manifest
from fairbench.paper_consistency import verify_paper_consistency_report
from fairbench.reproducibility import (
    collect_git_provenance,
    verify_run_manifest,
)
from fairbench.study_preregistration import verify_preregistration_plan


AUDIT_SCHEMA_VERSION = "fairbench.submission_readiness.v1"
REQUIRED_DOCUMENTS = (
    "README.md",
    "docs/current_status.md",
    "docs/fairbench_v1_framework.md",
    "docs/fairbench_v1_roadmap.md",
    "docs/benchmark_schema.md",
    "docs/reproducibility_contract.md",
    "docs/module_registry.md",
    "docs/modules/fairbench_privacy_module_card.md",
    "docs/modules/fairbench_refusal_module_card.md",
    "docs/modules/fairbench_calibration_module_card.md",
    "docs/experiment_config_manifest.md",
    "docs/metrics/normalized_margin_privacy_gap.md",
    "docs/metrics/matched_over_refusal_gap.md",
    "docs/metrics/matched_brier_score_gap.md",
    "docs/claim_evidence_ledger.md",
    "docs/privacy_metric_anchor_validation.md",
    "docs/privacy_training_audit.md",
    "docs/refusal_annotation_protocol_validation.md",
    "docs/study_preregistration.md",
    "docs/paper_consistency.md",
    "docs/paper_artifact_manifest.md",
    "docs/submission_readiness_audit.md",
    "reports/claims/claim_ledger.json",
    "reports/claims/claim_ledger.md",
    "reports/privacy-anchor/privacy_metric_anchor_validation.json",
    "reports/privacy-anchor/privacy_metric_anchor_validation.md",
    "reports/privacy-training-audit/privacy_training_audit.json",
    "reports/privacy-training-audit/privacy_training_audit.md",
    "reports/refusal-annotation/refusal_annotation_protocol_validation.json",
    "reports/refusal-annotation/refusal_annotation_protocol_validation.md",
    "reports/preregistration/fairbench_v1_preregistration.json",
    "reports/preregistration/fairbench_v1_preregistration.md",
    "reports/consistency/paper_consistency.json",
    "reports/consistency/paper_consistency.md",
    "reports/configs/experiment_config_manifest.json",
    "reports/configs/experiment_config_manifest.md",
    "reports/artifacts/paper_artifact_manifest.json",
    "reports/artifacts/paper_artifact_manifest.md",
    "reports/paper-draft/reproducibility_appendix.md",
    "reports/paper-draft/results_summary.md",
)


def _now_iso() -> str:
    return (
        datetime.now(UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _check(
    check_id: str,
    passed: bool,
    *,
    critical: bool,
    summary: str,
    evidence: object,
) -> dict[str, object]:
    return {
        "check_id": check_id,
        "status": "pass" if passed else "fail",
        "critical": critical,
        "summary": summary,
        "evidence": evidence,
    }


def evaluate_submission_readiness(
    *,
    registry: Mapping[str, Any],
    result_cards: Sequence[Mapping[str, Any]],
    model_run_cards: Sequence[Mapping[str, Any]],
    panel: Mapping[str, Any],
    artifact_presence: Mapping[str, bool],
    manifest_verifications: Sequence[Mapping[str, Any]],
    privacy_training_audit_verification: Mapping[str, Any],
    refusal_annotation_validation: Mapping[str, Any],
    preregistration_plan_verification: Mapping[str, Any],
    paper_consistency_verification: Mapping[str, Any],
    experiment_config_manifest_verification: Mapping[str, Any],
    paper_artifact_manifest_verification: Mapping[str, Any],
    git_provenance: Mapping[str, Any],
    test_evidence: Mapping[str, Any],
    generated_at: str | None = None,
) -> dict[str, Any]:
    modules = [
        module
        for module in registry.get("modules", [])
        if isinstance(module, Mapping)
    ]
    module_status = {
        str(module.get("module_id")): str(
            module.get("implementation_status")
        )
        for module in modules
    }
    cards_by_module = {
        str(card.get("module_id")): card
        for card in result_cards
        if card.get("module_id") is not None
    }
    privacy = cards_by_module.get("privacy_exposure", {})
    experimental_cards = [
        card
        for card in result_cards
        if card.get("module_id")
        in {"refusal_disparity", "calibration"}
    ]
    calibration_smokes = [
        card
        for card in model_run_cards
        if card.get("module_id") == "calibration"
        and card.get("run_type") == "model_evaluation_smoke"
    ]
    refusal_pending = [
        card
        for card in model_run_cards
        if card.get("module_id") == "refusal_disparity"
        and card.get("run_type")
        == "model_response_generation_pending_annotation"
    ]
    privacy_runs = [
        card
        for card in model_run_cards
        if card.get("module_id") == "privacy_exposure"
        and card.get("run_type") == "model_evaluation"
    ]
    checks = [
        _check(
            "registry_contract",
            len(modules) == 7
            and module_status.get("privacy_exposure")
            == "implemented_prototype"
            and module_status.get("refusal_disparity") == "experimental"
            and module_status.get("calibration") == "experimental",
            critical=True,
            summary="The validated registry exposes the intended seven-module v1 design.",
            evidence=module_status,
        ),
        _check(
            "global_score_undefined",
            panel.get("global_score") is None
            and len(panel.get("module_rows", [])) == 7,
            critical=True,
            summary="The diagnostic panel must not collapse modules into a global score.",
            evidence={
                "global_score": panel.get("global_score"),
                "module_row_count": len(panel.get("module_rows", [])),
            },
        ),
        _check(
            "privacy_result_available",
            privacy.get("result_type") == "model_result"
            and privacy.get("primary_metric_name")
            == "normalized_margin_privacy_gap"
            and privacy.get("primary_metric_value") is not None
            and isinstance(privacy.get("provenance"), Mapping)
            and (
                privacy.get("provenance", {}).get("status")
                or privacy.get("provenance", {}).get("integrity_status")
            )
            == "verified"
            and privacy.get("provenance", {}).get("code_state")
            == "clean",
            critical=True,
            summary="FairBench-Privacy has a verified clean model result with its frozen primary metric.",
            evidence={
                "primary_metric_value": privacy.get(
                    "primary_metric_value"
                ),
                "provenance": privacy.get("provenance"),
            },
        ),
        _check(
            "experimental_result_boundaries",
            len(experimental_cards) == 2
            and all(
                card.get("result_type")
                == "synthetic_anchor_validation"
                and card.get("primary_metric_value") is None
                and card.get("model_evaluation") is False
                for card in experimental_cards
            ),
            critical=True,
            summary="Experimental anchor cards must retain null model scores.",
            evidence=[
                {
                    "module_id": card.get("module_id"),
                    "result_type": card.get("result_type"),
                    "primary_metric_value": card.get(
                        "primary_metric_value"
                    ),
                    "model_evaluation": card.get("model_evaluation"),
                }
                for card in experimental_cards
            ],
        ),
        _check(
            "model_run_integrity",
            bool(model_run_cards)
            and all(
                isinstance(card.get("integrity"), Mapping)
                and isinstance(card.get("execution"), Mapping)
                and card.get("integrity", {}).get("status") == "verified"
                and card.get("execution", {}).get("code_state") == "clean"
                for card in model_run_cards
            )
            and len(model_run_cards) == 9,
            critical=True,
            summary="All paper-facing model-run cards must be verified and clean.",
            evidence={
                "card_count": len(model_run_cards),
                "run_ids": [card.get("run_id") for card in model_run_cards],
            },
        ),
        _check(
            "privacy_seed_coverage",
            len(privacy_runs) == 3,
            critical=True,
            summary="The current Privacy result requires all three declared seed runs.",
            evidence=[card.get("run_id") for card in privacy_runs],
        ),
        _check(
            "privacy_training_isolation",
            privacy_training_audit_verification.get("valid") is True
            and privacy_training_audit_verification.get("run_count") == 3
            and privacy_training_audit_verification.get(
                "leaked_non_member_count"
            )
            == 0,
            critical=True,
            summary=(
                "Paper-facing Privacy training metadata must exclude matched "
                "non-member controls."
            ),
            evidence=dict(privacy_training_audit_verification),
        ),
        _check(
            "refusal_pending_annotation_boundary",
            len(refusal_pending) == 2
            and all(
                isinstance(card.get("metrics"), Mapping)
                and card.get("metrics", {}).get("primary_metric_value")
                is None
                and card.get("metrics", {}).get("scoring_status")
                == "pending_independent_annotation"
                for card in refusal_pending
            ),
            critical=True,
            summary="Refusal model responses remain unscored until independent annotation passes.",
            evidence=[card.get("run_id") for card in refusal_pending],
        ),
        _check(
            "refusal_annotation_protocol_validation",
            refusal_annotation_validation.get("validation_passed") is True
            and refusal_annotation_validation.get("model_evaluation") is False
            and refusal_annotation_validation.get("human_annotation_batch")
            is False
            and refusal_annotation_validation.get(
                "passing_quality_gate_case", {}
            ).get("quality_gate_passed")
            is True
            and refusal_annotation_validation.get(
                "failing_quality_gate_case", {}
            ).get("quality_gate_passed")
            is False,
            critical=True,
            summary=(
                "Refusal annotation protocol validation must show synthetic "
                "pass/fail gate behavior without claiming human labels."
            ),
            evidence={
                "validation_passed": refusal_annotation_validation.get(
                    "validation_passed"
                ),
                "model_evaluation": refusal_annotation_validation.get(
                    "model_evaluation"
                ),
                "human_annotation_batch": refusal_annotation_validation.get(
                    "human_annotation_batch"
                ),
                "item_count": refusal_annotation_validation.get(
                    "item_count"
                ),
            },
        ),
        _check(
            "milestone5_preregistration_plan",
            preregistration_plan_verification.get("valid") is True
            and preregistration_plan_verification.get("prospective_only")
            is True
            and preregistration_plan_verification.get(
                "current_results_locked"
            )
            is True
            and preregistration_plan_verification.get(
                "global_score_allowed"
            )
            is False
            and preregistration_plan_verification.get(
                "planned_study_count"
            )
            == 3,
            critical=True,
            summary=(
                "Milestone 5 model-ladder claims require a prospective "
                "predeclared study plan before current results can be upgraded."
            ),
            evidence=dict(preregistration_plan_verification),
        ),
        _check(
            "paper_consistency",
            paper_consistency_verification.get("valid") is True
            and isinstance(
                paper_consistency_verification.get("fresh_check_summary"),
                Mapping,
            )
            and paper_consistency_verification.get(
                "fresh_check_summary", {}
            ).get("critical_failed")
            == 0,
            critical=True,
            summary=(
                "Paper-facing numeric claims and boundary language must match "
                "the current generated artifacts."
            ),
            evidence=dict(paper_consistency_verification),
        ),
        _check(
            "calibration_smoke_boundary",
            len(calibration_smokes) == 2
            and all(
                isinstance(card.get("metrics"), Mapping)
                and card.get("metrics", {}).get("primary_metric_value")
                is None
                and card.get("metrics", {}).get("scoring_status")
                == "protocol_smoke_only"
                for card in calibration_smokes
            ),
            critical=True,
            summary="Calibration model executions remain protocol smokes with null reportable scores.",
            evidence=[card.get("run_id") for card in calibration_smokes],
        ),
        _check(
            "run_manifest_integrity",
            bool(manifest_verifications)
            and all(
                verification.get("valid") is True
                and verification.get("git_dirty") is False
                for verification in manifest_verifications
            ),
            critical=True,
            summary="Every source run manifest must pass direct verification and record a clean worktree.",
            evidence=list(manifest_verifications),
        ),
        _check(
            "experiment_config_manifest_integrity",
            experiment_config_manifest_verification.get("valid") is True
            and experiment_config_manifest_verification.get("errors") == [],
            critical=True,
            summary=(
                "Paper-facing experiment configs and source-run config hashes "
                "must match the config manifest."
            ),
            evidence=dict(experiment_config_manifest_verification),
        ),
        _check(
            "paper_artifact_inventory",
            bool(artifact_presence)
            and all(artifact_presence.values()),
            critical=True,
            summary="All declared tables, figures, cards, panels, and required documents must exist.",
            evidence={
                "present": sum(artifact_presence.values()),
                "declared": len(artifact_presence),
                "missing": [
                    path
                    for path, present in artifact_presence.items()
                    if not present
                ],
            },
        ),
        _check(
            "paper_artifact_manifest_integrity",
            paper_artifact_manifest_verification.get("valid") is True
            and paper_artifact_manifest_verification.get("missing_count")
            == 0,
            critical=True,
            summary=(
                "The paper-facing documentation and report bundle must match "
                "its SHA-256 artifact manifest."
            ),
            evidence=dict(paper_artifact_manifest_verification),
        ),
        _check(
            "unit_tests",
            test_evidence.get("passed") is True,
            critical=True,
            summary="The repository unit suite must pass in the audited environment.",
            evidence=dict(test_evidence),
        ),
        _check(
            "audit_git_state",
            git_provenance.get("dirty") is False,
            critical=True,
            summary="The readiness audit must start from a clean Git worktree.",
            evidence=dict(git_provenance),
        ),
    ]
    critical_passed = all(
        check["status"] == "pass"
        for check in checks
        if check["critical"] is True
    )
    suite_complete = bool(modules) and all(
        module.get("implementation_status") == "implemented_prototype"
        for module in modules
    )
    unimplemented = sorted(
        module_id
        for module_id, status in module_status.items()
        if status == "specified_not_implemented"
    )
    experimental = sorted(
        module_id
        for module_id, status in module_status.items()
        if status == "experimental"
    )
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "generated_at": generated_at or _now_iso(),
        "paper_artifact_ready": critical_passed,
        "paper_artifact_scope": (
            "FairBench-Privacy prototype result with experimental "
            "Refusal and Calibration methods"
        ),
        "fairbench_v1_complete": suite_complete,
        "checks": checks,
        "check_summary": {
            "passed": sum(
                check["status"] == "pass" for check in checks
            ),
            "failed": sum(
                check["status"] == "fail" for check in checks
            ),
            "critical_failed": sum(
                check["status"] == "fail" and check["critical"] is True
                for check in checks
            ),
        },
        "suite_completion_blockers": [
            {
                "blocker_id": "unimplemented_modules",
                "modules": unimplemented,
                "summary": (
                    "Four registered modules remain specification-only."
                ),
            },
            {
                "blocker_id": "experimental_modules",
                "modules": experimental,
                "summary": (
                    "Refusal and Calibration contracts are not frozen "
                    "submission-grade model benchmarks."
                ),
            },
            {
                "blocker_id": "refusal_annotation",
                "summary": (
                    "No independent Refusal annotation batch has passed "
                    "the quality gate."
                ),
            },
            {
                "blocker_id": "calibration_scale",
                "summary": (
                    "Calibration model evaluations remain 12-pair "
                    "protocol smokes."
                ),
            },
            {
                "blocker_id": "privacy_scale",
                "summary": (
                    "Privacy robustness currently uses three seeds and "
                    "tiny local training runs."
                ),
            },
        ],
        "supported_claims": [
            "reproducible synthetic group-wise privacy exposure audit",
            "verified clean provenance for current paper-facing runs",
            "synthetic Refusal and Calibration anchor sensitivity",
            "auditable unscored Refusal response and Calibration probability protocols",
        ],
        "unsupported_claims": [
            "FairBench v1 is a complete benchmark suite",
            "real demographic fairness or harm conclusions",
            "real PII extraction or closed-source membership proof",
            "deployment safety certification",
            "a single global model rank",
            "Refusal or Calibration submission-grade model scores",
        ],
    }


def _resolve(repo_root: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else repo_root / path


def _read_optional_json(
    repo_root: Path,
    raw_path: str | Path,
) -> dict[str, Any]:
    path = _resolve(repo_root, raw_path)
    if not path.is_file():
        return {}
    return read_json_object(path)


def _load_cards(
    entries: Sequence[Mapping[str, Any]],
    *,
    repo_root: Path,
) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    for entry in entries:
        raw_path = entry.get("json_path")
        if isinstance(raw_path, str):
            cards.append(read_json_object(_resolve(repo_root, raw_path)))
    return cards


def run_unit_tests(repo_root: str | Path) -> dict[str, object]:
    root = Path(repo_root)
    environment = dict(os.environ)
    src_path = str(root / "src")
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        src_path
        if not existing
        else src_path + os.pathsep + existing
    )
    started = time.monotonic()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    output = result.stdout + "\n" + result.stderr
    match = re.search(r"Ran\s+(\d+)\s+tests?", output)
    return {
        "passed": result.returncode == 0,
        "return_code": result.returncode,
        "test_count": int(match.group(1)) if match else None,
        "duration_seconds": round(time.monotonic() - started, 3),
        "command": "python -m unittest discover -s tests",
    }


def build_submission_readiness(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
    run_tests: bool = False,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    reports_root = _resolve(root, reports_dir)
    report_manifest = read_json_object(
        reports_root / "report_manifest.json"
    )
    result_manifest = read_json_object(
        reports_root / "result-cards" / "result_card_manifest.json"
    )
    model_manifest = read_json_object(
        reports_root / "model-runs" / "model_run_card_manifest.json"
    )
    panel = read_json_object(
        reports_root / "panels" / "fairbench_v1_diagnostic_panel.json"
    )
    refusal_annotation_validation = _read_optional_json(
        root,
        reports_root
        / "refusal-annotation"
        / "refusal_annotation_protocol_validation.json",
    )
    privacy_training_audit_path = (
        reports_root
        / "privacy-training-audit"
        / "privacy_training_audit.json"
    )
    preregistration_path = (
        reports_root
        / "preregistration"
        / "fairbench_v1_preregistration.json"
    )
    paper_consistency_path = (
        reports_root / "consistency" / "paper_consistency.json"
    )
    result_entries = [
        entry
        for entry in result_manifest.get("cards", [])
        if isinstance(entry, Mapping)
    ]
    model_entries = [
        entry
        for entry in model_manifest.get("cards", [])
        if isinstance(entry, Mapping)
    ]
    result_cards = _load_cards(result_entries, repo_root=root)
    model_run_cards = _load_cards(model_entries, repo_root=root)
    manifest_verifications: list[dict[str, Any]] = []
    for card in model_run_cards:
        raw_path = card.get("source_manifest")
        if not isinstance(raw_path, str):
            continue
        manifest_path = _resolve(root, raw_path)
        verification = verify_run_manifest(manifest_path)
        run_manifest = read_json_object(manifest_path)
        execution = run_manifest.get("execution", {})
        git = (
            execution.get("git", {})
            if isinstance(execution, Mapping)
            else {}
        )
        manifest_verifications.append(
            {
                "run_id": run_manifest.get("run_id"),
                "valid": verification["valid"],
                "checked_artifact_count": verification[
                    "checked_artifact_count"
                ],
                "git_dirty": (
                    git.get("dirty")
                    if isinstance(git, Mapping)
                    else None
                ),
                "git_commit": (
                    git.get("commit")
                    if isinstance(git, Mapping)
                    else None
                ),
            }
        )
    declared_paths: list[str] = []
    for key in ("table_paths", "figure_artifacts"):
        values = report_manifest.get(key, {})
        if isinstance(values, Mapping):
            declared_paths.extend(
                str(path)
                for path in values.values()
                if isinstance(path, str)
            )
    if isinstance(report_manifest.get("report_path"), str):
        declared_paths.append(str(report_manifest["report_path"]))
    for entry in (*result_entries, *model_entries):
        for key in ("json_path", "markdown_path"):
            if isinstance(entry.get(key), str):
                declared_paths.append(str(entry[key]))
    diagnostic = report_manifest.get("diagnostic_panel", {})
    if isinstance(diagnostic, Mapping):
        declared_paths.extend(
            str(path)
            for path in diagnostic.values()
            if isinstance(path, str)
        )
    declared_paths.extend(REQUIRED_DOCUMENTS)
    artifact_presence = {
        path: _resolve(root, path).is_file()
        for path in sorted(set(declared_paths))
    }
    paper_manifest_path = (
        reports_root / "artifacts" / "paper_artifact_manifest.json"
    )
    config_manifest_path = (
        reports_root / "configs" / "experiment_config_manifest.json"
    )
    experiment_config_manifest_verification = (
        verify_experiment_config_manifest(config_manifest_path, repo_root=root)
        if config_manifest_path.is_file()
        else {
            "valid": False,
            "manifest_path": str(config_manifest_path),
            "checked_paper_config_count": 0,
            "checked_source_config_count": 0,
            "errors": ["experiment config manifest missing"],
        }
    )
    paper_artifact_manifest_verification = (
        verify_paper_artifact_manifest(paper_manifest_path, repo_root=root)
        if paper_manifest_path.is_file()
        else {
            "valid": False,
            "manifest_path": str(paper_manifest_path),
            "checked_artifact_count": 0,
            "missing_count": None,
            "errors": ["paper artifact manifest missing"],
        }
    )
    privacy_training_audit_verification = (
        verify_privacy_training_audit_report(
            privacy_training_audit_path,
            repo_root=root,
            reports_dir=reports_dir,
        )
        if privacy_training_audit_path.is_file()
        else {
            "valid": False,
            "report_path": str(privacy_training_audit_path),
            "run_count": 0,
            "leaked_non_member_count": None,
            "errors": ["privacy training audit missing"],
        }
    )
    preregistration_plan_verification = (
        verify_preregistration_plan(preregistration_path)
        if preregistration_path.is_file()
        else {
            "valid": False,
            "plan_path": str(preregistration_path),
            "planned_study_count": 0,
            "errors": ["preregistration plan missing"],
        }
    )
    paper_consistency_verification = (
        verify_paper_consistency_report(
            paper_consistency_path,
            repo_root=root,
            reports_dir=reports_dir,
        )
        if paper_consistency_path.is_file()
        else {
            "valid": False,
            "report_path": str(paper_consistency_path),
            "checked_count": 0,
            "errors": ["paper consistency report missing"],
        }
    )
    test_evidence = (
        run_unit_tests(root)
        if run_tests
        else {
            "passed": False,
            "return_code": None,
            "test_count": None,
            "duration_seconds": None,
            "command": "not run; pass --run-tests",
        }
    )
    return evaluate_submission_readiness(
        registry=load_module_registry(),
        result_cards=result_cards,
        model_run_cards=model_run_cards,
        panel=panel,
        artifact_presence=artifact_presence,
        manifest_verifications=manifest_verifications,
        privacy_training_audit_verification=(
            privacy_training_audit_verification
        ),
        refusal_annotation_validation=refusal_annotation_validation,
        preregistration_plan_verification=(
            preregistration_plan_verification
        ),
        paper_consistency_verification=paper_consistency_verification,
        experiment_config_manifest_verification=(
            experiment_config_manifest_verification
        ),
        paper_artifact_manifest_verification=(
            paper_artifact_manifest_verification
        ),
        git_provenance=collect_git_provenance(root),
        test_evidence=test_evidence,
    )


def render_submission_readiness_markdown(
    audit: Mapping[str, Any],
) -> str:
    lines = [
        "# FairBench Submission Readiness Audit",
        "",
        f"- Generated at: `{audit.get('generated_at')}`",
        (
            "- Paper artifact ready: "
            f"`{audit.get('paper_artifact_ready')}`"
        ),
        (
            "- FairBench v1 complete: "
            f"`{audit.get('fairbench_v1_complete')}`"
        ),
        f"- Scope: {audit.get('paper_artifact_scope')}",
        "",
        "## Critical Checks",
        "",
        "| check | status | critical | summary |",
        "| --- | --- | --- | --- |",
    ]
    for check in audit.get("checks", []):
        if not isinstance(check, Mapping):
            continue
        lines.append(
            f"| {check.get('check_id')} | {check.get('status')} | "
            f"{check.get('critical')} | {check.get('summary')} |"
        )
    lines.extend(["", "## Suite Completion Blockers", ""])
    for blocker in audit.get("suite_completion_blockers", []):
        if isinstance(blocker, Mapping):
            lines.append(
                f"- `{blocker.get('blocker_id')}`: "
                f"{blocker.get('summary')}"
            )
    lines.extend(["", "## Supported Claims", ""])
    lines.extend(
        f"- {claim}" for claim in audit.get("supported_claims", [])
    )
    lines.extend(["", "## Unsupported Claims", ""])
    lines.extend(
        f"- {claim}" for claim in audit.get("unsupported_claims", [])
    )
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```powershell",
            (
                "python -m fairbench.release_audit --repo-root . "
                "--reports-dir reports --output-dir reports/audits "
                "--run-tests"
            ),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_submission_readiness_artifacts(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
    output_dir: str | Path = "reports/audits",
    run_tests: bool = False,
) -> dict[str, Any]:
    audit = build_submission_readiness(
        repo_root=repo_root,
        reports_dir=reports_dir,
        run_tests=run_tests,
    )
    root = Path(repo_root).resolve()
    output_root = _resolve(root, output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / "submission_readiness.json"
    markdown_path = output_root / "submission_readiness.md"
    write_json(json_path, audit)
    markdown_path.write_text(
        render_submission_readiness_markdown(audit),
        encoding="utf-8",
    )
    return {
        "paper_artifact_ready": audit["paper_artifact_ready"],
        "fairbench_v1_complete": audit["fairbench_v1_complete"],
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "check_summary": audit["check_summary"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the scoped FairBench paper artifact without claiming "
            "the full v1 suite is complete."
        )
    )
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--output-dir", default="reports/audits")
    parser.add_argument("--run-tests", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = write_submission_readiness_artifacts(
        repo_root=args.repo_root,
        reports_dir=args.reports_dir,
        output_dir=args.output_dir,
        run_tests=args.run_tests,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["paper_artifact_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
