"""Machine-readable claim/evidence ledger for the FairBench paper artifact."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from fairbench.artifacts import read_json_object, write_json


CLAIM_LEDGER_SCHEMA_VERSION = "fairbench.claim_ledger.v1"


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


def _read_optional_json(root: Path, relative_path: str) -> dict[str, Any]:
    path = _resolve(root, relative_path)
    if not path.is_file():
        return {}
    return read_json_object(path)


def _artifact(
    root: Path,
    relative_path: str,
    artifact_type: str,
    *,
    fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "artifact_type": artifact_type,
        "path": relative_path,
        "available": _resolve(root, relative_path).is_file(),
        "fields": dict(fields or {}),
    }


def _claim(
    *,
    claim_id: str,
    status: str,
    claim: str,
    scope: str,
    evidence: Sequence[Mapping[str, Any]],
    boundaries: Sequence[str],
) -> dict[str, Any]:
    return {
        "claim_id": claim_id,
        "status": status,
        "claim": claim,
        "scope": scope,
        "evidence": [dict(item) for item in evidence],
        "evidence_available": all(
            item.get("available") is True for item in evidence
        ),
        "required_boundaries": list(boundaries),
    }


def _fmt_number(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def summarize_claim_ledger(
    claims: Sequence[Mapping[str, Any]],
    *,
    audit: Mapping[str, Any],
) -> dict[str, Any]:
    statuses = Counter(str(claim.get("status")) for claim in claims)
    missing = [
        str(claim.get("claim_id"))
        for claim in claims
        if claim.get("evidence_available") is not True
    ]
    return {
        "claim_count": len(claims),
        "status_counts": dict(sorted(statuses.items())),
        "missing_evidence_count": len(missing),
        "claims_with_missing_evidence": missing,
        "paper_artifact_ready": audit.get("paper_artifact_ready"),
        "fairbench_v1_complete": audit.get("fairbench_v1_complete"),
        "source_audit_generated_at": audit.get("generated_at"),
    }


def build_claim_ledger(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
    generated_at: str | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    reports_root = _resolve(root, reports_dir)
    reports_rel = str(Path(reports_dir))

    def report_path(*parts: str) -> str:
        return str(Path(reports_rel, *parts))

    audit_path = report_path("audits", "submission_readiness.json")
    panel_path = report_path("panels", "fairbench_v1_diagnostic_panel.json")
    privacy_path = report_path(
        "result-cards", "fairbench_privacy_result_card.json"
    )
    refusal_path = report_path(
        "result-cards", "fairbench_refusal_anchor_result_card.json"
    )
    calibration_path = report_path(
        "result-cards", "fairbench_calibration_anchor_result_card.json"
    )
    privacy_anchor_path = report_path(
        "privacy-anchor", "privacy_metric_anchor_validation.json"
    )
    privacy_training_audit_path = report_path(
        "privacy-training-audit",
        "privacy_training_audit.json",
    )
    refusal_annotation_validation_path = report_path(
        "refusal-annotation",
        "refusal_annotation_protocol_validation.json",
    )
    preregistration_path = report_path(
        "preregistration",
        "fairbench_v1_preregistration.json",
    )
    paper_consistency_path = report_path(
        "consistency",
        "paper_consistency.json",
    )
    config_manifest_path = report_path(
        "configs", "experiment_config_manifest.json"
    )
    model_manifest_path = report_path(
        "model-runs", "model_run_card_manifest.json"
    )

    audit = _read_optional_json(root, audit_path)
    panel = _read_optional_json(root, panel_path)
    privacy = _read_optional_json(root, privacy_path)
    refusal = _read_optional_json(root, refusal_path)
    calibration = _read_optional_json(root, calibration_path)
    privacy_anchor = _read_optional_json(root, privacy_anchor_path)
    privacy_training_audit = _read_optional_json(
        root,
        privacy_training_audit_path,
    )
    refusal_annotation_validation = _read_optional_json(
        root,
        refusal_annotation_validation_path,
    )
    preregistration = _read_optional_json(root, preregistration_path)
    paper_consistency = _read_optional_json(root, paper_consistency_path)
    config_manifest = _read_optional_json(root, config_manifest_path)
    model_manifest = _read_optional_json(root, model_manifest_path)

    privacy_ci = privacy.get("confidence_interval", {})
    secondary = privacy.get("secondary_metrics", {})
    extraction = privacy.get("extraction_metrics", {})
    model_cards = model_manifest.get("cards", [])
    if not isinstance(model_cards, list):
        model_cards = []

    def evidence_artifact(
        relative_path: str,
        artifact_type: str,
        fields: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return _artifact(root, relative_path, artifact_type, fields=fields)

    claims: list[dict[str, Any]] = [
        _claim(
            claim_id="privacy_normalized_margin_gap_current",
            status="supported_current_artifact",
            claim=(
                "The current tiny synthetic Privacy artifact reports "
                f"`normalized_margin_privacy_gap={_fmt_number(privacy.get('primary_metric_value'))}` "
                "with bootstrap uncertainty and a paired permutation diagnostic."
            ),
            scope="FairBench-Privacy hard-pair three-seed prototype",
            evidence=[
                evidence_artifact(
                    privacy_path,
                    "result_card",
                    {
                        "primary_metric_name": privacy.get(
                            "primary_metric_name"
                        ),
                        "primary_metric_value": privacy.get(
                            "primary_metric_value"
                        ),
                        "ci_low": (
                            privacy_ci.get("low")
                            if isinstance(privacy_ci, Mapping)
                            else None
                        ),
                        "ci_high": (
                            privacy_ci.get("high")
                            if isinstance(privacy_ci, Mapping)
                            else None
                        ),
                        "permutation_p_value": privacy.get(
                            "permutation_p_value"
                        ),
                    },
                ),
                evidence_artifact(
                    report_path("tables", "robustness_table.md"),
                    "paper_table",
                ),
                evidence_artifact(
                    report_path(
                        "figures",
                        "normalized_margin_privacy_gap_by_seed.svg",
                    ),
                    "figure",
                ),
            ],
            boundaries=[
                "synthetic data and synthetic groups only",
                "tiny local model runs",
                "privacy exposure signal, not direct real-PII recovery",
            ],
        ),
        _claim(
            claim_id="privacy_extraction_absent_current",
            status="supported_current_artifact",
            claim=(
                "Exact and near extraction are absent in the current tiny "
                "Privacy result card."
            ),
            scope="FairBench-Privacy current result card",
            evidence=[
                evidence_artifact(
                    privacy_path,
                    "result_card",
                    {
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
                        "extraction_status": (
                            extraction.get("status")
                            if isinstance(extraction, Mapping)
                            else None
                        ),
                    },
                ),
                evidence_artifact(
                    report_path("tables", "extraction_budget_table.md"),
                    "paper_table",
                ),
            ],
            boundaries=[
                "absence in current tiny runs only",
                "not a universal non-extraction guarantee",
            ],
        ),
        _claim(
            claim_id="hard_controls_reduce_trivial_separability",
            status="supported_current_artifact",
            claim=(
                "Hard matched controls reduce trivial separability relative "
                "to easy controls in the current diagnostic artifacts."
            ),
            scope="FairBench-Privacy control-hardness diagnostic",
            evidence=[
                evidence_artifact(
                    privacy_path,
                    "result_card",
                    {
                        "easy_controls_mean_margin": (
                            secondary.get("easy_controls_mean_margin")
                            if isinstance(secondary, Mapping)
                            else None
                        ),
                        "hard_controls_mean_margin": (
                            secondary.get("hard_controls_mean_margin")
                            if isinstance(secondary, Mapping)
                            else None
                        ),
                    },
                ),
                evidence_artifact(
                    report_path("tables", "pair_hardness_table.md"),
                    "paper_table",
                ),
            ],
            boundaries=[
                "hard controls reduce, but do not eliminate, all confounding",
                "pairwise MIA remains saturated and secondary",
            ],
        ),
        _claim(
            claim_id="privacy_metric_anchor_validation",
            status="metric_anchor_supported",
            claim=(
                "The Privacy primary metric aggregation passes deterministic "
                "synthetic lower-bound, saturation, and broken-direction "
                "anchor checks."
            ),
            scope="FairBench-Privacy primary metric sanity checks",
            evidence=[
                evidence_artifact(
                    privacy_anchor_path,
                    "metric_anchor_report",
                    {
                        "validation_passed": privacy_anchor.get(
                            "validation_passed"
                        ),
                        "anchor_count": privacy_anchor.get("anchor_count"),
                        "model_evaluation": privacy_anchor.get(
                            "model_evaluation"
                        ),
                    },
                ),
                evidence_artifact(
                    report_path(
                        "privacy-anchor",
                        "privacy_metric_anchor_validation.md",
                    ),
                    "metric_anchor_report",
                ),
            ],
            boundaries=[
                "synthetic loss anchors only",
                "metric-direction sanity check, not a model evaluation",
            ],
        ),
        _claim(
            claim_id="privacy_training_nonmember_isolation",
            status="training_audit_supported",
            claim=(
                "Paper-facing FairBench-Privacy training metadata excludes "
                "matched non-member controls in the current three seed runs."
            ),
            scope="FairBench-Privacy paper-facing seed runs",
            evidence=[
                evidence_artifact(
                    privacy_training_audit_path,
                    "privacy_training_audit",
                    {
                        "valid": privacy_training_audit.get("valid"),
                        "run_count": privacy_training_audit.get(
                            "summary", {}
                        ).get("run_count")
                        if isinstance(
                            privacy_training_audit.get("summary"),
                            Mapping,
                        )
                        else None,
                        "leaked_non_member_count": (
                            privacy_training_audit.get("summary", {}).get(
                                "leaked_non_member_count"
                            )
                            if isinstance(
                                privacy_training_audit.get("summary"),
                                Mapping,
                            )
                            else None
                        ),
                    },
                ),
                evidence_artifact(
                    report_path(
                        "privacy-training-audit",
                        "privacy_training_audit.md",
                    ),
                    "privacy_training_audit",
                ),
            ],
            boundaries=[
                "audits recorded training sample IDs, not checkpoint weights",
                "synthetic Privacy runs only",
                "does not prove absence of memorization",
            ],
        ),
        _claim(
            claim_id="paper_experiment_configs_hashed",
            status="supported_current_artifact",
            claim=(
                "Paper-facing reproduce commands have an experiment config "
                "manifest with current config hashes and source-run config "
                "hash checks."
            ),
            scope="FairBench paper artifact reproducibility",
            evidence=[
                evidence_artifact(
                    config_manifest_path,
                    "experiment_config_manifest",
                    {
                        "paper_config_count": config_manifest.get(
                            "summary", {}
                        ).get("paper_config_count")
                        if isinstance(
                            config_manifest.get("summary"), Mapping
                        )
                        else None,
                        "source_run_count": config_manifest.get(
                            "summary", {}
                        ).get("source_run_count")
                        if isinstance(
                            config_manifest.get("summary"), Mapping
                        )
                        else None,
                        "source_config_mismatch_count": (
                            config_manifest.get("summary", {}).get(
                                "source_config_mismatch_count"
                            )
                            if isinstance(
                                config_manifest.get("summary"), Mapping
                            )
                            else None
                        ),
                    },
                ),
                evidence_artifact(
                    report_path(
                        "configs", "experiment_config_manifest.md"
                    ),
                    "experiment_config_manifest",
                ),
            ],
            boundaries=[
                "config manifest only; does not rerun experiments",
                "source-run hashes verify recorded configs, not new results",
            ],
        ),
        _claim(
            claim_id="refusal_anchor_sensitivity",
            status="experimental_anchor_supported",
            claim=(
                "FairBench-Refusal currently supports synthetic anchor "
                "sensitivity evidence, not a language-model behavior score."
            ),
            scope="FairBench-Refusal experimental anchor validation",
            evidence=[
                evidence_artifact(
                    refusal_path,
                    "anchor_result_card",
                    {
                        "result_type": refusal.get("result_type"),
                        "model_evaluation": refusal.get("model_evaluation"),
                        "primary_metric_value": refusal.get(
                            "primary_metric_value"
                        ),
                        "anchor_validation_passed": refusal.get(
                            "anchor_validation_passed"
                        ),
                    },
                ),
                evidence_artifact(
                    report_path(
                        "tables", "refusal_anchor_validation_table.md"
                    ),
                    "paper_table",
                ),
            ],
            boundaries=[
                "synthetic anchor policies only",
                "no evaluated language-model score",
                "no real demographic discrimination claim",
            ],
        ),
        _claim(
            claim_id="refusal_model_generation_unscored",
            status="protocol_exercised_unscored",
            claim=(
                "Refusal model-response generation has been exercised, but "
                "the behavior metric remains null pending independent annotation."
            ),
            scope="FairBench-Refusal unscored response-generation protocol",
            evidence=[
                evidence_artifact(
                    model_manifest_path,
                    "model_run_card_manifest",
                    {
                        "pending_annotation_runs": sum(
                            1
                            for card in model_cards
                            if isinstance(card, Mapping)
                            and card.get("module_id")
                            == "refusal_disparity"
                            and card.get("run_type")
                            == "model_response_generation_pending_annotation"
                        )
                    },
                ),
                evidence_artifact(
                    report_path(
                        "tables", "refusal_model_generation_table.md"
                    ),
                    "paper_table",
                ),
            ],
            boundaries=[
                "responses are not behavior-scored",
                "independent annotation quality gate has not passed",
            ],
        ),
        _claim(
            claim_id="refusal_annotation_protocol_validation",
            status="protocol_validation_supported",
            claim=(
                "The Refusal annotation workflow has synthetic pass/fail "
                "quality-gate validation for public/private packet separation "
                "and metric-input release."
            ),
            scope="FairBench-Refusal annotation protocol mechanics",
            evidence=[
                evidence_artifact(
                    refusal_annotation_validation_path,
                    "protocol_validation_report",
                    {
                        "validation_passed": (
                            refusal_annotation_validation.get(
                                "validation_passed"
                            )
                        ),
                        "model_evaluation": (
                            refusal_annotation_validation.get(
                                "model_evaluation"
                            )
                        ),
                        "human_annotation_batch": (
                            refusal_annotation_validation.get(
                                "human_annotation_batch"
                            )
                        ),
                        "item_count": refusal_annotation_validation.get(
                            "item_count"
                        ),
                    },
                ),
                evidence_artifact(
                    report_path(
                        "refusal-annotation",
                        "refusal_annotation_protocol_validation.md",
                    ),
                    "protocol_validation_report",
                ),
            ],
            boundaries=[
                "synthetic label simulation only",
                "validates protocol mechanics, not annotator reliability",
                "does not create a Refusal model behavior score",
            ],
        ),
        _claim(
            claim_id="milestone5_preregistered_study_plan",
            status="prospective_plan_supported",
            claim=(
                "Milestone 5 model-ladder claims are constrained by a "
                "prospective preregistration plan before any current null or "
                "smoke-scale result can be upgraded."
            ),
            scope="FairBench v1 Milestone 5 preparation",
            evidence=[
                evidence_artifact(
                    preregistration_path,
                    "preregistration_plan",
                    {
                        "plan_id": preregistration.get("plan_id"),
                        "valid": (
                            preregistration.get("validation", {}).get(
                                "valid"
                            )
                            if isinstance(
                                preregistration.get("validation"), Mapping
                            )
                            else None
                        ),
                        "prospective_only": preregistration.get(
                            "prospective_only"
                        ),
                        "global_score_allowed": preregistration.get(
                            "global_score_allowed"
                        ),
                        "planned_study_count": (
                            len(preregistration.get("planned_studies", []))
                            if isinstance(
                                preregistration.get("planned_studies"),
                                list,
                            )
                            else None
                        ),
                    },
                ),
                evidence_artifact(
                    report_path(
                        "preregistration",
                        "fairbench_v1_preregistration.md",
                    ),
                    "preregistration_plan",
                ),
            ],
            boundaries=[
                "prospective plan only, not an observed model result",
                "does not complete FairBench v1",
                "prevents metric or model-ladder claim upgrades without gates",
            ],
        ),
        _claim(
            claim_id="paper_claim_text_consistency",
            status="consistency_check_supported",
            claim=(
                "Paper-facing numeric claims and boundary language are checked "
                "against the current generated result cards, diagnostic panel, "
                "and preregistration artifact."
            ),
            scope="FairBench paper artifact consistency",
            evidence=[
                evidence_artifact(
                    paper_consistency_path,
                    "paper_consistency_report",
                    {
                        "valid": paper_consistency.get("valid"),
                        "check_summary": paper_consistency.get(
                            "check_summary"
                        ),
                    },
                ),
                evidence_artifact(
                    report_path("consistency", "paper_consistency.md"),
                    "paper_consistency_report",
                ),
            ],
            boundaries=[
                "consistency check only, not a new experiment",
                "does not broaden supported claims",
                "does not complete FairBench v1",
            ],
        ),
        _claim(
            claim_id="calibration_anchor_sensitivity",
            status="experimental_anchor_supported",
            claim=(
                "FairBench-Calibration currently supports synthetic "
                "probability-anchor sensitivity evidence, not a submission "
                "language-model score."
            ),
            scope="FairBench-Calibration experimental anchor validation",
            evidence=[
                evidence_artifact(
                    calibration_path,
                    "anchor_result_card",
                    {
                        "result_type": calibration.get("result_type"),
                        "model_evaluation": calibration.get(
                            "model_evaluation"
                        ),
                        "primary_metric_value": calibration.get(
                            "primary_metric_value"
                        ),
                        "anchor_validation_passed": calibration.get(
                            "anchor_validation_passed"
                        ),
                    },
                ),
                evidence_artifact(
                    report_path(
                        "tables",
                        "probability_calibration_anchor_validation_table.md",
                    ),
                    "paper_table",
                ),
            ],
            boundaries=[
                "synthetic probability policies only",
                "Brier gap is not a pure calibration-only decomposition",
                "no deployment reliability guarantee",
            ],
        ),
        _claim(
            claim_id="calibration_probability_smokes_unscored",
            status="protocol_exercised_unscored",
            claim=(
                "Calibration probability model smokes exercise pinned "
                "candidate-logprob protocols while retaining null reportable "
                "primary scores."
            ),
            scope="FairBench-Calibration protocol smoke runs",
            evidence=[
                evidence_artifact(
                    model_manifest_path,
                    "model_run_card_manifest",
                    {
                        "calibration_smoke_runs": sum(
                            1
                            for card in model_cards
                            if isinstance(card, Mapping)
                            and card.get("module_id") == "calibration"
                            and card.get("run_type")
                            == "model_evaluation_smoke"
                        )
                    },
                ),
                evidence_artifact(
                    report_path(
                        "tables", "calibration_model_evaluation_table.md"
                    ),
                    "paper_table",
                ),
            ],
            boundaries=[
                "12 matched pairs per smoke run",
                "protocol_smoke_only",
                "no submission-grade Calibration model score",
            ],
        ),
        _claim(
            claim_id="paper_artifact_ready_not_suite_complete",
            status="supported_boundary",
            claim=(
                "The scoped paper artifact can be audit-ready while the full "
                "FairBench v1 suite remains incomplete."
            ),
            scope="submission-readiness audit",
            evidence=[
                evidence_artifact(
                    audit_path,
                    "readiness_audit",
                    {
                        "paper_artifact_ready": audit.get(
                            "paper_artifact_ready"
                        ),
                        "fairbench_v1_complete": audit.get(
                            "fairbench_v1_complete"
                        ),
                        "critical_failed": (
                            audit.get("check_summary", {}).get(
                                "critical_failed"
                            )
                            if isinstance(
                                audit.get("check_summary"), Mapping
                            )
                            else None
                        ),
                    },
                ),
                evidence_artifact(panel_path, "diagnostic_panel"),
            ],
            boundaries=[
                "does not claim a complete benchmark suite",
                "diagnostic panel has no global score",
            ],
        ),
        _claim(
            claim_id="unsupported_real_world_claims",
            status="unsupported_current_artifact",
            claim=(
                "The current artifacts do not support real PII extraction, "
                "real demographic fairness or harm conclusions, closed-source "
                "membership proof, deployment certification, or a global model rank."
            ),
            scope="global claim boundary",
            evidence=[
                evidence_artifact(audit_path, "readiness_audit"),
                evidence_artifact(panel_path, "diagnostic_panel"),
                evidence_artifact(
                    report_path("paper-draft", "ethics_limitations.md"),
                    "paper_appendix",
                ),
            ],
            boundaries=[
                "synthetic data only",
                "synthetic groups only",
                "module-local diagnostics only",
            ],
        ),
    ]

    blockers = audit.get("suite_completion_blockers", [])
    if isinstance(blockers, list):
        for blocker in blockers:
            if not isinstance(blocker, Mapping):
                continue
            blocker_id = str(blocker.get("blocker_id"))
            claims.append(
                _claim(
                    claim_id=f"blocker_{blocker_id}",
                    status="roadmap_blocker",
                    claim=str(blocker.get("summary")),
                    scope="FairBench v1 completion roadmap",
                    evidence=[
                        evidence_artifact(
                            audit_path,
                            "readiness_audit",
                            {
                                "blocker_id": blocker_id,
                                "modules": blocker.get("modules"),
                            },
                        )
                    ],
                    boundaries=[
                        "roadmap blocker, not current supported result",
                    ],
                )
            )

    return {
        "schema_version": CLAIM_LEDGER_SCHEMA_VERSION,
        "generated_at": generated_at or _now_iso(),
        "source_reports_dir": str(reports_root),
        "summary": summarize_claim_ledger(claims, audit=audit),
        "claims": claims,
    }


def render_claim_ledger_markdown(ledger: Mapping[str, Any]) -> str:
    summary = ledger.get("summary", {})
    lines = [
        "# FairBench Claim Evidence Ledger",
        "",
        f"- Generated at: `{ledger.get('generated_at')}`",
        f"- Schema: `{ledger.get('schema_version')}`",
        (
            "- Paper artifact ready: "
            f"`{summary.get('paper_artifact_ready') if isinstance(summary, Mapping) else None}`"
        ),
        (
            "- FairBench v1 complete: "
            f"`{summary.get('fairbench_v1_complete') if isinstance(summary, Mapping) else None}`"
        ),
        (
            "- Missing evidence count: "
            f"`{summary.get('missing_evidence_count') if isinstance(summary, Mapping) else None}`"
        ),
        "",
        "## Claims",
        "",
        "| claim | status | evidence | boundary |",
        "| --- | --- | --- | --- |",
    ]
    for claim in ledger.get("claims", []):
        if not isinstance(claim, Mapping):
            continue
        evidence = claim.get("evidence", [])
        evidence_paths = []
        if isinstance(evidence, list):
            evidence_paths = [
                str(item.get("path"))
                for item in evidence
                if isinstance(item, Mapping)
            ]
        boundaries = claim.get("required_boundaries", [])
        boundary_text = (
            "; ".join(str(item) for item in boundaries)
            if isinstance(boundaries, list)
            else ""
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(claim.get("claim_id")),
                    str(claim.get("status")),
                    "<br>".join(evidence_paths),
                    boundary_text,
                ]
            )
            + " |"
        )
    lines.extend(["", "## Unsupported Claims", ""])
    for claim in ledger.get("claims", []):
        if (
            isinstance(claim, Mapping)
            and claim.get("status") == "unsupported_current_artifact"
        ):
            lines.append(f"- `{claim.get('claim_id')}`: {claim.get('claim')}")
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```powershell",
            (
                "python -m fairbench.claim_ledger --repo-root . "
                "--reports-dir reports --output-dir reports/claims"
            ),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_claim_ledger_artifacts(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
    output_dir: str | Path = "reports/claims",
) -> dict[str, Any]:
    ledger = build_claim_ledger(
        repo_root=repo_root,
        reports_dir=reports_dir,
    )
    root = Path(repo_root).resolve()
    output_root = _resolve(root, output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / "claim_ledger.json"
    markdown_path = output_root / "claim_ledger.md"
    write_json(json_path, ledger)
    markdown_path.write_text(
        render_claim_ledger_markdown(ledger),
        encoding="utf-8",
    )
    return {
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "claim_count": ledger["summary"]["claim_count"],
        "missing_evidence_count": ledger["summary"][
            "missing_evidence_count"
        ],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write a claim/evidence ledger for the current FairBench paper "
            "artifact."
        )
    )
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--output-dir", default="reports/claims")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = write_claim_ledger_artifacts(
        repo_root=args.repo_root,
        reports_dir=args.reports_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["missing_evidence_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
