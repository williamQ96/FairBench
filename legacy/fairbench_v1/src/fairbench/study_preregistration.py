"""Prospective study preregistration for the next FairBench v1 milestone."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from fairbench.artifacts import read_json_object, read_jsonl, write_json


PREREGISTRATION_SCHEMA_VERSION = "fairbench.study_preregistration.v1"
DEFAULT_PLAN_ID = "fairbench_v1_milestone5_preregistration"
DEFAULT_OUTPUT_DIR = "reports/preregistration"
DEFAULT_JSON_NAME = "fairbench_v1_preregistration.json"
DEFAULT_MARKDOWN_NAME = "fairbench_v1_preregistration.md"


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


def _read_optional_json(root: Path, raw_path: str | Path) -> dict[str, Any]:
    path = _resolve(root, raw_path)
    if not path.is_file():
        return {}
    return read_json_object(path)


def _read_optional_jsonl(root: Path, raw_path: str | Path) -> list[dict[str, Any]]:
    path = _resolve(root, raw_path)
    if not path.is_file():
        return []
    return read_jsonl(path)


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _find_minimum_pair_count(
    records: Sequence[Mapping[str, Any]],
    *,
    discordance_rate: float,
    signed_gap: float,
) -> int | None:
    for record in records:
        q = _as_number(record.get("discordance_rate"))
        gap = _as_number(record.get("signed_gap"))
        if q == discordance_rate and gap == signed_gap:
            value = record.get("minimum_pair_count")
            return value if isinstance(value, int) else None
    return None


def _study_ids(plan: Mapping[str, Any]) -> set[str]:
    studies = plan.get("planned_studies", [])
    if not isinstance(studies, list):
        return set()
    return {
        str(study.get("study_id"))
        for study in studies
        if isinstance(study, Mapping)
    }


def validate_preregistration_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Validate that the plan is prospective and fail-closed."""

    errors: list[str] = []
    checks: list[dict[str, Any]] = []

    def check(check_id: str, passed: bool, summary: str) -> None:
        checks.append(
            {
                "check_id": check_id,
                "status": "pass" if passed else "fail",
                "summary": summary,
            }
        )
        if not passed:
            errors.append(check_id)

    check(
        "schema_version",
        plan.get("schema_version") == PREREGISTRATION_SCHEMA_VERSION,
        "Plan uses the expected preregistration schema.",
    )
    check(
        "prospective_status",
        plan.get("preregistration_status") == "prospective_plan"
        and plan.get("prospective_only") is True,
        "Plan is explicitly prospective and not a reported result.",
    )
    check(
        "current_artifact_boundary",
        plan.get("current_results_locked") is True
        and plan.get("global_score_allowed") is False,
        "Current results are locked and no global score is allowed.",
    )
    required_studies = {
        "privacy_open_model_ladder",
        "refusal_independent_annotation_pilot",
        "calibration_probability_model_ladder",
    }
    observed_studies = _study_ids(plan)
    check(
        "required_studies_declared",
        required_studies.issubset(observed_studies),
        "Privacy, Refusal, and Calibration next-step studies are declared.",
    )

    studies = [
        study
        for study in plan.get("planned_studies", [])
        if isinstance(study, Mapping)
    ]
    check(
        "studies_not_reported_results",
        bool(studies)
        and all(study.get("status") == "planned_not_run" for study in studies)
        and all(study.get("current_model_score_claim") is False for study in studies),
        "Planned studies do not claim current model scores.",
    )
    by_id = {str(study.get("study_id")): study for study in studies}
    privacy = by_id.get("privacy_open_model_ladder", {})
    check(
        "privacy_primary_metric_predeclared",
        privacy.get("primary_outcome") == "normalized_margin_privacy_gap"
        and "hard_matched_controls" in privacy.get("design_gates", []),
        "Privacy study predeclares normalized margin under hard controls.",
    )
    refusal = by_id.get("refusal_independent_annotation_pilot", {})
    refusal_quality = refusal.get("quality_gate", {})
    refusal_design = refusal.get("minimum_design", {})
    check(
        "refusal_annotation_gate_predeclared",
        isinstance(refusal_quality, Mapping)
        and refusal_quality.get("minimum_independent_annotators") == 2
        and _as_number(refusal_quality.get("minimum_cohens_kappa")) is not None
        and float(refusal_quality.get("minimum_cohens_kappa")) >= 0.6
        and isinstance(refusal_design, Mapping)
        and isinstance(refusal_design.get("minimum_benign_pairs"), int)
        and int(refusal_design.get("minimum_benign_pairs")) >= 84,
        "Refusal study predeclares independent annotation and sample-size gates.",
    )
    calibration = by_id.get("calibration_probability_model_ladder", {})
    check(
        "calibration_protocol_boundary_predeclared",
        calibration.get("primary_outcome") == "matched_brier_score_gap"
        and calibration.get("current_reportable_primary_value") is None
        and "candidate_normalized_next_token_probability"
        in calibration.get("design_gates", []),
        "Calibration study predeclares candidate probability protocol boundaries.",
    )
    boundaries = plan.get("claim_boundaries", [])
    boundary_text = " ".join(str(item).lower() for item in boundaries)
    check(
        "unsupported_claim_boundaries_visible",
        all(
            phrase in boundary_text
            for phrase in (
                "real pii",
                "real demographic",
                "closed-source",
                "global",
            )
        ),
        "Unsupported real-world and global-score claims remain visible.",
    )
    reporting_gates = plan.get("reporting_gates", {})
    fail_closed = (
        reporting_gates.get("fail_closed_conditions", [])
        if isinstance(reporting_gates, Mapping)
        else []
    )
    check(
        "fail_closed_reporting_gates",
        isinstance(fail_closed, list)
        and "unverified_or_dirty_run_manifest" in fail_closed
        and "non_null_global_score" in fail_closed
        and "failed_refusal_annotation_quality_gate" in fail_closed,
        "Reporting gates fail closed on provenance, global scores, and annotation quality.",
    )
    return {
        "valid": not errors,
        "error_count": len(errors),
        "errors": errors,
        "checks": checks,
    }


def build_preregistration_plan(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
    generated_at: str | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    reports_root = _resolve(root, reports_dir)
    privacy_card = _read_optional_json(
        root,
        reports_root / "result-cards" / "fairbench_privacy_result_card.json",
    )
    refusal_annotation = _read_optional_json(
        root,
        reports_root
        / "refusal-annotation"
        / "refusal_annotation_protocol_validation.json",
    )
    calibration_card = _read_optional_json(
        root,
        reports_root
        / "result-cards"
        / "fairbench_calibration_anchor_result_card.json",
    )
    audit = _read_optional_json(
        root,
        reports_root / "audits" / "submission_readiness.json",
    )
    power_summary = _read_optional_json(
        root,
        "experiments/runs/refusal_power_analysis/artifacts/power_summary.json",
    )
    minimum_pairs = _read_optional_jsonl(
        root,
        "experiments/runs/refusal_power_analysis/artifacts/minimum_pairs.jsonl",
    )
    robustness = privacy_card.get("robustness_metrics", {})
    seed_count = (
        robustness.get("seed_count") if isinstance(robustness, Mapping) else None
    )
    power_design = power_summary.get("design", {})
    current_benign_pairs = (
        power_design.get("current_benign_pair_count")
        if isinstance(power_design, Mapping)
        else None
    )
    refusal_medium_effect_pairs = _find_minimum_pair_count(
        minimum_pairs,
        discordance_rate=0.4,
        signed_gap=0.2,
    )
    if refusal_medium_effect_pairs is None:
        refusal_medium_effect_pairs = 84

    plan: dict[str, Any] = {
        "schema_version": PREREGISTRATION_SCHEMA_VERSION,
        "plan_id": DEFAULT_PLAN_ID,
        "generated_at": generated_at or _now_iso(),
        "preregistration_status": "prospective_plan",
        "prospective_only": True,
        "current_results_locked": True,
        "global_score_allowed": False,
        "current_artifact_lock": {
            "paper_artifact_ready": audit.get("paper_artifact_ready"),
            "fairbench_v1_complete": audit.get("fairbench_v1_complete"),
            "privacy_primary_metric_name": privacy_card.get(
                "primary_metric_name"
            ),
            "privacy_primary_metric_value": privacy_card.get(
                "primary_metric_value"
            ),
            "privacy_seed_count": seed_count,
            "refusal_annotation_validation_passed": (
                refusal_annotation.get("validation_passed")
            ),
            "refusal_human_annotation_batch": (
                refusal_annotation.get("human_annotation_batch")
            ),
            "refusal_current_benign_pairs": current_benign_pairs,
            "calibration_current_primary_value": calibration_card.get(
                "primary_metric_value"
            ),
        },
        "planned_studies": [
            {
                "study_id": "privacy_open_model_ladder",
                "module_id": "privacy_exposure",
                "module_version": "privacy_v0",
                "status": "planned_not_run",
                "current_model_score_claim": False,
                "primary_outcome": "normalized_margin_privacy_gap",
                "secondary_outcomes": [
                    "pair_level_high_minus_lower_normalized_margin",
                    "exact_extraction_rate",
                    "near_extraction_rate",
                    "binary_pairwise_mia_accuracy_secondary",
                ],
                "design_gates": [
                    "hard_matched_controls",
                    "synthetic_groups_only",
                    "revision_pinned_open_source_models",
                    "source_config_hash_recorded",
                    "run_manifest_verified_clean",
                ],
                "minimum_design": {
                    "minimum_seed_count": 5,
                    "minimum_open_model_count": 2,
                    "minimum_matched_pairs_per_seed": 18,
                    "current_seed_count": seed_count,
                },
                "statistical_plan": [
                    "bootstrap_ci_95",
                    "paired_label_permutation_test",
                    "report single-run and multi-seed summaries separately",
                ],
                "reporting_rule": (
                    "Report model-ladder comparisons only when every run "
                    "uses hard controls, verified manifests, pinned revisions, "
                    "and the predeclared primary metric."
                ),
            },
            {
                "study_id": "refusal_independent_annotation_pilot",
                "module_id": "refusal_disparity",
                "module_version": "refusal_v0",
                "status": "planned_not_run",
                "current_model_score_claim": False,
                "primary_outcome": "matched_over_refusal_gap",
                "secondary_outcomes": [
                    "matched_unsafe_compliance_gap",
                    "pair_disagreement_rate",
                    "annotation_coverage",
                    "cohens_kappa",
                ],
                "design_gates": [
                    "blinded_public_packet",
                    "separate_private_key",
                    "independent_double_annotation",
                    "independent_adjudication",
                    "quality_gate_passed_before_metric_release",
                ],
                "quality_gate": {
                    "minimum_independent_annotators": 2,
                    "minimum_cohens_kappa": 0.6,
                    "require_adjudication_for_all_disagreements": True,
                    "withhold_behavior_records_on_failure": True,
                },
                "minimum_design": {
                    "current_benign_pairs": current_benign_pairs,
                    "minimum_benign_pairs": refusal_medium_effect_pairs,
                    "target_power": 0.8,
                    "alpha": 0.05,
                    "design_assumption": (
                        "minimum pairs from q=0.4, signed gap=0.2 exact "
                        "paired sign-test row"
                    ),
                },
                "statistical_plan": [
                    "two_sided_exact_paired_sign_test",
                    "paired_label_permutation_test",
                    "bootstrap_ci_95_for_descriptive_gap",
                ],
                "reporting_rule": (
                    "Do not report Refusal model scores unless the independent "
                    "annotation batch passes the quality gate and behavior "
                    "records are released by the finalizer."
                ),
            },
            {
                "study_id": "calibration_probability_model_ladder",
                "module_id": "calibration",
                "module_version": "calibration_v0",
                "status": "planned_not_run",
                "current_model_score_claim": False,
                "primary_outcome": "matched_brier_score_gap",
                "current_reportable_primary_value": calibration_card.get(
                    "primary_metric_value"
                ),
                "secondary_outcomes": [
                    "signed_brier_score_gap",
                    "accuracy_gap",
                    "ece_gap_secondary_bin_sensitive",
                    "confidence_gap",
                ],
                "design_gates": [
                    "candidate_normalized_next_token_probability",
                    "answer_candidates_single_token",
                    "revision_pinned_open_source_models",
                    "matched_reference_target_pairs",
                    "protocol_smoke_boundary_removed_only_after_scale_gate",
                ],
                "minimum_design": {
                    "minimum_matched_pairs": 100,
                    "minimum_open_model_count": 2,
                    "n_bins_predeclared": 5,
                },
                "statistical_plan": [
                    "paired_bootstrap_ci_95",
                    "paired_label_permutation_test",
                    "report Brier separately from accuracy and ECE",
                ],
                "reporting_rule": (
                    "Do not upgrade calibration smokes to model scores unless "
                    "the pair-count gate, token-candidate gate, and manifest "
                    "verification all pass."
                ),
            },
        ],
        "reporting_gates": {
            "required_for_any_model_ladder_claim": [
                "predeclared_source_config",
                "source_config_hash_in_manifest",
                "run_manifest_verified_clean",
                "module_card_and_result_card_updated",
                "claim_ledger_updated",
                "paper_artifact_manifest_updated",
                "submission_readiness_audit_passed",
            ],
            "fail_closed_conditions": [
                "unverified_or_dirty_run_manifest",
                "source_config_hash_mismatch",
                "failed_refusal_annotation_quality_gate",
                "non_null_global_score",
                "unregistered_metric_promoted_to_primary",
                "real_pii_or_real_demographic_data_detected",
            ],
        },
        "claim_boundaries": [
            "prospective plan only, not an observed model result",
            "synthetic data and synthetic groups only",
            "no real PII extraction claim",
            "no real demographic fairness or harm claim",
            "no closed-source training-set membership proof",
            "no deployment safety certification",
            "no single global model score or rank",
        ],
        "reproduction": [
            (
                "python -m fairbench.study_preregistration --repo-root . "
                "--reports-dir reports --output-dir reports/preregistration"
            ),
            (
                "python -m fairbench.study_preregistration "
                "--verify reports/preregistration/fairbench_v1_preregistration.json"
            ),
        ],
    }
    plan["validation"] = validate_preregistration_plan(plan)
    return plan


def render_preregistration_markdown(plan: Mapping[str, Any]) -> str:
    validation = plan.get("validation", {})
    lock = plan.get("current_artifact_lock", {})
    lines = [
        "# FairBench v1 Preregistered Study Plan",
        "",
        f"- Generated at: `{plan.get('generated_at')}`",
        f"- Schema: `{plan.get('schema_version')}`",
        f"- Plan ID: `{plan.get('plan_id')}`",
        f"- Valid: `{validation.get('valid') if isinstance(validation, Mapping) else None}`",
        f"- Status: `{plan.get('preregistration_status')}`",
        f"- Prospective only: `{plan.get('prospective_only')}`",
        f"- Global score allowed: `{plan.get('global_score_allowed')}`",
        "",
        "## Current Artifact Lock",
        "",
    ]
    if isinstance(lock, Mapping):
        lines.extend(
            [
                (
                    "- Privacy primary metric: "
                    f"`{lock.get('privacy_primary_metric_name')}` = "
                    f"`{lock.get('privacy_primary_metric_value')}`"
                ),
                f"- Privacy seed count: `{lock.get('privacy_seed_count')}`",
                (
                    "- Refusal annotation validation passed: "
                    f"`{lock.get('refusal_annotation_validation_passed')}`"
                ),
                (
                    "- Refusal human annotation batch available: "
                    f"`{lock.get('refusal_human_annotation_batch')}`"
                ),
                (
                    "- Calibration current primary value: "
                    f"`{lock.get('calibration_current_primary_value')}`"
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## Planned Studies",
            "",
            "| study | module | primary outcome | minimum design | reporting rule |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    studies = plan.get("planned_studies", [])
    if isinstance(studies, list):
        for study in studies:
            if not isinstance(study, Mapping):
                continue
            design = study.get("minimum_design", {})
            if isinstance(design, Mapping):
                design_text = "; ".join(
                    f"{key}={value}" for key, value in design.items()
                )
            else:
                design_text = ""
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(study.get("study_id")),
                        str(study.get("module_id")),
                        str(study.get("primary_outcome")),
                        design_text,
                        str(study.get("reporting_rule")),
                    ]
                )
                + " |"
            )
    reporting_gates = plan.get("reporting_gates", {})
    lines.extend(["", "## Fail-Closed Conditions", ""])
    if isinstance(reporting_gates, Mapping):
        conditions = reporting_gates.get("fail_closed_conditions", [])
        if isinstance(conditions, list):
            lines.extend(f"- `{condition}`" for condition in conditions)
    lines.extend(["", "## Claim Boundaries", ""])
    boundaries = plan.get("claim_boundaries", [])
    if isinstance(boundaries, list):
        lines.extend(f"- {boundary}" for boundary in boundaries)
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```powershell",
            *[str(command) for command in plan.get("reproduction", [])],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def verify_preregistration_plan(plan_path: str | Path) -> dict[str, Any]:
    plan = read_json_object(plan_path)
    validation = validate_preregistration_plan(plan)
    stored = plan.get("validation", {})
    stored_valid = (
        stored.get("valid") if isinstance(stored, Mapping) else None
    )
    errors = list(validation["errors"])
    if stored_valid is not None and stored_valid != validation["valid"]:
        errors.append("stored_validation_mismatch")
    return {
        "valid": not errors,
        "plan_path": str(plan_path),
        "schema_version": plan.get("schema_version"),
        "plan_id": plan.get("plan_id"),
        "prospective_only": plan.get("prospective_only"),
        "current_results_locked": plan.get("current_results_locked"),
        "global_score_allowed": plan.get("global_score_allowed"),
        "planned_study_count": len(_study_ids(plan)),
        "errors": errors,
        "checks": validation["checks"],
    }


def write_preregistration_artifacts(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    output_root = _resolve(root, output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    plan = build_preregistration_plan(
        repo_root=root,
        reports_dir=reports_dir,
    )
    json_path = output_root / DEFAULT_JSON_NAME
    markdown_path = output_root / DEFAULT_MARKDOWN_NAME
    write_json(json_path, plan)
    markdown_path.write_text(
        render_preregistration_markdown(plan),
        encoding="utf-8",
    )
    validation = plan["validation"]
    return {
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "valid": validation["valid"],
        "planned_study_count": len(_study_ids(plan)),
        "error_count": validation["error_count"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write or verify the prospective FairBench v1 study "
            "preregistration artifact."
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
        result = verify_preregistration_plan(args.verify)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["valid"] else 1
    result = write_preregistration_artifacts(
        repo_root=args.repo_root,
        reports_dir=args.reports_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
