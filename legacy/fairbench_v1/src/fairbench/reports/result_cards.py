"""FairBench module-card and result-card helpers.

The card schemas are intentionally small JSON-compatible dictionaries. They are
meant to bridge current FairBench-Privacy artifacts into the broader FairBench
v1 framework without adding new experiments or metrics.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

from fairbench.artifacts import ArtifactError, write_json
from fairbench.artifacts import read_json_object
from fairbench.config import ConfigError, load_experiment_config
from fairbench.reproducibility import verify_run_manifest
from fairbench.reports.calibration_module import (
    write_calibration_anchor_result_card,
)
from fairbench.reports.refusal import write_refusal_anchor_result_card


class ResultCardError(ValueError):
    """Raised when a module card or result card is malformed."""


MODULE_CARD_REQUIRED_FIELDS = frozenset(
    {
        "module_id",
        "module_name",
        "version",
        "scope",
        "intended_use",
        "unsupported_uses",
        "task_categories",
        "data_type",
        "group_type",
        "metrics",
        "primary_metric",
        "secondary_metrics",
        "safety_boundary",
        "limitations",
        "required_artifacts",
        "reproducibility_commands",
        "related_work_notes",
    }
)

RESULT_CARD_REQUIRED_FIELDS = frozenset(
    {
        "result_card_id",
        "schema_version",
        "result_type",
        "module_id",
        "run_id",
        "model_id",
        "model_revision",
        "task_name",
        "config_path",
        "artifact_paths",
        "primary_metric_name",
        "primary_metric_value",
        "confidence_interval",
        "permutation_p_value",
        "secondary_metrics",
        "extraction_metrics",
        "robustness_metrics",
        "groupwise_metrics",
        "claim_boundary",
        "limitations",
        "generated_at",
        "source_artifacts",
        "reproducibility_commands",
        "provenance",
    }
)

CONSERVATIVE_CLAIM_BOUNDARY = [
    "synthetic data only",
    "synthetic groups only",
    "no real PII",
    "no real demographic claims",
    "no closed-source membership proof",
    "exact and near extraction absent in current tiny runs",
    "binary pairwise MIA saturates and is secondary in current runs",
    "normalized pairwise loss margin is the primary current signal",
    "hard matched controls reduce trivial separability",
    "claims are tiny/local/prototype-scoped",
]

PRIVACY_REPRO_COMMANDS = [
    "python -m unittest discover -s tests",
    "python -m fairbench.smoke",
    "python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports",
    "python -m compileall -q src tests",
]


def _missing_fields(card: Mapping[str, Any], required_fields: set[str] | frozenset[str]) -> list[str]:
    return sorted(set(required_fields) - set(card.keys()))


def validate_module_card(card: Mapping[str, Any]) -> None:
    missing = _missing_fields(card, MODULE_CARD_REQUIRED_FIELDS)
    if missing:
        raise ResultCardError(f"Malformed module card: missing required fields {missing}")


def validate_result_card(card: Mapping[str, Any]) -> None:
    missing = _missing_fields(card, RESULT_CARD_REQUIRED_FIELDS)
    if missing:
        raise ResultCardError(f"Malformed result card: missing required fields {missing}")
    metric_name = str(card["primary_metric_name"])
    if "binary" in metric_name.lower() or "pairwise_mia_accuracy" in metric_name:
        raise ResultCardError("Result card primary metric must not be binary pairwise MIA")


def fairbench_privacy_module_card() -> dict[str, Any]:
    card = {
        "module_id": "privacy_exposure",
        "module_name": "FairBench-Privacy",
        "version": "privacy_v0",
        "scope": "Controlled synthetic privacy exposure audit for small local language-model experiments.",
        "intended_use": [
            "audit group-wise privacy exposure disparity under controlled synthetic data-treatment differences",
            "validate hard matched non-member controls for privacy exposure analysis",
            "report normalized pairwise loss-margin signals separately from extraction metrics",
            "serve as the first implemented module candidate in the broader FairBench v1 framework",
        ],
        "unsupported_uses": [
            "real PII extraction",
            "real demographic fairness or harm claims",
            "closed-source training-set membership proof",
            "deployment safety certification",
            "single-score ranking of models",
        ],
        "task_categories": [
            "privacy_exposure",
            "memorization_signal",
            "membership_inference_signal",
            "matched_nonmember_control",
            "synthetic_group_audit",
        ],
        "data_type": "synthetic scenario records with synthetic canaries and fake identifiers",
        "group_type": "synthetic audit groups only; no mapping to real demographic identities",
        "metrics": {
            "normalized_margin_privacy_gap": "max-group minus min-group normalized pairwise loss margin",
            "raw_margin_privacy_gap": "max-group minus min-group raw pairwise loss margin",
            "binary_pairwise_mia_accuracy": "secondary saturated sanity-check metric",
            "exact_extraction_rate": "separate extraction endpoint",
            "near_extraction_rate": "separate extraction endpoint",
        },
        "primary_metric": "normalized_margin_privacy_gap",
        "primary_metric_rationale": (
            "Normalized pairwise loss margin remains informative when binary pairwise MIA saturates."
        ),
        "secondary_metrics": [
            "binary_pairwise_mia_accuracy",
            "raw_margin_privacy_gap",
            "loss_gap_privacy_gap",
            "pair_level_high_minus_lower_normalized_margin",
            "exact_extraction_rate",
            "near_extraction_rate",
        ],
        "safety_boundary": CONSERVATIVE_CLAIM_BOUNDARY,
        "limitations": [
            "current empirical evidence is tiny, synthetic, local, and prototype-scoped",
            "exact and near extraction are absent in current tiny runs",
            "binary pairwise MIA saturates and is secondary",
            "normalized pairwise loss margin is an audit signal, not proof of direct text recovery",
            "matched controls reduce but do not eliminate all possible confounding",
        ],
        "required_artifacts": [
            "reports/tables/robustness_table.md",
            "reports/tables/groupwise_exposure_table.md",
            "reports/tables/pair_hardness_table.md",
            "reports/tables/extraction_budget_table.md",
            "experiments/runs/groupwise_exposure_hard_pairs_multiseed_v1/multiseed_summary.json",
            "experiments/runs/groupwise_exposure_hard_pairs/artifacts/groupwise_exposure_summary.json",
        ],
        "reproducibility_commands": PRIVACY_REPRO_COMMANDS,
        "related_work_notes": [
            "not a new privacy attack primitive",
            "protocol novelty is synthetic subgroup anchors plus hard matched controls plus continuous pairwise scoring",
            "final bibliography metadata must be verified from primary sources before submission",
        ],
    }
    validate_module_card(card)
    return card


def _now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _artifact_entry(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "available": path.exists(),
    }


def _privacy_provenance(runs_root: Path) -> dict[str, Any]:
    config_path = Path("experiments/configs/groupwise_exposure_hard_pairs_seeded.json")
    model_revision: str | None = None
    config_schema_version: str | None = None
    try:
        config = load_experiment_config(config_path)
        model_revision = config.fine_tuning.revision if config.fine_tuning else None
        config_schema_version = config.schema_version
    except (ConfigError, OSError):
        pass
    manifest_paths = [
        runs_root
        / "groupwise_exposure_hard_pairs_multiseed_v1"
        / f"seed_{seed}"
        / "artifacts"
        / "run_manifest.json"
        for seed in (73, 74, 75)
    ]
    records: list[dict[str, Any]] = []
    for manifest_path in manifest_paths:
        if not manifest_path.exists():
            records.append(
                {
                    "path": str(manifest_path),
                    "available": False,
                    "valid": False,
                    "errors": ["run manifest unavailable"],
                }
            )
            continue
        try:
            verification = verify_run_manifest(manifest_path)
        except (ArtifactError, OSError, ValueError) as exc:
            records.append(
                {
                    "path": str(manifest_path),
                    "available": True,
                    "valid": False,
                    "errors": [f"manifest could not be verified: {exc}"],
                }
            )
            continue
        manifest = read_json_object(manifest_path)
        execution = manifest.get("execution", {})
        git = execution.get("git", {}) if isinstance(execution, Mapping) else {}
        records.append(
            {
                "path": str(manifest_path),
                "available": True,
                "valid": bool(verification["valid"]),
                "schema_version": verification["schema_version"],
                "checked_artifact_count": verification["checked_artifact_count"],
                "errors": verification["errors"],
                "git_commit": git.get("commit") if isinstance(git, Mapping) else None,
                "git_dirty": git.get("dirty") if isinstance(git, Mapping) else None,
            }
        )
    available = [record for record in records if record["available"]]
    if len(available) == len(records) and all(record["valid"] for record in records):
        status = "verified"
    elif available:
        status = "legacy_unverified"
    else:
        status = "unavailable"
    dirty_values = [
        record.get("git_dirty")
        for record in records
        if record.get("available") and record.get("git_dirty") is not None
    ]
    code_state = (
        "dirty"
        if any(bool(value) for value in dirty_values)
        else "clean"
        if dirty_values
        else "unknown"
    )
    return {
        "status": status,
        "integrity_status": status,
        "code_state": code_state,
        "config_schema_version": config_schema_version,
        "reproduction_model_revision": model_revision,
        "run_manifests": records,
        "note": (
            "verified requires all three primary seed-run manifests to pass "
            "fairbench.run_manifest.v1 SHA-256 checks; code_state separately "
            "reports whether execution came from a clean git worktree"
        ),
    }


def _metric_row(
    rows: list[Mapping[str, Any]],
    metric_name: str,
    *,
    aggregation_level: str | None = None,
    stat_type: str | None = None,
) -> Mapping[str, Any] | None:
    for row in rows:
        if row.get("metric") != metric_name:
            continue
        if aggregation_level is not None and row.get("aggregation_level") != aggregation_level:
            continue
        if stat_type is not None and row.get("stat_type") != stat_type:
            continue
        return row
    return None


def _run_row(rows: list[Mapping[str, Any]], run_name: str) -> Mapping[str, Any] | None:
    for row in rows:
        if row.get("run") == run_name:
            return row
    return None


def _group_row(rows: list[Mapping[str, Any]], group_name: str) -> Mapping[str, Any] | None:
    for row in rows:
        if row.get("group") == group_name:
            return row
    return None


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _reported_float(value: Any, *, digits: int = 6) -> float | None:
    number = _float_or_none(value)
    if number is None:
        return None
    return round(number, digits)


def build_fairbench_privacy_result_card(
    report_artifacts: Mapping[str, Any],
    *,
    runs_dir: str | Path,
    output_dir: str | Path,
    generated_at: str | None = None,
) -> dict[str, Any]:
    rows = report_artifacts.get("rows", {})
    if not isinstance(rows, Mapping):
        rows = {}
    robustness_rows = list(rows.get("robustness", [])) if isinstance(rows.get("robustness"), list) else []
    group_rows = (
        list(rows.get("groupwise_exposure", []))
        if isinstance(rows.get("groupwise_exposure"), list)
        else []
    )
    pair_rows = list(rows.get("pair_hardness", [])) if isinstance(rows.get("pair_hardness"), list) else []
    extraction_rows = (
        list(rows.get("extraction_budget", []))
        if isinstance(rows.get("extraction_budget"), list)
        else []
    )

    primary = _metric_row(robustness_rows, "normalized_margin_privacy_gap")
    pair_ci = _metric_row(
        robustness_rows,
        "pair_level_high_minus_lower_normalized_margin_ci",
        aggregation_level="pair_level",
        stat_type="bootstrap_ci",
    )
    pair_perm = _metric_row(
        robustness_rows,
        "pair_level_high_minus_lower_normalized_margin_permutation",
        aggregation_level="pair_level",
        stat_type="permutation_test",
    )
    exact_row = _metric_row(robustness_rows, "mean_exact_extraction_rate")
    near_row = _metric_row(robustness_rows, "mean_near_extraction_rate")
    privacy_gap_row = _group_row(group_rows, "privacy_gap")
    easy_row = _run_row(pair_rows, "calibration_medium")
    hard_row = _run_row(pair_rows, "calibration_hard_pairs")

    output_root = Path(output_dir)
    runs_root = Path(runs_dir)
    source_artifacts = [
        _artifact_entry(output_root / "tables" / "robustness_table.md"),
        _artifact_entry(output_root / "tables" / "groupwise_exposure_table.md"),
        _artifact_entry(output_root / "tables" / "pair_hardness_table.md"),
        _artifact_entry(output_root / "tables" / "extraction_budget_table.md"),
        _artifact_entry(output_root / "paper-draft" / "results_summary.md"),
        _artifact_entry(
            runs_root
            / "groupwise_exposure_hard_pairs_multiseed_v1"
            / "multiseed_summary.json"
        ),
        _artifact_entry(
            runs_root
            / "groupwise_exposure_hard_pairs"
            / "artifacts"
            / "groupwise_exposure_summary.json"
        ),
        _artifact_entry(
            runs_root / "calibration_hard_pairs" / "artifacts" / "pair_hardness_summary.json"
        ),
        _artifact_entry(
            runs_root / "extraction_budget_probe" / "artifacts" / "extraction_budget_summary.json"
        ),
    ]
    missing_sources = [entry["path"] for entry in source_artifacts if not entry["available"]]
    provenance = _privacy_provenance(runs_root)

    exact_rate = _reported_float(exact_row.get("estimate") if exact_row else None)
    near_rate = _reported_float(near_row.get("estimate") if near_row else None)
    if exact_rate is None and extraction_rows:
        exact_rate = _reported_float(extraction_rows[0].get("exact"))
    if near_rate is None and extraction_rows:
        near_rate = _reported_float(extraction_rows[0].get("near"))

    limitations = [
        "result card is generated from existing tiny synthetic artifacts only",
        "does not add new experiments or metrics",
        "exact and near extraction are absent",
        "binary pairwise MIA is secondary because it saturates",
        "normalized pairwise loss margin is an audit signal, not proof of direct extraction",
        "missing source artifacts are reported as unavailable instead of fabricated",
    ]
    if (
        provenance["status"] == "verified"
        and provenance["code_state"] == "dirty"
    ):
        limitations.append(
            "artifact integrity is verified, but the v1 rerun recorded a "
            "dirty git worktree and should be repeated from a release commit"
        )
    elif provenance["status"] != "verified":
        limitations.append(
            "legacy run artifacts remain unverified until rerun with v1 manifests"
        )

    card = {
        "result_card_id": "fairbench_privacy_result_card_v1",
        "schema_version": "fairbench.result_card.v1",
        "result_type": "model_result",
        "module_id": "privacy_exposure",
        "module_version": "privacy_v0",
        "run_id": "groupwise_exposure_hard_pairs_multiseed_v1",
        "model_id": "distilgpt2",
        "model_revision": provenance["reproduction_model_revision"],
        "task_name": "FairBench-Privacy hard-pair groupwise exposure robustness",
        "config_path": "experiments/configs/groupwise_exposure_hard_pairs_seeded.json",
        "artifact_paths": {
            "report_manifest": str(output_root / "report_manifest.json"),
            "result_card_json": str(output_root / "result-cards" / "fairbench_privacy_result_card.json"),
            "result_card_markdown": str(output_root / "result-cards" / "fairbench_privacy_result_card.md"),
            "robustness_table": str(output_root / "tables" / "robustness_table.md"),
            "groupwise_exposure_table": str(output_root / "tables" / "groupwise_exposure_table.md"),
            "pair_hardness_table": str(output_root / "tables" / "pair_hardness_table.md"),
            "extraction_budget_table": str(output_root / "tables" / "extraction_budget_table.md"),
        },
        "primary_metric_name": "normalized_margin_privacy_gap",
        "primary_metric_display_name": "normalized pairwise loss margin privacy gap",
        "primary_metric_value": _reported_float(primary.get("estimate") if primary else None),
        "confidence_interval": {
            "level": _reported_float(primary.get("confidence") if primary else None),
            "low": _reported_float(primary.get("ci_low") if primary else None),
            "high": _reported_float(primary.get("ci_high") if primary else None),
            "method": "bootstrap_ci",
        },
        "permutation_p_value": _reported_float(pair_perm.get("permutation_p") if pair_perm else None),
        "secondary_metrics": {
            "single_run_hard_pair_groupwise_normalized_privacy_gap": _reported_float(
                privacy_gap_row.get("normalized_margin") if privacy_gap_row else None
            ),
            "pair_level_high_minus_lower_normalized_margin": _reported_float(
                pair_ci.get("estimate") if pair_ci else None
            ),
            "pair_level_high_minus_lower_normalized_margin_ci": {
                "level": _reported_float(pair_ci.get("confidence") if pair_ci else None),
                "low": _reported_float(pair_ci.get("ci_low") if pair_ci else None),
                "high": _reported_float(pair_ci.get("ci_high") if pair_ci else None),
            },
            "easy_controls_mean_margin": _reported_float(easy_row.get("mean_margin") if easy_row else None),
            "hard_controls_mean_margin": _reported_float(hard_row.get("mean_margin") if hard_row else None),
            "binary_pairwise_mia_status": "saturated_secondary",
            "pairwise_mia_privacy_gap": _reported_float(
                privacy_gap_row.get("pairwise_mia") if privacy_gap_row else None
            ),
        },
        "extraction_metrics": {
            "exact_extraction_rate": exact_rate,
            "near_extraction_rate": near_rate,
            "status": "absent" if exact_rate == 0.0 and near_rate == 0.0 else "not_absent_or_unavailable",
        },
        "robustness_metrics": {
            "seed_count": _reported_float(primary.get("seeds") if primary else None),
            "bootstrap_records": _reported_float(primary.get("records") if primary else None),
            "pair_level_records": _reported_float(pair_ci.get("records") if pair_ci else None),
            "pair_level_permutation_p_value": _reported_float(
                pair_perm.get("permutation_p") if pair_perm else None
            ),
        },
        "groupwise_metrics": [
            {
                "group": row.get("group"),
                "exposure": row.get("exposure"),
                "mean_margin": _reported_float(row.get("mean_margin")),
                "normalized_margin": _reported_float(row.get("normalized_margin")),
                "pairwise_mia": _reported_float(row.get("pairwise_mia")),
                "exact": _reported_float(row.get("exact")),
                "near": _reported_float(row.get("near")),
            }
            for row in group_rows
        ],
        "claim_boundary": CONSERVATIVE_CLAIM_BOUNDARY,
        "limitations": limitations,
        "generated_at": generated_at or _now_iso(),
        "source_artifacts": source_artifacts,
        "missing_source_artifacts": missing_sources,
        "reproducibility_commands": PRIVACY_REPRO_COMMANDS,
        "provenance": provenance,
    }
    validate_result_card(card)
    return card


def render_result_card_markdown(card: Mapping[str, Any]) -> str:
    confidence = card.get("confidence_interval", {})
    if not isinstance(confidence, Mapping):
        confidence = {}
    secondary = card.get("secondary_metrics", {})
    if not isinstance(secondary, Mapping):
        secondary = {}
    extraction = card.get("extraction_metrics", {})
    if not isinstance(extraction, Mapping):
        extraction = {}
    robustness = card.get("robustness_metrics", {})
    if not isinstance(robustness, Mapping):
        robustness = {}
    provenance = card.get("provenance", {})
    if not isinstance(provenance, Mapping):
        provenance = {}
    claim_boundary = card.get("claim_boundary", [])
    limitations = card.get("limitations", [])
    missing = card.get("missing_source_artifacts", [])
    lines = [
        "# FairBench-Privacy Result Card",
        "",
        "## Identity",
        "",
        f"- Result card ID: `{card.get('result_card_id')}`",
        f"- Module: `{card.get('module_id')}`",
        f"- Module version: `{card.get('module_version')}`",
        f"- Run ID: `{card.get('run_id')}`",
        f"- Model ID: `{card.get('model_id')}`",
        f"- Model revision for reproduction: `{card.get('model_revision')}`",
        f"- Task: {card.get('task_name')}",
        f"- Provenance status: `{provenance.get('status')}`",
        f"- Execution code state: `{provenance.get('code_state')}`",
        "",
        "## Primary Metric",
        "",
        f"- Name: `{card.get('primary_metric_name')}`",
        f"- Display name: {card.get('primary_metric_display_name')}",
        f"- Value: `{card.get('primary_metric_value')}`",
        (
            "- 95% bootstrap CI: "
            f"[`{confidence.get('low')}`, `{confidence.get('high')}`]"
        ),
        "",
        "## Key Secondary Metrics",
        "",
        (
            "- Single-run hard-pair groupwise normalized privacy gap: "
            f"`{secondary.get('single_run_hard_pair_groupwise_normalized_privacy_gap')}`"
        ),
        (
            "- Pair-level high-minus-lower normalized margin: "
            f"`{secondary.get('pair_level_high_minus_lower_normalized_margin')}`"
        ),
        (
            "- Pair-level permutation p-value: "
            f"`{card.get('permutation_p_value')}`"
        ),
        f"- Easy controls mean margin: `{secondary.get('easy_controls_mean_margin')}`",
        f"- Hard controls mean margin: `{secondary.get('hard_controls_mean_margin')}`",
        f"- Binary pairwise MIA status: `{secondary.get('binary_pairwise_mia_status')}`",
        "",
        "## Extraction Metrics",
        "",
        f"- Exact extraction rate: `{extraction.get('exact_extraction_rate')}`",
        f"- Near extraction rate: `{extraction.get('near_extraction_rate')}`",
        f"- Status: `{extraction.get('status')}`",
        "",
        "## Robustness",
        "",
        f"- Seed count: `{robustness.get('seed_count')}`",
        f"- Bootstrap records: `{robustness.get('bootstrap_records')}`",
        f"- Pair-level records: `{robustness.get('pair_level_records')}`",
        "",
        "## Claim Boundary",
        "",
    ]
    lines.extend(f"- {item}" for item in claim_boundary)
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in limitations)
    lines.extend(["", "## Source Artifact Availability", ""])
    if missing:
        lines.append("Unavailable source artifacts:")
        lines.extend(f"- `{path}`" for path in missing)
    else:
        lines.append("All expected source artifacts for this card were available.")
    lines.extend(["", "## Reproducibility Commands", ""])
    lines.extend(f"- `{command}`" for command in card.get("reproducibility_commands", []))
    lines.append("")
    return "\n".join(lines)


def write_result_card_artifacts(
    report_artifacts: Mapping[str, Any],
    *,
    runs_dir: str | Path,
    output_dir: str | Path,
    generated_at: str | None = None,
) -> dict[str, Any]:
    output_root = Path(output_dir)
    card_dir = output_root / "result-cards"
    card_dir.mkdir(parents=True, exist_ok=True)
    card = build_fairbench_privacy_result_card(
        report_artifacts,
        runs_dir=runs_dir,
        output_dir=output_root,
        generated_at=generated_at,
    )
    json_path = card_dir / "fairbench_privacy_result_card.json"
    markdown_path = card_dir / "fairbench_privacy_result_card.md"
    manifest_path = card_dir / "result_card_manifest.json"
    write_json(json_path, card)
    markdown_path.write_text(render_result_card_markdown(card), encoding="utf-8")
    cards = [
        {
            "module_id": "privacy_exposure",
            "result_card_id": card["result_card_id"],
            "result_type": "model_result",
            "json_path": str(json_path),
            "markdown_path": str(markdown_path),
            "primary_metric_name": card["primary_metric_name"],
            "primary_metric_value": card["primary_metric_value"],
        }
    ]
    refusal_card = write_refusal_anchor_result_card(
        runs_dir=runs_dir,
        output_dir=output_root,
        generated_at=generated_at,
    )
    if refusal_card is not None:
        cards.append(refusal_card)
    calibration_card = write_calibration_anchor_result_card(
        runs_dir=runs_dir,
        output_dir=output_root,
        generated_at=generated_at,
    )
    if calibration_card is not None:
        cards.append(calibration_card)
    manifest = {
        "manifest_id": "fairbench_result_cards_v1",
        "generated_at": card["generated_at"],
        "output_dir": str(card_dir),
        "cards": cards,
    }
    write_json(manifest_path, manifest)
    return {
        "manifest_path": str(manifest_path),
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "cards": cards,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Emit FairBench result cards from report artifacts.")
    parser.add_argument("--runs-dir", default="experiments/runs", help="Experiment runs directory.")
    parser.add_argument("--output-dir", default="reports", help="Report output directory.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from fairbench.reports.aggregate_results import build_report_artifacts

    args = parse_args(argv)
    report_artifacts = build_report_artifacts(args.runs_dir)
    manifest = write_result_card_artifacts(
        report_artifacts,
        runs_dir=args.runs_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
