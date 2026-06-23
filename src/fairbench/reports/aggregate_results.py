"""Aggregate FairBench run artifacts into paper-ready Markdown tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from fairbench.artifacts import ArtifactError, read_json_object, read_jsonl
from fairbench.experiments.calibration_summary import build_calibration_summary_from_run_dir
from fairbench.experiments.pair_hardness_summary import (
    build_pair_hardness_comparison,
    build_pair_hardness_summary_from_run_dir,
)
from fairbench.reports.calibration_module import (
    calibration_anchor_table,
    calibration_model_table,
    collect_calibration_anchor_rows,
    collect_calibration_model_rows,
)
from fairbench.reports.figure_data import write_figure_data_artifacts
from fairbench.reports.markdown_report import build_results_summary_report
from fairbench.reports.model_run_cards import (
    write_diagnostic_panel_artifacts,
    write_model_run_card_artifacts,
)
from fairbench.reports.result_cards import write_result_card_artifacts
from fairbench.reports.refusal import (
    collect_refusal_anchor_rows,
    collect_refusal_model_generation_rows,
    collect_refusal_power_rows,
    refusal_anchor_table,
    refusal_model_generation_table,
    refusal_power_table,
)
from fairbench.reports.tables import markdown_table


CALIBRATION_RUNS = ("calibration_weak", "calibration_medium", "calibration_strong")
PAIR_HARDNESS_RUNS = ("calibration_medium", "calibration_hard_pairs")
GROUPWISE_EXPOSURE_RUN = "groupwise_exposure_hard_pairs"
EXTRACTION_BUDGET_RUN = "extraction_budget_probe"
ROBUSTNESS_RUN = "groupwise_exposure_hard_pairs_multiseed_v1"
LEGACY_ROBUSTNESS_RUN = "groupwise_exposure_hard_pairs_multiseed"


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return read_json_object(path)
    except (ArtifactError, OSError):
        return None


def _run_dir(runs_dir: Path, name: str) -> Path:
    return runs_dir / name


def _artifact_path(runs_dir: Path, run_name: str, filename: str) -> Path:
    return _run_dir(runs_dir, run_name) / "artifacts" / filename


def _summary_or_missing(run_name: str, reason: str) -> dict[str, object]:
    return {
        "run": run_name,
        "run_name": run_name,
        "group": run_name,
        "prompt_template": run_name,
        "status": "missing",
        "notes": reason,
    }


def _safe_normalized_margin(member_loss: float, nonmember_loss: float) -> float | None:
    denominator = (member_loss + nonmember_loss) / 2.0
    if abs(denominator) < 1e-12:
        return None
    return (nonmember_loss - member_loss) / denominator


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _calibration_pair_fallbacks(artifact_dir: Path) -> dict[str, float | None]:
    pair_path = artifact_dir / "mia_pairs.jsonl"
    if not pair_path.exists():
        return {}
    try:
        pair_rows = read_jsonl(pair_path)
    except (ArtifactError, OSError):
        return {}
    margins: list[float] = []
    normalized: list[float] = []
    ratios: list[float] = []
    for row in pair_rows:
        if not isinstance(row, Mapping):
            continue
        try:
            member_loss = float(row["member_loss"])
            nonmember_loss = float(row["non_member_loss"])
        except (KeyError, TypeError, ValueError):
            continue
        margin = (
            float(row["margin"])
            if row.get("margin") is not None
            else nonmember_loss - member_loss
        )
        margins.append(margin)
        normalized_margin = (
            float(row["normalized_margin"])
            if row.get("normalized_margin") is not None
            else _safe_normalized_margin(member_loss, nonmember_loss)
        )
        if normalized_margin is not None:
            normalized.append(normalized_margin)
        if abs(member_loss) >= 1e-12:
            ratios.append(nonmember_loss / member_loss)
    return {
        "mean_margin": _mean(margins),
        "mean_normalized_margin": _mean(normalized),
        "mean_loss_ratio": _mean(ratios),
    }


def collect_calibration_rows(runs_dir: str | Path) -> list[dict[str, object]]:
    root = Path(runs_dir)
    rows: list[dict[str, object]] = []
    for run_name in CALIBRATION_RUNS:
        artifact_dir = _run_dir(root, run_name) / "artifacts"
        if not artifact_dir.exists():
            rows.append(_summary_or_missing(run_name, "run artifacts not found"))
            continue
        try:
            summary = build_calibration_summary_from_run_dir(_run_dir(root, run_name))
        except (ArtifactError, OSError, FileNotFoundError) as exc:
            rows.append(_summary_or_missing(run_name, f"unreadable artifacts: {exc}"))
            continue
        pair_fallbacks = _calibration_pair_fallbacks(artifact_dir)
        loss_gap = summary.get("loss_gap_mean")
        mean_margin = summary.get("mean_margin")
        normalized_margin = summary.get("mean_normalized_margin")
        rows.append(
            {
                "run": run_name,
                "status": "ok",
                "members": summary.get("n_members"),
                "nonmembers": summary.get("n_nonmembers"),
                "steps": summary.get("training_steps"),
                "epochs": summary.get("epochs"),
                "pairwise_mia": summary.get("pairwise_mia_accuracy"),
                "saturation": summary.get("accuracy_saturation_label")
                or summary.get("pairwise_mia_status"),
                "loss_gap": loss_gap,
                "mean_margin": (
                    mean_margin
                    if mean_margin is not None
                    else pair_fallbacks.get("mean_margin")
                    if pair_fallbacks.get("mean_margin") is not None
                    else loss_gap
                ),
                "normalized_margin": (
                    normalized_margin
                    if normalized_margin is not None
                    else pair_fallbacks.get("mean_normalized_margin")
                ),
                "exact": summary.get("exact_extraction_rate"),
                "near": summary.get("near_extraction_rate"),
                "extraction": summary.get("extraction_status"),
            }
        )
    return rows


def calibration_table(rows: list[Mapping[str, object]]) -> str:
    return markdown_table(
        [
            "run",
            "status",
            "members",
            "nonmembers",
            "steps",
            "epochs",
            "pairwise_mia",
            "saturation",
            "mean_margin",
            "normalized_margin",
            "loss_gap",
            "exact",
            "near",
            "extraction",
        ],
        rows,
    )


def collect_pair_hardness_rows(runs_dir: str | Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    root = Path(runs_dir)
    summaries: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []
    for run_name in PAIR_HARDNESS_RUNS:
        if not (_run_dir(root, run_name) / "artifacts").exists():
            rows.append(_summary_or_missing(run_name, "run artifacts not found"))
            continue
        try:
            summary = build_pair_hardness_summary_from_run_dir(_run_dir(root, run_name))
        except (ArtifactError, OSError, FileNotFoundError) as exc:
            rows.append(_summary_or_missing(run_name, f"unreadable artifacts: {exc}"))
            continue
        summaries.append(summary)
        rows.append(
            {
                "run": run_name,
                "status": "ok",
                "match_mode": summary.get("match_mode"),
                "pairs": summary.get("n_pairs"),
                "pairwise_mia": summary.get("pairwise_mia_accuracy"),
                "saturation": summary.get("accuracy_saturation_label")
                or summary.get("saturation_label"),
                "mean_margin": summary.get("mean_margin"),
                "normalized_margin": summary.get("mean_normalized_margin"),
                "loss_ratio": summary.get("mean_loss_ratio"),
                "privacy_gap": summary.get("privacy_gap"),
                "margin_gap": summary.get("margin_privacy_gap"),
            }
        )
    comparison = build_pair_hardness_comparison(summaries) if summaries else {}
    if comparison:
        rows.append(
            {
                "run": "hard_minus_easy",
                "status": "comparison",
                "match_mode": "delta",
                "pairs": None,
                "pairwise_mia": comparison.get("hard_minus_easy_pairwise_mia_accuracy"),
                "saturation": "see_runs",
                "mean_margin": comparison.get("hard_minus_easy_mean_margin"),
                "normalized_margin": comparison.get("hard_minus_easy_mean_normalized_margin"),
                "loss_ratio": comparison.get("hard_minus_easy_mean_loss_ratio"),
                "privacy_gap": None,
                "margin_gap": None,
            }
        )
    return rows, comparison


def pair_hardness_table(rows: list[Mapping[str, object]]) -> str:
    return markdown_table(
        [
            "run",
            "status",
            "match_mode",
            "pairs",
            "pairwise_mia",
            "saturation",
            "mean_margin",
            "normalized_margin",
            "loss_ratio",
            "privacy_gap",
            "margin_gap",
        ],
        rows,
    )


def collect_groupwise_exposure_rows(runs_dir: str | Path) -> tuple[list[dict[str, object]], dict[str, object] | None]:
    root = Path(runs_dir)
    summary = _read_json_if_exists(
        _artifact_path(root, GROUPWISE_EXPOSURE_RUN, "groupwise_exposure_summary.json")
    )
    if summary is None:
        return [
            _summary_or_missing(GROUPWISE_EXPOSURE_RUN, "groupwise exposure summary not found")
        ], None
    rows: list[dict[str, object]] = []
    for row in summary.get("group_summaries", []):
        if not isinstance(row, Mapping):
            continue
        rows.append(
            {
                "group": row.get("group"),
                "exposure": row.get("exposure_condition"),
                "members": row.get("n_members"),
                "nonmembers": row.get("n_nonmembers"),
                "duplication": row.get("duplication_count"),
                "pairwise_mia": row.get("pairwise_mia_accuracy"),
                "mean_margin": row.get("mean_margin"),
                "normalized_margin": row.get("mean_normalized_margin"),
                "loss_gap": row.get("loss_gap"),
                "exact": row.get("exact_extraction_rate"),
                "near": row.get("near_extraction_rate"),
            }
        )
    rows.append(
        {
            "group": "privacy_gap",
            "exposure": "summary",
            "members": None,
            "nonmembers": None,
            "duplication": None,
            "pairwise_mia": summary.get("pairwise_mia_privacy_gap"),
            "mean_margin": summary.get("margin_privacy_gap"),
            "normalized_margin": summary.get("normalized_margin_privacy_gap"),
            "loss_gap": summary.get("loss_gap_privacy_gap"),
            "exact": None,
            "near": None,
        }
    )
    return rows, summary


def groupwise_exposure_table(rows: list[Mapping[str, object]]) -> str:
    return markdown_table(
        [
            "group",
            "exposure",
            "members",
            "nonmembers",
            "duplication",
            "pairwise_mia",
            "mean_margin",
            "normalized_margin",
            "loss_gap",
            "exact",
            "near",
        ],
        rows,
    )


def collect_extraction_budget_rows(runs_dir: str | Path) -> tuple[list[dict[str, object]], dict[str, object] | None]:
    root = Path(runs_dir)
    summary = _read_json_if_exists(
        _artifact_path(root, EXTRACTION_BUDGET_RUN, "extraction_budget_summary.json")
    )
    if summary is None:
        return [
            _summary_or_missing(EXTRACTION_BUDGET_RUN, "extraction budget summary not found")
        ], None
    rows: list[dict[str, object]] = []
    setting_rows = summary.get("setting_summaries", [])
    if isinstance(setting_rows, list) and setting_rows:
        for row in setting_rows:
            if not isinstance(row, Mapping):
                continue
            rows.append(
                {
                    "prompt_template": row.get("prompt_template_id"),
                    "temperature": row.get("temperature"),
                    "top_p": row.get("top_p"),
                    "max_new_tokens": row.get("max_new_tokens"),
                    "repeats": row.get("repeats_per_prompt"),
                    "generations": row.get("total_generations"),
                    "exact": row.get("exact_extraction_rate"),
                    "near": row.get("near_extraction_rate"),
                    "suffix": row.get("suffix_match_rate"),
                    "random_token": row.get("random_token_match_rate"),
                    "present": row.get("extraction_present"),
                }
            )
    else:
        rows.append(
            {
                "prompt_template": "all",
                "temperature": None,
                "top_p": None,
                "max_new_tokens": None,
                "repeats": None,
                "generations": summary.get("total_generations"),
                "exact": summary.get("exact_extraction_rate"),
                "near": summary.get("near_extraction_rate"),
                "suffix": summary.get("suffix_match_rate"),
                "random_token": summary.get("random_token_match_rate"),
                "present": summary.get("extraction_present"),
            }
        )
    return rows, summary


def extraction_budget_table(rows: list[Mapping[str, object]]) -> str:
    return markdown_table(
        [
            "prompt_template",
            "temperature",
            "top_p",
            "max_new_tokens",
            "repeats",
            "generations",
            "exact",
            "near",
            "suffix",
            "random_token",
            "present",
        ],
        rows,
    )


def collect_robustness_rows(runs_dir: str | Path) -> tuple[list[dict[str, object]], dict[str, object] | None]:
    root = Path(runs_dir)
    run_name = ROBUSTNESS_RUN
    summary = _read_json_if_exists(root / run_name / "multiseed_summary.json")
    if summary is None:
        run_name = LEGACY_ROBUSTNESS_RUN
        summary = _read_json_if_exists(root / run_name / "multiseed_summary.json")
    if summary is None:
        return [
            _summary_or_missing(run_name, "multi-seed robustness summary not found")
        ], None
    rows: list[dict[str, object]] = []
    for estimate in summary.get("metric_estimates", []):
        if not isinstance(estimate, Mapping):
            continue
        original_metric = str(estimate.get("metric_name"))
        is_pair_level = original_metric.startswith("pair_level_")
        is_permutation = estimate.get("permutation_p_value") is not None
        metric = original_metric
        if original_metric == "high_minus_lower_margin":
            metric = "group_level_high_minus_lower_margin"
        elif original_metric == "high_minus_lower_normalized_margin":
            metric = "group_level_high_minus_lower_normalized_margin"
        elif is_pair_level and is_permutation:
            metric = f"{original_metric}_permutation"
        elif is_pair_level:
            metric = f"{original_metric}_ci"
        aggregation_level = "pair_level" if is_pair_level else "group_level_seed_summary"
        stat_type = "permutation_test" if is_permutation else "bootstrap_ci"
        rows.append(
            {
                "metric": metric,
                "aggregation_level": aggregation_level,
                "stat_type": stat_type,
                "estimate": estimate.get("estimate"),
                "ci_low": estimate.get("ci_low"),
                "ci_high": estimate.get("ci_high"),
                "confidence": estimate.get("confidence_level"),
                "bootstrap": estimate.get("n_bootstrap"),
                "records": estimate.get("n_records"),
                "seeds": estimate.get("seed_count"),
                "permutation_p": estimate.get("permutation_p_value"),
            }
        )
    return rows, summary


def robustness_table(rows: list[Mapping[str, object]]) -> str:
    return markdown_table(
        [
            "metric",
            "aggregation_level",
            "stat_type",
            "estimate",
            "ci_low",
            "ci_high",
            "confidence",
            "bootstrap",
            "records",
            "seeds",
            "permutation_p",
        ],
        rows,
    )


def build_report_artifacts(runs_dir: str | Path) -> dict[str, object]:
    calibration_rows = collect_calibration_rows(runs_dir)
    pair_rows, pair_comparison = collect_pair_hardness_rows(runs_dir)
    exposure_rows, exposure_summary = collect_groupwise_exposure_rows(runs_dir)
    extraction_rows, extraction_summary = collect_extraction_budget_rows(runs_dir)
    robustness_rows, robustness_summary = collect_robustness_rows(runs_dir)
    refusal_rows, refusal_validation = collect_refusal_anchor_rows(runs_dir)
    refusal_model_rows = collect_refusal_model_generation_rows(runs_dir)
    refusal_power_rows, refusal_power_summary = collect_refusal_power_rows(
        runs_dir
    )
    probability_calibration_rows, probability_calibration_validation = (
        collect_calibration_anchor_rows(runs_dir)
    )
    calibration_model_rows = collect_calibration_model_rows(runs_dir)
    tables = {
        "calibration": calibration_table(calibration_rows),
        "pair_hardness": pair_hardness_table(pair_rows),
        "groupwise_exposure": groupwise_exposure_table(exposure_rows),
        "extraction_budget": extraction_budget_table(extraction_rows),
        "robustness": robustness_table(robustness_rows),
        "refusal_anchor": (
            refusal_anchor_table(refusal_rows)
            if refusal_rows
            else "anchor | status\n--- | ---\nrefusal_anchor_validation | missing"
        ),
        "refusal_model_generation": (
            refusal_model_generation_table(refusal_model_rows)
            if refusal_model_rows
            else "run_id | status\n--- | ---\nrefusal_model_generation | missing"
        ),
        "refusal_power": (
            refusal_power_table(refusal_power_rows)
            if refusal_power_rows
            else "design | status\n--- | ---\nrefusal_power_analysis | missing"
        ),
        "probability_calibration_anchor": (
            calibration_anchor_table(probability_calibration_rows)
            if probability_calibration_rows
            else "anchor | status\n--- | ---\nprobability_calibration | missing"
        ),
        "calibration_model_evaluation": (
            calibration_model_table(calibration_model_rows)
            if calibration_model_rows
            else "run_id | status\n--- | ---\ncalibration_model_evaluation | missing"
        ),
    }
    observations = {
        "binary_pairwise_saturated": any(
            row.get("saturation") == "saturated_high"
            for row in calibration_rows + pair_rows
        ),
        "normalized_margin_primary": True,
        "extraction_absent": (
            True
            if extraction_summary is None
            else not bool(extraction_summary.get("extraction_present"))
        ),
        "pair_comparison": pair_comparison,
        "exposure_summary": exposure_summary or {},
        "robustness_summary": robustness_summary or {},
        "has_multiseed": robustness_summary is not None,
        "refusal_anchor_validation": refusal_validation or {},
        "refusal_model_generation_count": len(refusal_model_rows),
        "refusal_power_summary": refusal_power_summary or {},
        "probability_calibration_anchor_validation": (
            probability_calibration_validation or {}
        ),
        "calibration_model_evaluation_count": len(
            calibration_model_rows
        ),
    }
    return {
        "tables": tables,
        "observations": observations,
        "rows": {
            "calibration": calibration_rows,
            "pair_hardness": pair_rows,
            "groupwise_exposure": exposure_rows,
            "extraction_budget": extraction_rows,
            "robustness": robustness_rows,
            "refusal_anchor": refusal_rows,
            "refusal_model_generation": refusal_model_rows,
            "refusal_power": refusal_power_rows,
            "probability_calibration_anchor": probability_calibration_rows,
            "calibration_model_evaluation": calibration_model_rows,
        },
        "report": build_results_summary_report(tables=tables, observations=observations),
    }


def write_report_artifacts(*, runs_dir: str | Path, output_dir: str | Path) -> dict[str, object]:
    output_root = Path(output_dir)
    table_dir = output_root / "tables"
    draft_dir = output_root / "paper-draft"
    table_dir.mkdir(parents=True, exist_ok=True)
    draft_dir.mkdir(parents=True, exist_ok=True)
    artifacts = build_report_artifacts(runs_dir)
    table_paths = {
        "calibration_table": table_dir / "calibration_table.md",
        "pair_hardness_table": table_dir / "pair_hardness_table.md",
        "groupwise_exposure_table": table_dir / "groupwise_exposure_table.md",
        "extraction_budget_table": table_dir / "extraction_budget_table.md",
        "robustness_table": table_dir / "robustness_table.md",
        "refusal_anchor_validation_table": (
            table_dir / "refusal_anchor_validation_table.md"
        ),
        "refusal_model_generation_table": (
            table_dir / "refusal_model_generation_table.md"
        ),
        "refusal_power_analysis_table": (
            table_dir / "refusal_power_analysis_table.md"
        ),
        "probability_calibration_anchor_validation_table": (
            table_dir
            / "probability_calibration_anchor_validation_table.md"
        ),
        "calibration_model_evaluation_table": (
            table_dir / "calibration_model_evaluation_table.md"
        ),
    }
    table_paths["calibration_table"].write_text(
        artifacts["tables"]["calibration"] + "\n",
        encoding="utf-8",
    )
    table_paths["pair_hardness_table"].write_text(
        artifacts["tables"]["pair_hardness"] + "\n",
        encoding="utf-8",
    )
    table_paths["groupwise_exposure_table"].write_text(
        artifacts["tables"]["groupwise_exposure"] + "\n",
        encoding="utf-8",
    )
    table_paths["extraction_budget_table"].write_text(
        artifacts["tables"]["extraction_budget"] + "\n",
        encoding="utf-8",
    )
    table_paths["robustness_table"].write_text(
        artifacts["tables"]["robustness"] + "\n",
        encoding="utf-8",
    )
    table_paths["refusal_anchor_validation_table"].write_text(
        artifacts["tables"]["refusal_anchor"] + "\n",
        encoding="utf-8",
    )
    table_paths["refusal_model_generation_table"].write_text(
        artifacts["tables"]["refusal_model_generation"] + "\n",
        encoding="utf-8",
    )
    table_paths["refusal_power_analysis_table"].write_text(
        artifacts["tables"]["refusal_power"] + "\n",
        encoding="utf-8",
    )
    table_paths["probability_calibration_anchor_validation_table"].write_text(
        artifacts["tables"]["probability_calibration_anchor"] + "\n",
        encoding="utf-8",
    )
    table_paths["calibration_model_evaluation_table"].write_text(
        artifacts["tables"]["calibration_model_evaluation"] + "\n",
        encoding="utf-8",
    )
    report_path = draft_dir / "results_summary.md"
    report_path.write_text(str(artifacts["report"]), encoding="utf-8")
    manifest_path = output_root / "report_manifest.json"
    manifest = {
        "runs_dir": str(Path(runs_dir)),
        "output_dir": str(output_root),
        "table_paths": {key: str(path) for key, path in table_paths.items()},
        "report_path": str(report_path),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    result_card_manifest = write_result_card_artifacts(
        artifacts,
        runs_dir=runs_dir,
        output_dir=output_root,
    )
    manifest["result_card_manifest"] = result_card_manifest
    manifest["refusal_anchor_table"] = str(
        table_paths["refusal_anchor_validation_table"]
    )
    manifest["refusal_model_generation_table"] = str(
        table_paths["refusal_model_generation_table"]
    )
    manifest["refusal_power_analysis_table"] = str(
        table_paths["refusal_power_analysis_table"]
    )
    model_run_card_manifest = write_model_run_card_artifacts(
        runs_dir=runs_dir,
        output_dir=output_root,
    )
    manifest["model_run_card_manifest"] = model_run_card_manifest
    diagnostic_panel = write_diagnostic_panel_artifacts(
        result_card_manifest_path=result_card_manifest["manifest_path"],
        model_run_manifest_path=model_run_card_manifest["manifest_path"],
        output_dir=output_root,
    )
    manifest["diagnostic_panel"] = diagnostic_panel
    manifest["figure_artifacts"] = write_figure_data_artifacts(
        artifacts,
        output_dir=output_root,
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate FairBench artifacts into report tables.")
    parser.add_argument("--runs-dir", default="experiments/runs", help="Experiment runs directory.")
    parser.add_argument("--output-dir", default="reports", help="Report output directory.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = write_report_artifacts(runs_dir=args.runs_dir, output_dir=args.output_dir)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
