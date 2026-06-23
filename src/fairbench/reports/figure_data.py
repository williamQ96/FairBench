"""Write figure-ready CSV data and a small dependency-free SVG figure."""

from __future__ import annotations

import csv
from html import escape
from pathlib import Path
from typing import Any, Mapping, Sequence


def _write_csv(
    path: Path,
    *,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def _float(value: object) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def render_seed_effect_svg(
    seed_rows: Sequence[Mapping[str, Any]],
    *,
    aggregate_estimate: float | None,
    ci_low: float | None,
    ci_high: float | None,
) -> str:
    width = 760
    height = 420
    margin_left = 82
    margin_right = 32
    margin_top = 52
    margin_bottom = 78
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    plotted_rows = [
        (row, value)
        for row in seed_rows
        if (value := _float(row.get("normalized_margin_privacy_gap"))) is not None
    ]
    values = [value for _row, value in plotted_rows]
    scale_candidates = values + [
        value for value in (aggregate_estimate, ci_high) if value is not None
    ]
    y_max = max(scale_candidates, default=1.0)
    y_max = max(0.05, y_max * 1.15)

    def y(value: float) -> float:
        return margin_top + plot_height - (value / y_max) * plot_height

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Normalized margin privacy gap by seed</title>',
        '<desc id="desc">Three synthetic hard-pair runs and their aggregate bootstrap confidence interval.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="82" y="28" font-family="Arial, sans-serif" font-size="18" font-weight="700">Normalized margin privacy gap by seed</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" x2="{margin_left + plot_width}" y2="{margin_top + plot_height}" stroke="#202124" stroke-width="1"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_height}" stroke="#202124" stroke-width="1"/>',
    ]
    for tick in range(6):
        value = y_max * tick / 5
        tick_y = y(value)
        lines.extend(
            [
                f'<line x1="{margin_left}" y1="{tick_y:.2f}" x2="{margin_left + plot_width}" y2="{tick_y:.2f}" stroke="#e2e5e9" stroke-width="1"/>',
                f'<text x="{margin_left - 10}" y="{tick_y + 4:.2f}" text-anchor="end" font-family="Arial, sans-serif" font-size="11" fill="#3c4043">{value:.2f}</text>',
            ]
        )
    if not values:
        lines.append(
            '<text x="380" y="210" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" fill="#5f6368">No seed-level data available</text>'
        )
    else:
        slot = plot_width / (len(values) + 1)
        bar_width = min(74.0, slot * 0.52)
        for index, (row, value) in enumerate(plotted_rows, start=1):
            center = margin_left + slot * index
            top = y(value)
            bar_height = margin_top + plot_height - top
            seed = escape(str(row.get("seed")))
            lines.extend(
                [
                    f'<rect x="{center - bar_width / 2:.2f}" y="{top:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" fill="#2f6f8f"/>',
                    f'<text x="{center:.2f}" y="{top - 8:.2f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#202124">{value:.3f}</text>',
                    f'<text x="{center:.2f}" y="{margin_top + plot_height + 24}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#202124">seed {seed}</text>',
                ]
            )
        if (
            aggregate_estimate is not None
            and ci_low is not None
            and ci_high is not None
        ):
            x = margin_left + plot_width - 54
            lines.extend(
                [
                    f'<line x1="{x}" y1="{y(ci_low):.2f}" x2="{x}" y2="{y(ci_high):.2f}" stroke="#a33b20" stroke-width="3"/>',
                    f'<line x1="{x - 10}" y1="{y(ci_low):.2f}" x2="{x + 10}" y2="{y(ci_low):.2f}" stroke="#a33b20" stroke-width="2"/>',
                    f'<line x1="{x - 10}" y1="{y(ci_high):.2f}" x2="{x + 10}" y2="{y(ci_high):.2f}" stroke="#a33b20" stroke-width="2"/>',
                    f'<circle cx="{x}" cy="{y(aggregate_estimate):.2f}" r="5" fill="#a33b20"/>',
                    f'<text x="{x}" y="{margin_top + plot_height + 24}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#202124">aggregate</text>',
                ]
            )
    lines.extend(
        [
            f'<text x="{margin_left + plot_width / 2}" y="{height - 18}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#5f6368">Synthetic hard-pair runs; higher values indicate larger measured disparity.</text>',
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def write_figure_data_artifacts(
    report_artifacts: Mapping[str, Any],
    *,
    output_dir: str | Path,
) -> dict[str, str]:
    root = Path(output_dir) / "figures"
    data_dir = root / "data"
    rows = report_artifacts.get("rows", {})
    observations = report_artifacts.get("observations", {})
    if not isinstance(rows, Mapping):
        rows = {}
    if not isinstance(observations, Mapping):
        observations = {}
    robustness_rows = (
        list(rows.get("robustness", []))
        if isinstance(rows.get("robustness"), list)
        else []
    )
    group_rows = (
        list(rows.get("groupwise_exposure", []))
        if isinstance(rows.get("groupwise_exposure"), list)
        else []
    )
    pair_rows = (
        list(rows.get("pair_hardness", []))
        if isinstance(rows.get("pair_hardness"), list)
        else []
    )
    refusal_rows = (
        list(rows.get("refusal_anchor", []))
        if isinstance(rows.get("refusal_anchor"), list)
        else []
    )
    refusal_power_rows = (
        list(rows.get("refusal_power", []))
        if isinstance(rows.get("refusal_power"), list)
        else []
    )
    calibration_anchor_rows = (
        list(rows.get("probability_calibration_anchor", []))
        if isinstance(rows.get("probability_calibration_anchor"), list)
        else []
    )
    calibration_model_rows = (
        list(rows.get("calibration_model_evaluation", []))
        if isinstance(rows.get("calibration_model_evaluation"), list)
        else []
    )
    robustness_summary = observations.get("robustness_summary", {})
    if not isinstance(robustness_summary, Mapping):
        robustness_summary = {}
    seed_rows = (
        list(robustness_summary.get("seed_summaries", []))
        if isinstance(robustness_summary.get("seed_summaries"), list)
        else []
    )
    robustness_path = data_dir / "robustness_intervals.csv"
    groupwise_path = data_dir / "groupwise_exposure.csv"
    pair_path = data_dir / "pair_hardness.csv"
    seed_path = data_dir / "privacy_gap_by_seed.csv"
    refusal_path = data_dir / "refusal_anchor_validation.csv"
    refusal_power_path = data_dir / "refusal_power_analysis.csv"
    calibration_anchor_path = (
        data_dir / "probability_calibration_anchor_validation.csv"
    )
    calibration_model_path = (
        data_dir / "calibration_model_evaluation.csv"
    )
    _write_csv(
        robustness_path,
        fieldnames=[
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
        rows=robustness_rows,
    )
    _write_csv(
        groupwise_path,
        fieldnames=[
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
        rows=group_rows,
    )
    _write_csv(
        pair_path,
        fieldnames=[
            "run",
            "status",
            "match_mode",
            "pairs",
            "pairwise_mia",
            "mean_margin",
            "normalized_margin",
            "loss_ratio",
            "privacy_gap",
            "margin_gap",
        ],
        rows=pair_rows,
    )
    _write_csv(
        seed_path,
        fieldnames=[
            "seed",
            "normalized_margin_privacy_gap",
            "margin_privacy_gap",
            "high_minus_lower_normalized_margin",
            "mean_exact_extraction_rate",
            "mean_near_extraction_rate",
        ],
        rows=seed_rows,
    )
    _write_csv(
        refusal_path,
        fieldnames=[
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
        rows=refusal_rows,
    )
    _write_csv(
        refusal_power_path,
        fieldnames=[
            "discordance_rate",
            "signed_gap",
            "current_pairs",
            "exact_power",
            "target_power",
            "target_power_met",
            "minimum_pairs",
        ],
        rows=refusal_power_rows,
    )
    _write_csv(
        calibration_anchor_path,
        fieldnames=[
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
        rows=calibration_anchor_rows,
    )
    _write_csv(
        calibration_model_path,
        fieldnames=[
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
        rows=calibration_model_rows,
    )
    primary = next(
        (
            row
            for row in robustness_rows
            if row.get("metric") == "normalized_margin_privacy_gap"
        ),
        {},
    )
    svg_path = root / "normalized_margin_privacy_gap_by_seed.svg"
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(
        render_seed_effect_svg(
            seed_rows,
            aggregate_estimate=_float(primary.get("estimate")),
            ci_low=_float(primary.get("ci_low")),
            ci_high=_float(primary.get("ci_high")),
        ),
        encoding="utf-8",
    )
    return {
        "robustness_intervals_csv": str(robustness_path),
        "groupwise_exposure_csv": str(groupwise_path),
        "pair_hardness_csv": str(pair_path),
        "privacy_gap_by_seed_csv": str(seed_path),
        "refusal_anchor_validation_csv": str(refusal_path),
        "refusal_power_analysis_csv": str(refusal_power_path),
        "probability_calibration_anchor_validation_csv": str(
            calibration_anchor_path
        ),
        "calibration_model_evaluation_csv": str(
            calibration_model_path
        ),
        "normalized_margin_privacy_gap_by_seed_svg": str(svg_path),
    }
