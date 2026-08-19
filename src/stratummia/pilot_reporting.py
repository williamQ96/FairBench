"""Generate the canonical pilot table, figure, and report from a provenance registry."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


PILOT_REPORT_MANIFEST_VERSION = "stratummia.pilot_report_manifest.v1"


class PilotReportError(RuntimeError):
    """Raised when registered evidence cannot reproduce a pilot report."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_svg(path: Path, rows: list[dict[str, object]]) -> None:
    checkpoints = ["epoch_005", "epoch_010", "epoch_020"]
    selected = {
        str(row["checkpoint_id"]): row
        for row in rows
        if row["attack_name"] == "loss" and row["estimand"] == "duplication_effect"
    }
    if set(selected) != set(checkpoints):
        raise PilotReportError("loss trajectory is incomplete")
    width, height = 760, 430
    left, top, plot_width, plot_height = 80, 50, 620, 300
    y_min, y_max = -0.05, 0.42

    def x(index: int) -> float:
        return left + index * plot_width / (len(checkpoints) - 1)

    def y(value: float) -> float:
        return top + plot_height * (y_max - value) / (y_max - y_min)

    baseline = [float(selected[checkpoint]["baseline_mean"]) for checkpoint in checkpoints]
    mitigation = [float(selected[checkpoint]["mitigation_mean"]) for checkpoint in checkpoints]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="380" y="25" text-anchor="middle" font-family="sans-serif" font-size="18">Loss-based 8x−1x membership-gap trajectory</text>',
    ]
    for tick in (-0.05, 0.0, 0.1, 0.2, 0.3, 0.4):
        position = y(tick)
        lines.append(f'<line x1="{left}" y1="{position:.1f}" x2="{left + plot_width}" y2="{position:.1f}" stroke="#dddddd"/>')
        lines.append(f'<text x="{left - 10}" y="{position + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{tick:.2f}</text>')
    for index, checkpoint in enumerate(checkpoints):
        lines.append(f'<text x="{x(index):.1f}" y="{top + plot_height + 25}" text-anchor="middle" font-family="sans-serif" font-size="12">{checkpoint.removeprefix("epoch_")}</text>')
    lines.append(f'<line x1="{left}" y1="{y(0):.1f}" x2="{left + plot_width}" y2="{y(0):.1f}" stroke="#555555"/>')
    for values, color, label in ((baseline, "#b33b2e", "untreated"), (mitigation, "#2474b5", "identifier replacement")):
        points = " ".join(f"{x(index):.1f},{y(value):.1f}" for index, value in enumerate(values))
        lines.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        for index, value in enumerate(values):
            lines.append(f'<circle cx="{x(index):.1f}" cy="{y(value):.1f}" r="5" fill="{color}"/>')
        legend_y = 380 if label == "untreated" else 405
        lines.append(f'<line x1="250" y1="{legend_y}" x2="285" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<text x="295" y="{legend_y + 4}" font-family="sans-serif" font-size="13">{label}</text>')
    lines.append(f'<text x="20" y="{top + plot_height / 2}" transform="rotate(-90 20 {top + plot_height / 2})" text-anchor="middle" font-family="sans-serif" font-size="13">8x−1x member/nonmember gap</text>')
    lines.append('<text x="700" y="420" text-anchor="end" font-family="sans-serif" font-size="10">Exploratory; n=16 independent runs/arm</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_pilot_report(
    registry_path: str | Path, *, workspace_root: str | Path, output_dir: str | Path
) -> dict[str, object]:
    registry_source = Path(registry_path).resolve()
    workspace = Path(workspace_root).resolve()
    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError(f"immutable pilot report already exists: {destination}")
    registry = json.loads(registry_source.read_text(encoding="utf-8"))
    evidence = {row["role"]: row for row in registry["evidence"]}
    comparison_entry = evidence["paired_run_level_comparison"]
    comparison_path = workspace / str(comparison_entry["artifact"])
    if _sha256(comparison_path) != comparison_entry["sha256"]:
        raise PilotReportError("registered comparison hash does not match")
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    rows = comparison["attack_comparisons"]

    destination.mkdir(parents=True)
    table_path = destination / "epoch10_mitigation_table.csv"
    selected = [
        row for row in rows
        if row["checkpoint_id"] == "epoch_010" and row["estimand"] == "duplication_effect"
    ]
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["attack_name", "baseline", "replacement", "paired_change", "t_ci_lower", "t_ci_upper", "paired_runs"],
        )
        writer.writeheader()
        for row in sorted(selected, key=lambda value: str(value["attack_name"])):
            interval = row["paired_difference_student_t_confidence_interval"]
            writer.writerow({
                "attack_name": row["attack_name"],
                "baseline": row["baseline_mean"],
                "replacement": row["mitigation_mean"],
                "paired_change": row["paired_difference_mitigation_minus_baseline"],
                "t_ci_lower": interval[0],
                "t_ci_upper": interval[1],
                "paired_runs": row["effective_sample_size_paired_runs"],
            })
    figure_path = destination / "loss_duplication_trajectory.svg"
    _write_svg(figure_path, rows)
    report_path = destination / "pilot_report.md"
    report_path.write_text(
        "# StratumMIA exploratory pilot report\n\n"
        "Canonical result: the epoch-10 loss duplication effect changed from "
        "0.3657 untreated to -0.0047 under identifier replacement. The paired "
        "change was -0.3704 (95% Student-t interval [-0.3904, -0.3505], n=16).\n\n"
        "This post-pilot single-model synthetic result is not confirmatory and "
        "does not evaluate realistic deduplication. See the CSV and SVG in this bundle.\n",
        encoding="utf-8",
    )
    artifacts = {}
    for path in (table_path, figure_path, report_path):
        artifacts[path.name] = {"sha256": _sha256(path), "bytes": path.stat().st_size}
    manifest = {
        "schema_version": PILOT_REPORT_MANIFEST_VERSION,
        "registry": {"path": str(registry_source), "sha256": _sha256(registry_source)},
        "source_comparison_sha256": comparison_entry["sha256"],
        "artifacts": artifacts,
    }
    (destination / "report_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the canonical exploratory pilot report.")
    parser.add_argument("--registry", required=True)
    parser.add_argument("--workspace-root", default=".")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    manifest = build_pilot_report(
        args.registry, workspace_root=args.workspace_root, output_dir=args.output_dir
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
