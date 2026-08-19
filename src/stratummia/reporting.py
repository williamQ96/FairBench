"""One canonical results object and one automatically generated study report."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

from stratummia.power import power_table
from stratummia.bundle import verify_design_bundle
from stratummia.run_analysis import verify_analysis_bundle
from stratummia.run_attacks import verify_attack_bundle
from stratummia.run_model import verify_model_run


REPORT_INPUT_SCHEMA_VERSION = "stratummia.report_inputs.v1"
CANONICAL_RESULTS_SCHEMA_VERSION = "stratummia.canonical_results.v1"
REPORT_BUNDLE_MANIFEST_VERSION = "stratummia.report_bundle.v1"


class ReportingError(RuntimeError):
    """Raised when evidence cannot support a canonical report."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReportingError(f"invalid JSON in {path}: {exc}") from exc


def load_report_inputs(path: str | Path) -> dict[str, object]:
    raw = _load_json(Path(path))
    if not isinstance(raw, Mapping):
        raise ReportingError("report inputs must be an object")
    if raw.get("schema_version") != REPORT_INPUT_SCHEMA_VERSION:
        raise ReportingError("unsupported report-input schema")
    for field in (
        "design_bundles",
        "model_runs",
        "attack_bundles",
        "analysis_bundles",
        "excluded_evidence",
    ):
        if not isinstance(raw.get(field), list):
            raise ReportingError(f"report input {field} must be a list")
    return dict(raw)


def _jsonl(path: Path) -> list[dict[str, object]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ReportingError(f"JSONL row in {path} must be an object")
            rows.append(value)
    return rows


def build_canonical_results(
    report_inputs: Mapping[str, object], *, workspace_root: str | Path
) -> dict[str, object]:
    root = Path(workspace_root).resolve()
    design_bundles = []
    for raw_path in report_inputs["design_bundles"]:  # type: ignore[index]
        path = (root / str(raw_path)).resolve()
        verification = verify_design_bundle(path)
        if not verification["valid"]:
            raise ReportingError(f"design bundle {path} failed verification")
        design_bundles.append(
            {
                "path": _relative(path, root),
                "manifest_sha256": _sha256(path / "bundle_manifest.json"),
                "manifest": verification["manifest"],
            }
        )
    model_runs = []
    for raw_path in report_inputs["model_runs"]:  # type: ignore[index]
        path = (root / str(raw_path)).resolve()
        verification = verify_model_run(path)
        if not verification["valid"]:
            raise ReportingError(f"model run {path} failed verification")
        model_runs.append(
            {
                "path": _relative(path, root),
                "manifest_sha256": _sha256(path / "run_manifest.json"),
                "manifest": verification["manifest"],
            }
        )
    attack_bundles = []
    for raw_path in report_inputs["attack_bundles"]:  # type: ignore[index]
        path = (root / str(raw_path)).resolve()
        verification = verify_attack_bundle(path)
        if not verification["valid"]:
            raise ReportingError(f"attack bundle {path} failed verification")
        attack_bundles.append(
            {
                "path": _relative(path, root),
                "manifest_sha256": _sha256(path / "attack_manifest.json"),
                "manifest": verification["manifest"],
                "summaries": _jsonl(path / "attack_summaries.jsonl"),
            }
        )
    analysis_bundles = []
    for raw_path in report_inputs["analysis_bundles"]:  # type: ignore[index]
        path = (root / str(raw_path)).resolve()
        verification = verify_analysis_bundle(path)
        if not verification["valid"]:
            raise ReportingError(f"analysis bundle {path} failed verification")
        analysis_bundles.append(
            {
                "path": _relative(path, root),
                "manifest_sha256": _sha256(path / "analysis_manifest.json"),
                "manifest": verification["manifest"],
            }
        )
    return {
        "schema_version": CANONICAL_RESULTS_SCHEMA_VERSION,
        "report_id": report_inputs["report_id"],
        "claim_status": "research_report_not_publish_ready",
        "design_bundles": design_bundles,
        "model_runs": model_runs,
        "attack_bundles": attack_bundles,
        "analysis_bundles": analysis_bundles,
        "excluded_evidence": report_inputs["excluded_evidence"],
        "supported_claims": [
            "serialized treatments and assignment rotation pass executable validation",
            "raw scoring preserves the audited training serialization and target boundary",
            "the attack ladder detects extreme 64x exposure in two toy-model assignments",
            "an exposure cap removes repeated records in the toy control",
        ],
        "unsupported_claims": [
            "effects of the main 8x factorial treatment",
            "generalization across scientifically relevant model families",
            "privacy certification or real-world demographic fairness",
            "confirmatory statistical significance",
            "publication-ready novelty",
            "a deduplication effect separated from training-dose and utility changes",
            "the originally written positive-control gate",
        ],
    }


def _power_svg() -> str:
    rows = power_table(
        assignment_counts=(16, 32, 48, 64, 128),
        standardized_effects=(0.25, 0.5, 0.8),
    )
    colors = {0.25: "#5B8FF9", 0.5: "#61DDAA", 0.8: "#F6BD16"}
    width, height = 720, 420
    left, top, plot_w, plot_h = 70, 35, 610, 320
    counts = (16, 32, 48, 64, 128)
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="360" y="22" text-anchor="middle" font-family="sans-serif" font-size="16">Assignment-level approximate power</text>',
    ]
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y = top + plot_h * (1.0 - tick)
        pieces.append(f'<line x1="{left}" y1="{y}" x2="{left+plot_w}" y2="{y}" stroke="#ddd"/>')
        pieces.append(f'<text x="{left-10}" y="{y+4}" text-anchor="end" font-family="sans-serif" font-size="11">{tick:.1f}</text>')
    for index, count in enumerate(counts):
        x = left + plot_w * index / (len(counts) - 1)
        pieces.append(f'<text x="{x}" y="{top+plot_h+22}" text-anchor="middle" font-family="sans-serif" font-size="11">{count}</text>')
    for effect in (0.25, 0.5, 0.8):
        values = [row for row in rows if row.standardized_effect == effect]
        points = " ".join(
            f"{left + plot_w * counts.index(row.assignment_count)/(len(counts)-1):.1f},{top + plot_h*(1-row.approximate_power):.1f}"
            for row in values
        )
        pieces.append(f'<polyline points="{points}" fill="none" stroke="{colors[effect]}" stroke-width="3"/>')
    pieces.append('<text x="375" y="400" text-anchor="middle" font-family="sans-serif" font-size="12">Independent training assignments</text>')
    pieces.append('</svg>')
    return "\n".join(pieces) + "\n"


def _attack_svg(results: Mapping[str, object]) -> str:
    selected = []
    for bundle in results["attack_bundles"]:  # type: ignore[index]
        path = str(bundle["path"])
        for summary in bundle["summaries"]:
            if summary["attack_name"] == "loss":
                selected.append((path, float(summary["roc_auc"])))
    width, row_height = 900, 34
    height = 60 + row_height * len(selected)
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="450" y="22" text-anchor="middle" font-family="sans-serif" font-size="16">Loss-attack AUROC by evidence bundle</text>',
    ]
    for index, (label, auc) in enumerate(selected):
        y = 40 + index * row_height
        color = "#E8684A" if "null_base" not in label and "dedup" not in label else "#5B8FF9"
        pieces.append(f'<text x="10" y="{y+16}" font-family="sans-serif" font-size="10">{html.escape(label[-64:])}</text>')
        pieces.append(f'<rect x="430" y="{y}" width="{auc*400:.1f}" height="20" fill="{color}"/>')
        pieces.append(f'<text x="{440+auc*400:.1f}" y="{y+15}" font-family="sans-serif" font-size="11">{auc:.3f}</text>')
    pieces.append('</svg>')
    return "\n".join(pieces) + "\n"


def _markdown(results: Mapping[str, object]) -> str:
    lines = [
        "# StratumMIA Evidence Report",
        "",
        "Status: **not publish-ready**. This report contains validated engineering evidence and exploratory toy-model controls, not a confirmatory main-study result.",
        "",
        "## Canonical Evidence",
        "",
        f"- Verified model runs: {len(results['model_runs'])}",
        f"- Verified design bundles: {len(results['design_bundles'])}",
        f"- Verified attack bundles: {len(results['attack_bundles'])}",
        f"- Verified analysis bundles: {len(results['analysis_bundles'])}",
        f"- Explicit exclusions/failures: {len(results['excluded_evidence'])}",
        "",
        "## Analysis Results",
        "",
        "| Evidence | Stage | Endpoint | Estimate | Effective N | Randomization p |",
        "|---|---|---|---:|---:|---:|",
    ]
    for value in results["analysis_bundles"]:  # type: ignore[index]
        manifest = value["manifest"]
        lines.append(
            f"| {value['path']} | {manifest['bundle_stage']} | {manifest['primary_endpoint']} | "
            f"{manifest['estimate']:.6f} | {manifest['effective_sample_size']} | "
            f"{manifest['randomization_p_value']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Supported Claims",
            "",
            *[f"- {value}" for value in results["supported_claims"]],  # type: ignore[index]
            "",
            "## Unsupported Claims",
            "",
            *[f"- {value}" for value in results["unsupported_claims"]],  # type: ignore[index]
            "",
            "## Evidence Visuals",
            "",
            "![Attack AUROC](attack_auc.svg)",
            "",
            "![Power](power.svg)",
            "",
            "Every row above is traceable through `canonical_results.json` to a hash-verified source bundle.",
        ]
    )
    return "\n".join(lines) + "\n"


def verify_report_bundle(root: str | Path) -> dict[str, object]:
    report_root = Path(root)
    manifest_path = report_root / "report_manifest.json"
    if not manifest_path.is_file():
        return {"valid": False, "errors": ["missing report_manifest.json"]}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"valid": False, "errors": [f"invalid report manifest: {exc}"]}
    errors: list[str] = []
    if manifest.get("schema_version") != REPORT_BUNDLE_MANIFEST_VERSION:
        errors.append("unsupported report manifest schema")
    artifacts = manifest.get("artifacts", {})
    if not isinstance(artifacts, dict):
        errors.append("report artifacts must be an object")
        artifacts = {}
    for relative, expected in artifacts.items():
        path = report_root / relative
        if not path.is_file():
            errors.append(f"missing artifact: {relative}")
        elif not isinstance(expected, dict) or _sha256(path) != expected.get("sha256"):
            errors.append(f"hash mismatch: {relative}")
    actual = {
        path.name
        for path in report_root.iterdir()
        if path.is_file() and path.name != "report_manifest.json"
    }
    for relative in sorted(actual - set(artifacts)):
        errors.append(f"undeclared artifact: {relative}")
    return {"valid": not errors, "errors": errors, "manifest": manifest}


def build_report_bundle(
    report_inputs_path: str | Path,
    *,
    workspace_root: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError(f"immutable report output already exists: {destination}")
    inputs = load_report_inputs(report_inputs_path)
    results = build_canonical_results(inputs, workspace_root=workspace_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.partial-", dir=destination.parent)
    )
    try:
        _write_json(temporary / "canonical_results.json", results)
        (temporary / "study_report.md").write_text(_markdown(results), encoding="utf-8")
        (temporary / "attack_auc.svg").write_text(_attack_svg(results), encoding="utf-8")
        (temporary / "power.svg").write_text(_power_svg(), encoding="utf-8")
        artifacts = {
            path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in sorted(temporary.iterdir())
            if path.is_file()
        }
        manifest = {
            "schema_version": REPORT_BUNDLE_MANIFEST_VERSION,
            "report_id": results["report_id"],
            "claim_status": results["claim_status"],
            "artifacts": artifacts,
        }
        _write_json(temporary / "report_manifest.json", manifest)
        verification = verify_report_bundle(temporary)
        if not verification["valid"]:
            raise ReportingError(f"report bundle failed verification: {verification['errors']}")
        os.replace(temporary, destination)
        return manifest
    except Exception as exc:
        if temporary.exists():
            failure = {
                "schema_version": "stratummia.failed_run.v1",
                "run_stage": "failed_report_build_no_claim",
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "retained_artifacts": {
                    path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
                    for path in sorted(temporary.iterdir())
                    if path.is_file()
                },
            }
            try:
                _write_json(temporary / "failure_manifest.json", failure)
                os.replace(temporary, destination)
            except OSError:
                pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the canonical StratumMIA report.")
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--workspace-root", default=".")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        manifest = build_report_bundle(
            args.inputs,
            workspace_root=args.workspace_root,
            output_dir=args.output_dir,
        )
    except (ReportingError, FileExistsError, ValueError) as exc:
        print(f"StratumMIA report failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
