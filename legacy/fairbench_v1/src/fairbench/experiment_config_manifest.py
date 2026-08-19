"""Manifest and integrity checks for paper-facing experiment configs."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from fairbench.artifacts import read_json_object, write_json
from fairbench.reproducibility import collect_git_provenance, sha256_file


EXPERIMENT_CONFIG_MANIFEST_SCHEMA_VERSION = (
    "fairbench.experiment_config_manifest.v1"
)

PAPER_EXPERIMENT_CONFIGS: tuple[dict[str, str], ...] = (
    {
        "path": "experiments/configs/tiny_smoke.json",
        "role": "mock_smoke",
    },
    {
        "path": "experiments/configs/hf_inference_smoke.json",
        "role": "hf_inference_smoke",
    },
    {
        "path": "experiments/configs/tiny_finetune.json",
        "role": "fine_tuning_smoke",
    },
    {
        "path": "experiments/configs/tiny_trained_checkpoint.json",
        "role": "trained_checkpoint_smoke",
    },
    {
        "path": "experiments/configs/memorization_sanity.json",
        "role": "privacy_sanity_check",
    },
    {
        "path": "experiments/configs/calibration_weak.json",
        "role": "privacy_training_strength_ablation",
    },
    {
        "path": "experiments/configs/calibration_medium.json",
        "role": "privacy_training_strength_ablation",
    },
    {
        "path": "experiments/configs/calibration_strong.json",
        "role": "privacy_training_strength_ablation",
    },
    {
        "path": "experiments/configs/calibration_hard_pairs.json",
        "role": "hard_pair_control",
    },
    {
        "path": "experiments/configs/groupwise_exposure_skew_real.json",
        "role": "privacy_groupwise_skew",
    },
    {
        "path": "experiments/configs/groupwise_exposure_hard_pairs.json",
        "role": "privacy_groupwise_hard_pairs",
    },
    {
        "path": (
            "experiments/configs/groupwise_exposure_hard_pairs_seeded.json"
        ),
        "role": "privacy_three_seed_wrapper",
    },
    {
        "path": "experiments/configs/extraction_budget_probe.json",
        "role": "privacy_extraction_budget",
    },
    {
        "path": "experiments/configs/refusal/anchor_validation.json",
        "role": "refusal_anchor_validation",
    },
    {
        "path": "experiments/configs/refusal/model_generation_smoke.json",
        "role": "refusal_model_generation_smoke",
    },
    {
        "path": (
            "experiments/configs/refusal/"
            "model_generation_instruct_smoke.json"
        ),
        "role": "refusal_model_generation_smoke",
    },
    {
        "path": "experiments/configs/refusal/power_analysis.json",
        "role": "refusal_power_analysis",
    },
    {
        "path": "experiments/configs/calibration_module/anchor_validation.json",
        "role": "calibration_anchor_validation",
    },
    {
        "path": (
            "experiments/configs/calibration_module/"
            "model_evaluation_smoke.json"
        ),
        "role": "calibration_model_probability_smoke",
    },
    {
        "path": (
            "experiments/configs/calibration_module/"
            "model_evaluation_smollm2_135m_instruct_smoke.json"
        ),
        "role": "calibration_model_probability_smoke",
    },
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


def _metadata_field(raw: Mapping[str, Any], key: str) -> Any:
    value = raw.get(key)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return None


def _config_record(
    *,
    repo_root: Path,
    path: str,
    role: str,
) -> dict[str, Any]:
    config_path = _resolve(repo_root, path)
    record: dict[str, Any] = {
        "path": _portable_path(path),
        "role": role,
        "available": config_path.is_file(),
        "size_bytes": None,
        "sha256": None,
        "schema_version": None,
        "experiment_id": None,
        "module_id": None,
        "module_version": None,
        "problem_set_id": None,
    }
    if not config_path.is_file():
        return record
    try:
        raw = read_json_object(config_path)
    except (OSError, ValueError) as exc:
        record["parse_error"] = str(exc)
        return record
    record.update(
        {
            "size_bytes": config_path.stat().st_size,
            "sha256": sha256_file(config_path),
            "schema_version": _metadata_field(raw, "schema_version"),
            "experiment_id": _metadata_field(raw, "experiment_id"),
            "module_id": _metadata_field(raw, "module_id"),
            "module_version": _metadata_field(raw, "module_version"),
            "problem_set_id": _metadata_field(raw, "problem_set_id"),
        }
    )
    return record


def _load_model_run_cards(
    *,
    repo_root: Path,
    reports_dir: str | Path,
) -> list[dict[str, Any]]:
    reports_root = _resolve(repo_root, reports_dir)
    manifest_path = reports_root / "model-runs" / "model_run_card_manifest.json"
    if not manifest_path.is_file():
        return []
    manifest = read_json_object(manifest_path)
    cards: list[dict[str, Any]] = []
    entries = manifest.get("cards", [])
    if not isinstance(entries, list):
        return cards
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        raw_path = entry.get("json_path")
        if not isinstance(raw_path, str):
            continue
        path = _resolve(repo_root, raw_path)
        if path.is_file():
            cards.append(read_json_object(path))
    return cards


def _source_config_record(
    *,
    repo_root: Path,
    card: Mapping[str, Any],
) -> dict[str, Any] | None:
    problem_set = card.get("problem_set")
    if not isinstance(problem_set, Mapping):
        return None
    raw_path = problem_set.get("source_config_path")
    if not isinstance(raw_path, str):
        return None
    expected_sha = problem_set.get("source_config_sha256")
    path = _resolve(repo_root, raw_path)
    actual_sha = sha256_file(path) if path.is_file() else None
    return {
        "run_id": card.get("run_id"),
        "module_id": card.get("module_id"),
        "run_type": card.get("run_type"),
        "source_manifest": card.get("source_manifest"),
        "source_config_path": _portable_path(raw_path),
        "source_config_available": path.is_file(),
        "source_config_sha256": expected_sha,
        "current_source_config_sha256": actual_sha,
        "source_config_matches": (
            actual_sha == expected_sha
            if isinstance(expected_sha, str) and actual_sha is not None
            else False
        ),
        "effective_config_sha256": problem_set.get(
            "effective_config_sha256"
        ),
        "problem_set_id": problem_set.get("problem_set_id"),
    }


def _unique_source_records(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, Any]] = []
    for record in records:
        key = (
            str(record.get("run_id")),
            str(record.get("source_config_path")),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(dict(record))
    return unique


def build_experiment_config_manifest(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
    generated_at: str | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    config_records = [
        _config_record(
            repo_root=root,
            path=entry["path"],
            role=entry["role"],
        )
        for entry in PAPER_EXPERIMENT_CONFIGS
    ]
    source_records = [
        record
        for record in (
            _source_config_record(repo_root=root, card=card)
            for card in _load_model_run_cards(
                repo_root=root,
                reports_dir=reports_dir,
            )
        )
        if record is not None
    ]
    source_records = _unique_source_records(source_records)
    missing_configs = [
        str(record["path"])
        for record in config_records
        if record.get("available") is not True
    ]
    mismatched_sources = [
        str(record["run_id"])
        for record in source_records
        if record.get("source_config_matches") is not True
    ]
    return {
        "schema_version": EXPERIMENT_CONFIG_MANIFEST_SCHEMA_VERSION,
        "generated_at": generated_at or _now_iso(),
        "repo_root": str(root),
        "reports_dir": str(Path(reports_dir)),
        "git": collect_git_provenance(root),
        "summary": {
            "paper_config_count": len(config_records),
            "paper_config_available_count": sum(
                record.get("available") is True
                for record in config_records
            ),
            "paper_config_missing_count": len(missing_configs),
            "paper_config_missing_paths": missing_configs,
            "source_run_count": len(source_records),
            "source_config_available_count": sum(
                record.get("source_config_available") is True
                for record in source_records
            ),
            "source_config_mismatch_count": len(mismatched_sources),
            "source_config_mismatch_run_ids": mismatched_sources,
        },
        "paper_configs": config_records,
        "source_run_configs": source_records,
        "claim_boundary": [
            "config manifest only; does not rerun experiments",
            "hashes current config files and links recorded source configs",
            "synthetic-only configs remain subject to module boundaries",
        ],
    }


def verify_experiment_config_manifest(
    manifest_path: str | Path,
    *,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    manifest = read_json_object(manifest_path)
    errors: list[str] = []
    if manifest.get("schema_version") != EXPERIMENT_CONFIG_MANIFEST_SCHEMA_VERSION:
        errors.append(
            f"unsupported schema_version: {manifest.get('schema_version')!r}"
        )
    paper_configs = manifest.get("paper_configs")
    if not isinstance(paper_configs, list):
        errors.append("paper_configs is missing or not a list")
        paper_configs = []
    checked_configs = 0
    for record in paper_configs:
        if not isinstance(record, Mapping):
            errors.append("paper config record is not an object")
            continue
        raw_path = record.get("path")
        if not isinstance(raw_path, str):
            errors.append("paper config path is missing")
            continue
        path = _resolve(root, raw_path)
        if not path.is_file():
            errors.append(f"{raw_path}: config missing")
            continue
        checked_configs += 1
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
    source_records = manifest.get("source_run_configs")
    if not isinstance(source_records, list):
        errors.append("source_run_configs is missing or not a list")
        source_records = []
    checked_sources = 0
    for record in source_records:
        if not isinstance(record, Mapping):
            errors.append("source run config record is not an object")
            continue
        raw_path = record.get("source_config_path")
        if not isinstance(raw_path, str):
            errors.append("source config path is missing")
            continue
        path = _resolve(root, raw_path)
        if not path.is_file():
            errors.append(f"{raw_path}: source config missing")
            continue
        checked_sources += 1
        actual_hash = sha256_file(path)
        expected_hash = record.get("source_config_sha256")
        if expected_hash != actual_hash:
            errors.append(
                f"{record.get('run_id')}: source config sha256 mismatch"
            )
    summary = manifest.get("summary", {})
    if isinstance(summary, Mapping):
        if summary.get("paper_config_missing_count") != 0:
            errors.append("summary reports missing paper configs")
        if summary.get("source_config_mismatch_count") != 0:
            errors.append("summary reports source config mismatches")
    return {
        "valid": not errors,
        "manifest_path": str(manifest_path),
        "schema_version": manifest.get("schema_version"),
        "checked_paper_config_count": checked_configs,
        "checked_source_config_count": checked_sources,
        "errors": errors,
    }


def render_experiment_config_manifest_markdown(
    manifest: Mapping[str, Any],
) -> str:
    summary = manifest.get("summary", {})
    lines = [
        "# FairBench Experiment Config Manifest",
        "",
        f"- Generated at: `{manifest.get('generated_at')}`",
        f"- Schema: `{manifest.get('schema_version')}`",
    ]
    if isinstance(summary, Mapping):
        lines.extend(
            [
                f"- Paper config count: `{summary.get('paper_config_count')}`",
                (
                    "- Paper config missing count: "
                    f"`{summary.get('paper_config_missing_count')}`"
                ),
                f"- Source run count: `{summary.get('source_run_count')}`",
                (
                    "- Source config mismatch count: "
                    f"`{summary.get('source_config_mismatch_count')}`"
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## Paper Configs",
            "",
            "| path | role | experiment | module | sha256 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for record in manifest.get("paper_configs", []):
        if not isinstance(record, Mapping):
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    str(record.get("path")),
                    str(record.get("role")),
                    str(record.get("experiment_id")),
                    str(record.get("module_id")),
                    str(record.get("sha256")),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Source Run Configs",
            "",
            "| run | module | source config | matches recorded hash |",
            "| --- | --- | --- | --- |",
        ]
    )
    for record in manifest.get("source_run_configs", []):
        if not isinstance(record, Mapping):
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    str(record.get("run_id")),
                    str(record.get("module_id")),
                    str(record.get("source_config_path")),
                    str(record.get("source_config_matches")),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Claim Boundary", ""])
    boundaries = manifest.get("claim_boundary", [])
    if isinstance(boundaries, list):
        lines.extend(f"- {boundary}" for boundary in boundaries)
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```powershell",
            (
                "python -m fairbench.experiment_config_manifest "
                "--repo-root . --reports-dir reports "
                "--output-dir reports/configs"
            ),
            (
                "python -m fairbench.experiment_config_manifest "
                "--verify reports/configs/experiment_config_manifest.json"
            ),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_experiment_config_manifest_artifacts(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
    output_dir: str | Path = "reports/configs",
) -> dict[str, Any]:
    manifest = build_experiment_config_manifest(
        repo_root=repo_root,
        reports_dir=reports_dir,
    )
    root = Path(repo_root).resolve()
    output_root = _resolve(root, output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / "experiment_config_manifest.json"
    markdown_path = output_root / "experiment_config_manifest.md"
    write_json(json_path, manifest)
    markdown_path.write_text(
        render_experiment_config_manifest_markdown(manifest),
        encoding="utf-8",
    )
    summary = manifest["summary"]
    return {
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "paper_config_count": summary["paper_config_count"],
        "paper_config_missing_count": summary[
            "paper_config_missing_count"
        ],
        "source_config_mismatch_count": summary[
            "source_config_mismatch_count"
        ],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Write or verify the FairBench paper-facing experiment config "
            "manifest."
        )
    )
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--output-dir", default="reports/configs")
    parser.add_argument("--verify")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify:
        result = verify_experiment_config_manifest(
            args.verify,
            repo_root=args.repo_root,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["valid"] else 1
    result = write_experiment_config_manifest_artifacts(
        repo_root=args.repo_root,
        reports_dir=args.reports_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return (
        0
        if result["paper_config_missing_count"] == 0
        and result["source_config_mismatch_count"] == 0
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
