"""Reproducibility metadata and integrity checks for FairBench runs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from fairbench.artifacts import read_json_object, write_json
from fairbench.config import ExperimentConfig


RUN_MANIFEST_SCHEMA_VERSION = "fairbench.run_manifest.v1"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _run_git(args: list[str], cwd: str | Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def collect_git_provenance(cwd: str | Path = ".") -> dict[str, object]:
    commit = _run_git(["rev-parse", "HEAD"], cwd)
    status = _run_git(["status", "--short"], cwd)
    branch = _run_git(["branch", "--show-current"], cwd)
    if commit is None:
        return {"available": False, "commit": None, "branch": None, "dirty": None}
    return {
        "available": True,
        "commit": commit,
        "branch": branch or None,
        "dirty": bool(status),
        "status_short": status.splitlines() if status else [],
    }


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_runtime_environment() -> dict[str, object]:
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": {
            "fairbench": _package_version("fairbench"),
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
        },
    }


def resolved_problem_set_id(config: ExperimentConfig) -> str:
    return config.problem_set_id or f"{config.experiment_id}_items_v1"


def build_artifact_inventory(
    artifact_paths: Mapping[str, str],
    *,
    artifact_dir: str | Path,
) -> dict[str, dict[str, object]]:
    root = Path(artifact_dir).resolve()
    inventory: dict[str, dict[str, object]] = {}
    for artifact_name, raw_path in sorted(artifact_paths.items()):
        if artifact_name == "run_manifest":
            continue
        path = Path(raw_path)
        if not path.is_file():
            continue
        resolved = path.resolve()
        try:
            portable_path = resolved.relative_to(root).as_posix()
        except ValueError:
            portable_path = str(resolved)
        inventory[artifact_name] = {
            "path": portable_path,
            "sha256": sha256_file(resolved),
            "size_bytes": resolved.stat().st_size,
        }
    return inventory


def build_run_manifest(
    *,
    config_path: str | Path,
    config: ExperimentConfig,
    output_dir: str | Path,
    artifact_dir: str | Path,
    checkpoint_dir: str,
    artifact_paths: Mapping[str, str],
    counts: Mapping[str, int],
    pairwise_mia_accuracy: float,
    repo_root: str | Path = ".",
) -> dict[str, object]:
    source_config_path = Path(config_path)
    effective_config_path = Path(artifact_paths["experiment_config"])
    effective_config = read_json_object(effective_config_path)
    source_hash = sha256_file(source_config_path) if source_config_path.is_file() else None
    seed = config.dataset.seed
    training_seed = config.fine_tuning.seed if config.fine_tuning else None
    revision = config.fine_tuning.revision if config.fine_tuning else None
    return {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": config.experiment_id,
        "experiment_id": config.experiment_id,
        "module": {
            "module_id": config.module_id,
            "module_version": config.module_version,
        },
        "problem_set": {
            "problem_set_id": resolved_problem_set_id(config),
            "item_schema_version": config.item_schema_version,
            "source_type": "synthetic",
            "source_config_path": str(source_config_path),
            "source_config_sha256": source_hash,
            "effective_config_sha256": canonical_json_sha256(effective_config),
        },
        "model": {
            "name": config.fine_tuning.model_name if config.fine_tuning else None,
            "revision": revision,
            "provider": "huggingface",
            "backend": "local",
            "checkpoint_dir": checkpoint_dir,
            "device": config.fine_tuning.device if config.fine_tuning else None,
        },
        "execution": {
            "output_dir": str(output_dir),
            "artifact_dir": str(artifact_dir),
            "dataset_seed": seed,
            "training_seed": training_seed,
            "git": collect_git_provenance(repo_root),
            "environment": collect_runtime_environment(),
        },
        "counts": dict(counts),
        "metrics": {"pairwise_mia_accuracy": pairwise_mia_accuracy},
        # Retained for compatibility with existing artifact consumers.
        "output_dir": str(output_dir),
        "artifact_dir": str(artifact_dir),
        "checkpoint_dir": checkpoint_dir,
        "base_model_name": config.fine_tuning.model_name if config.fine_tuning else None,
        "device": config.fine_tuning.device if config.fine_tuning else None,
        "pairwise_mia_accuracy": pairwise_mia_accuracy,
        "source_config_path": str(source_config_path),
        "artifact_paths": dict(artifact_paths),
        "artifact_inventory": build_artifact_inventory(
            artifact_paths,
            artifact_dir=artifact_dir,
        ),
        "safety_boundaries": {
            "synthetic_data_only": True,
            "synthetic_groups_only": True,
            "real_pii": False,
            "closed_source_membership_claims": False,
        },
    }


def write_run_manifest(path: str | Path, **kwargs: object) -> dict[str, object]:
    manifest = build_run_manifest(**kwargs)  # type: ignore[arg-type]
    write_json(path, manifest)
    return manifest


def verify_run_manifest(path: str | Path) -> dict[str, object]:
    manifest_path = Path(path)
    manifest = read_json_object(manifest_path)
    errors: list[str] = []
    if manifest.get("schema_version") != RUN_MANIFEST_SCHEMA_VERSION:
        errors.append(
            f"unsupported schema_version: {manifest.get('schema_version')!r}"
        )
    inventory = manifest.get("artifact_inventory")
    if not isinstance(inventory, Mapping):
        errors.append("artifact_inventory is missing or not an object")
        inventory = {}
    checked = 0
    for name, raw_record in inventory.items():
        if not isinstance(raw_record, Mapping):
            errors.append(f"{name}: inventory record is not an object")
            continue
        raw_path = raw_record.get("path")
        expected_hash = raw_record.get("sha256")
        expected_size = raw_record.get("size_bytes")
        if not isinstance(raw_path, str):
            errors.append(f"{name}: path is missing")
            continue
        artifact_path = Path(raw_path)
        if not artifact_path.is_absolute():
            artifact_path = manifest_path.parent / artifact_path
        if not artifact_path.is_file():
            errors.append(f"{name}: artifact missing: {artifact_path}")
            continue
        checked += 1
        actual_size = artifact_path.stat().st_size
        actual_hash = sha256_file(artifact_path)
        if actual_size != expected_size:
            errors.append(
                f"{name}: size mismatch (expected {expected_size}, got {actual_size})"
            )
        if actual_hash != expected_hash:
            errors.append(f"{name}: sha256 mismatch")
    effective_config = manifest_path.parent / "experiment_config.json"
    problem_set = manifest.get("problem_set")
    if effective_config.is_file() and isinstance(problem_set, Mapping):
        expected_config_hash = problem_set.get("effective_config_sha256")
        actual_config_hash = canonical_json_sha256(read_json_object(effective_config))
        if expected_config_hash != actual_config_hash:
            errors.append("experiment_config: canonical hash mismatch")
    return {
        "valid": not errors,
        "manifest_path": str(manifest_path),
        "schema_version": manifest.get("schema_version"),
        "checked_artifact_count": checked,
        "errors": errors,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify SHA-256 integrity for a FairBench v1 run manifest."
    )
    parser.add_argument("manifest", help="Path to artifacts/run_manifest.json.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = verify_run_manifest(args.manifest)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
