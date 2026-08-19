"""Immutable, hash-verified raw design bundles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from stratummia.builder import StudyDataset
from stratummia.validation import DesignValidation


BUNDLE_SCHEMA_VERSION = "stratummia.raw_bundle.v1"


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(_canonical_json(record) + "\n")
            count += 1
    return count


def write_design_bundle(
    output_dir: str | Path,
    *,
    dataset: StudyDataset,
    validation: DesignValidation,
) -> dict[str, object]:
    """Write a new bundle and refuse to mutate an existing non-empty directory."""

    validation.require_passed()
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"immutable bundle destination is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "study_spec": root / "study_spec.json",
        "assignments": root / "assignments.jsonl",
        "items": root / "items.jsonl",
        "training_records": root / "training_records.jsonl",
        "design_validation": root / "design_validation.json",
    }
    _write_json(paths["study_spec"], dataset.spec.to_dict())
    counts = {
        "assignments": _write_jsonl(paths["assignments"], (row.to_dict() for row in dataset.assignments)),
        "items": _write_jsonl(paths["items"], (row.to_dict() for row in dataset.items)),
        "training_records": _write_jsonl(
            paths["training_records"], (row.to_dict() for row in dataset.training_records)
        ),
    }
    _write_json(paths["design_validation"], validation.to_dict())
    inventory = {
        name: {
            "path": path.name,
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for name, path in paths.items()
    }
    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "study_id": dataset.spec.study_id,
        "study_mode": dataset.spec.study_mode,
        "bundle_stage": "validated_design_pre_training",
        "counts": counts,
        "artifact_inventory": inventory,
        "claim_boundary": [
            "validated experimental design only",
            "no model has been trained or evaluated by this bundle",
            "no empirical memorization, privacy, or fairness claim",
        ],
    }
    manifest_path = root / "bundle_manifest.json"
    _write_json(manifest_path, manifest)
    return manifest


def verify_design_bundle(output_dir: str | Path) -> dict[str, object]:
    root = Path(output_dir)
    manifest_path = root / "bundle_manifest.json"
    errors: list[str] = []
    if not manifest_path.is_file():
        return {
            "schema_version": "stratummia.bundle_verification.v1",
            "valid": False,
            "errors": ["missing bundle_manifest.json"],
            "checked_artifact_count": 0,
        }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {
            "schema_version": "stratummia.bundle_verification.v1",
            "valid": False,
            "errors": [f"invalid bundle manifest: {exc}"],
            "checked_artifact_count": 0,
        }
    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        errors.append("unsupported bundle manifest schema")
    inventory = manifest.get("artifact_inventory", {})
    if not isinstance(inventory, dict):
        errors.append("artifact_inventory must be an object")
        inventory = {}
    declared_paths: set[str] = set()
    for name, record in inventory.items():
        if not isinstance(record, dict):
            errors.append(f"invalid inventory record: {name}")
            continue
        declared_paths.add(str(record.get("path")))
        path = root / str(record.get("path"))
        if not path.is_file():
            errors.append(f"missing artifact {name}: {path.name}")
            continue
        actual = _sha256(path)
        if actual != record.get("sha256"):
            errors.append(f"hash mismatch for {name}: {path.name}")
    actual_paths = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name != "bundle_manifest.json"
    }
    for relative in sorted(actual_paths - declared_paths):
        errors.append(f"undeclared artifact: {relative}")
    return {
        "schema_version": "stratummia.bundle_verification.v1",
        "valid": not errors,
        "errors": errors,
        "checked_artifact_count": len(inventory),
        "manifest": manifest,
    }
