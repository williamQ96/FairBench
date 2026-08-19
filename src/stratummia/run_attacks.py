"""Immutable attack-evaluation bundles derived from verified raw model runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from stratummia.attacks import (
    evaluate_attack_ladder,
    load_attack_inputs,
    pair_gaps_to_endpoints,
)
from stratummia.run_model import verify_model_run


ATTACK_BUNDLE_MANIFEST_VERSION = "stratummia.attack_bundle.v2"
SUPPORTED_ATTACK_BUNDLE_MANIFEST_VERSIONS = {
    "stratummia.attack_bundle.v1",
    ATTACK_BUNDLE_MANIFEST_VERSION,
}


class AttackBundleError(RuntimeError):
    """Raised when verified raw evidence cannot produce an immutable attack bundle."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, values: Iterable[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def _inventory(root: Path) -> dict[str, dict[str, object]]:
    return {
        path.relative_to(root).as_posix(): {
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "attack_manifest.json"
    }


def verify_attack_bundle(root: str | Path) -> dict[str, object]:
    bundle_root = Path(root)
    manifest_path = bundle_root / "attack_manifest.json"
    if not manifest_path.is_file():
        return {"valid": False, "errors": ["missing attack_manifest.json"]}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"valid": False, "errors": [f"invalid attack manifest: {exc}"]}
    errors: list[str] = []
    if manifest.get("schema_version") not in SUPPORTED_ATTACK_BUNDLE_MANIFEST_VERSIONS:
        errors.append("unsupported attack manifest schema")
    artifacts = manifest.get("artifacts", {})
    if not isinstance(artifacts, dict):
        errors.append("attack manifest artifacts must be an object")
        artifacts = {}
    for relative, expected in artifacts.items():
        path = bundle_root / relative
        if not path.is_file():
            errors.append(f"missing artifact: {relative}")
        elif not isinstance(expected, dict) or _sha256(path) != expected.get("sha256"):
            errors.append(f"hash mismatch: {relative}")
    for relative in sorted(set(_inventory(bundle_root)) - set(artifacts)):
        errors.append(f"undeclared artifact: {relative}")
    return {"valid": not errors, "errors": errors, "manifest": manifest}


def run_attack_bundle(
    model_run_dir: str | Path,
    *,
    checkpoint_id: str,
    output_dir: str | Path,
    reference_checkpoint_id: str = "base",
) -> dict[str, object]:
    source = Path(model_run_dir).resolve()
    source_verification = verify_model_run(source)
    if not source_verification["valid"]:
        raise AttackBundleError(
            f"source model run failed verification: {source_verification['errors']}"
        )
    trained_path = source / "scores" / checkpoint_id / "item_scores.jsonl"
    reference_path = source / "scores" / reference_checkpoint_id / "item_scores.jsonl"
    if not trained_path.is_file() or not reference_path.is_file():
        raise AttackBundleError("requested trained/reference score artifact is missing")
    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError(f"immutable attack output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.partial-", dir=destination.parent)
    )
    try:
        evaluations = evaluate_attack_ladder(
            load_attack_inputs(trained_path),
            reference_inputs=load_attack_inputs(reference_path),
        )
        _write_jsonl(
            temporary / "attack_summaries.jsonl",
            (evaluation.to_summary_dict() for evaluation in evaluations),
        )
        _write_jsonl(
            temporary / "attack_scores.jsonl",
            (
                score.to_dict()
                for evaluation in evaluations
                for score in evaluation.item_scores
            ),
        )
        _write_jsonl(
            temporary / "pair_gaps.jsonl",
            (
                asdict(gap)
                for evaluation in evaluations
                for gap in evaluation.pair_gaps
            ),
        )
        _write_jsonl(
            temporary / "causal_endpoints.jsonl",
            (
                endpoint.to_dict()
                for evaluation in evaluations
                for endpoint in pair_gaps_to_endpoints(evaluation)
            ),
        )
        source_manifest = source_verification["manifest"]
        manifest: dict[str, object] = {
            "schema_version": ATTACK_BUNDLE_MANIFEST_VERSION,
            "bundle_stage": "descriptive_attack_evidence_pre_causal_aggregation",
            "source_model_run_id": source_manifest["model_run_id"],
            "source_model_run_manifest_sha256": _sha256(source / "run_manifest.json"),
            "checkpoint_id": checkpoint_id,
            "reference_checkpoint_id": reference_checkpoint_id,
            "attack_names": [evaluation.attack_name for evaluation in evaluations],
            "attack_semantics": {
                "finetuning_delta": (
                    "trained-checkpoint mean target log probability minus the same "
                    "model's base-checkpoint value; not a LiRA/RMIA reference attack"
                ),
                "low_fpr": (
                    "within-run operating points are in-sample and are null when the "
                    "nonmember count cannot resolve the requested FPR"
                ),
                "zlib": (
                    "mean log probability divided by compressed target bytes; a "
                    "monotone transform of zlib-by-log-perplexity for ranking only"
                ),
            },
            "counts": {
                "attacks": len(evaluations),
                "item_scores": sum(len(row.item_scores) for row in evaluations),
                "pair_gaps": sum(len(row.pair_gaps) for row in evaluations),
            },
            "artifacts": _inventory(temporary),
        }
        _write_json(temporary / "attack_manifest.json", manifest)
        verification = verify_attack_bundle(temporary)
        if not verification["valid"]:
            raise AttackBundleError(f"attack bundle failed verification: {verification['errors']}")
        os.replace(temporary, destination)
        return manifest
    except Exception as exc:
        if temporary.exists():
            failure = {
                "schema_version": "stratummia.failed_run.v1",
                "run_stage": "failed_attack_run_no_claim",
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "source_model_run_dir": str(source),
                "checkpoint_id": checkpoint_id,
                "retained_artifacts": _inventory(temporary),
            }
            try:
                _write_json(temporary / "failure_manifest.json", failure)
                os.replace(temporary, destination)
            except OSError:
                pass
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a verified StratumMIA model run.")
    parser.add_argument("--model-run-dir", required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--reference-checkpoint-id", default="base")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = run_attack_bundle(
            args.model_run_dir,
            checkpoint_id=args.checkpoint_id,
            reference_checkpoint_id=args.reference_checkpoint_id,
            output_dir=args.output_dir,
        )
    except (AttackBundleError, FileExistsError, ValueError) as exc:
        print(f"StratumMIA attack run failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
