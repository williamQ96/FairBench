"""Immutable causal-analysis bundles from complete verified attack run sets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Mapping

from stratummia.analysis import (
    ENDPOINT_SCHEMA_VERSION,
    EndpointRecord,
    estimate_factor_effect,
    restricted_randomization_test,
)
from stratummia.analysis_plan import (
    AnalysisPlan,
    load_analysis_plan,
    validate_plan_for_study,
)
from stratummia.run_attacks import verify_attack_bundle
from stratummia.schema import StudySpec, load_study_spec


ANALYSIS_BUNDLE_MANIFEST_VERSION = "stratummia.analysis_bundle.v1"


class AnalysisBundleError(RuntimeError):
    """Raised when source evidence is incomplete or an analysis cannot be published."""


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


def endpoint_from_mapping(raw: Mapping[str, object]) -> EndpointRecord:
    try:
        row = EndpointRecord(
            schema_version=str(raw["schema_version"]),
            study_id=str(raw["study_id"]),
            model_run_id=str(raw["model_run_id"]),
            assignment_id=str(raw["assignment_id"]),
            assignment_replicate=int(raw["assignment_replicate"]),
            checkpoint_id=str(raw["checkpoint_id"]),
            stratum_id=str(raw["stratum_id"]),
            treatment_cell_id=str(raw["treatment_cell_id"]),
            metric_name=str(raw["metric_name"]),
            observation_id=str(raw["observation_id"]),
            value=float(raw["value"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise AnalysisBundleError(f"invalid causal endpoint: {exc}") from exc
    if row.schema_version != ENDPOINT_SCHEMA_VERSION:
        raise AnalysisBundleError("unsupported causal endpoint schema")
    return row


def _load_endpoints(path: Path) -> tuple[EndpointRecord, ...]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AnalysisBundleError(
                    f"invalid endpoint JSON at {path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(raw, Mapping):
                raise AnalysisBundleError(f"endpoint at {path}:{line_number} is not an object")
            rows.append(endpoint_from_mapping(raw))
    return tuple(rows)


def _inventory(root: Path) -> dict[str, dict[str, object]]:
    return {
        path.relative_to(root).as_posix(): {
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "analysis_manifest.json"
    }


def verify_analysis_bundle(root: str | Path) -> dict[str, object]:
    bundle_root = Path(root)
    manifest_path = bundle_root / "analysis_manifest.json"
    if not manifest_path.is_file():
        return {"valid": False, "errors": ["missing analysis_manifest.json"]}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"valid": False, "errors": [f"invalid analysis manifest: {exc}"]}
    errors: list[str] = []
    if manifest.get("schema_version") != ANALYSIS_BUNDLE_MANIFEST_VERSION:
        errors.append("unsupported analysis manifest schema")
    artifacts = manifest.get("artifacts", {})
    if not isinstance(artifacts, dict):
        errors.append("analysis manifest artifacts must be an object")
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


def run_analysis_bundle(
    study: StudySpec,
    plan: AnalysisPlan,
    *,
    attack_bundle_dirs: Iterable[str | Path],
    output_dir: str | Path,
    bootstrap_seed: int = 0,
    randomization_seed: int = 0,
) -> dict[str, object]:
    validate_plan_for_study(plan, study)
    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError(f"immutable analysis output already exists: {destination}")
    sources = tuple(Path(value).resolve() for value in attack_bundle_dirs)
    if len(sources) != study.assignment_replicates:
        raise AnalysisBundleError(
            f"analysis requires exactly {study.assignment_replicates} attack bundles; "
            f"received {len(sources)}"
        )
    manifests = []
    endpoints: list[EndpointRecord] = []
    for source in sources:
        verification = verify_attack_bundle(source)
        if not verification["valid"]:
            raise AnalysisBundleError(
                f"attack bundle {source} failed verification: {verification['errors']}"
            )
        manifest = verification["manifest"]
        manifests.append(manifest)
        endpoints.extend(_load_endpoints(source / "causal_endpoints.jsonl"))
    source_runs = [str(value["source_model_run_id"]) for value in manifests]
    if len(set(source_runs)) != study.assignment_replicates:
        raise AnalysisBundleError("source model-run identifiers must be unique")
    primary_rows = tuple(
        row
        for row in endpoints
        if row.metric_name == plan.primary_endpoint
        and row.checkpoint_id == plan.checkpoint_id
    )
    estimate = estimate_factor_effect(
        study,
        primary_rows,
        factor_name=plan.primary_factor,
        metric_name=plan.primary_endpoint,
        checkpoint_id=plan.checkpoint_id,
        confidence_level=plan.confidence_level,
        bootstrap_resamples=plan.bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    randomization = restricted_randomization_test(
        study,
        primary_rows,
        factor_name=plan.primary_factor,
        metric_name=plan.primary_endpoint,
        checkpoint_id=plan.checkpoint_id,
        randomizations=plan.randomization_draws,
        seed=randomization_seed,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.partial-", dir=destination.parent)
    )
    try:
        _write_json(temporary / "study_spec.json", study.to_dict())
        _write_json(temporary / "analysis_plan.json", plan.to_dict())
        estimate_dict = asdict(estimate)
        estimate_dict.pop("block_contrasts")
        _write_json(temporary / "primary_effect.json", estimate_dict)
        _write_jsonl(
            temporary / "assignment_contrasts.jsonl",
            (asdict(value) for value in estimate.block_contrasts),
        )
        _write_json(temporary / "randomization_test.json", asdict(randomization))
        source_inventory = [
            {
                "path": str(source),
                "source_model_run_id": manifest["source_model_run_id"],
                "attack_manifest_sha256": _sha256(source / "attack_manifest.json"),
            }
            for source, manifest in zip(sources, manifests)
        ]
        _write_json(temporary / "source_attack_bundles.json", source_inventory)
        stage = (
            "confirmatory_causal_analysis"
            if plan.status == "locked" and study.study_mode == "confirmatory"
            else "exploratory_causal_analysis"
        )
        manifest = {
            "schema_version": ANALYSIS_BUNDLE_MANIFEST_VERSION,
            "bundle_stage": stage,
            "study_id": study.study_id,
            "plan_id": plan.plan_id,
            "plan_status": plan.status,
            "primary_endpoint": plan.primary_endpoint,
            "primary_factor": plan.primary_factor,
            "source_model_runs": source_runs,
            "effective_sample_size": estimate.effective_sample_size,
            "estimate": estimate.estimate,
            "confidence_interval": list(estimate.confidence_interval),
            "randomization_p_value": randomization.p_value,
            "artifacts": _inventory(temporary),
        }
        _write_json(temporary / "analysis_manifest.json", manifest)
        verification = verify_analysis_bundle(temporary)
        if not verification["valid"]:
            raise AnalysisBundleError(
                f"analysis bundle failed verification: {verification['errors']}"
            )
        os.replace(temporary, destination)
        return manifest
    except Exception as exc:
        if temporary.exists():
            failure = {
                "schema_version": "stratummia.failed_run.v1",
                "run_stage": "failed_analysis_run_no_claim",
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "study_id": study.study_id,
                "plan_id": plan.plan_id,
                "retained_artifacts": _inventory(temporary),
            }
            try:
                _write_json(temporary / "failure_manifest.json", failure)
                os.replace(temporary, destination)
            except OSError:
                pass
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze a complete StratumMIA run set.")
    parser.add_argument("--study-spec", required=True)
    parser.add_argument("--analysis-plan", required=True)
    parser.add_argument("--attack-bundle", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--randomization-seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = run_analysis_bundle(
            load_study_spec(args.study_spec),
            load_analysis_plan(args.analysis_plan),
            attack_bundle_dirs=args.attack_bundle,
            output_dir=args.output_dir,
            bootstrap_seed=args.bootstrap_seed,
            randomization_seed=args.randomization_seed,
        )
    except (AnalysisBundleError, FileExistsError, ValueError) as exc:
        print(f"StratumMIA analysis failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
