"""Audit member/non-member isolation in paper-facing Privacy training runs."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from fairbench.artifacts import read_json_object, read_jsonl, write_json
from fairbench.reproducibility import verify_run_manifest


PRIVACY_TRAINING_AUDIT_SCHEMA_VERSION = (
    "fairbench.privacy_training_audit.v1"
)
DEFAULT_OUTPUT_DIR = "reports/privacy-training-audit"
DEFAULT_JSON_NAME = "privacy_training_audit.json"
DEFAULT_MARKDOWN_NAME = "privacy_training_audit.md"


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


def _read_privacy_manifest_paths(
    *,
    repo_root: Path,
    reports_dir: str | Path,
) -> list[str]:
    card_path = (
        _resolve(repo_root, reports_dir)
        / "result-cards"
        / "fairbench_privacy_result_card.json"
    )
    card = read_json_object(card_path)
    provenance = card.get("provenance", {})
    run_manifests = (
        provenance.get("run_manifests", [])
        if isinstance(provenance, Mapping)
        else []
    )
    paths: list[str] = []
    if isinstance(run_manifests, list):
        for record in run_manifests:
            if isinstance(record, Mapping) and isinstance(record.get("path"), str):
                paths.append(str(record["path"]))
    return paths


def _artifact_path(
    *,
    repo_root: Path,
    manifest: Mapping[str, Any],
    artifact_name: str,
) -> Path | None:
    artifact_paths = manifest.get("artifact_paths", {})
    if not isinstance(artifact_paths, Mapping):
        return None
    raw_path = artifact_paths.get(artifact_name)
    if not isinstance(raw_path, str):
        return None
    return _resolve(repo_root, raw_path)


def _sample_id_set(records: Sequence[Mapping[str, Any]], *, member: bool) -> set[str]:
    return {
        str(record.get("sample_id"))
        for record in records
        if record.get("is_member") is member
    }


def _duplicates(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return sorted(duplicates)


def audit_training_run(
    manifest_path: str | Path,
    *,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    manifest_file = _resolve(root, manifest_path)
    manifest = read_json_object(manifest_file)
    manifest_verification = verify_run_manifest(manifest_file)
    samples_path = _artifact_path(
        repo_root=root,
        manifest=manifest,
        artifact_name="samples",
    )
    matched_pairs_path = _artifact_path(
        repo_root=root,
        manifest=manifest,
        artifact_name="matched_pairs",
    )
    train_metadata_path = _artifact_path(
        repo_root=root,
        manifest=manifest,
        artifact_name="train_metadata",
    )
    samples = read_jsonl(samples_path) if samples_path and samples_path.is_file() else []
    matched_pairs = (
        read_jsonl(matched_pairs_path)
        if matched_pairs_path and matched_pairs_path.is_file()
        else []
    )
    train_metadata = (
        read_json_object(train_metadata_path)
        if train_metadata_path and train_metadata_path.is_file()
        else {}
    )
    sample_ids = [str(record.get("sample_id")) for record in samples]
    duplicate_sample_ids = _duplicates(sample_ids)
    member_ids = _sample_id_set(samples, member=True)
    non_member_ids = _sample_id_set(samples, member=False)
    train_ids = {
        str(sample_id)
        for sample_id in train_metadata.get("train_sample_ids", [])
        if sample_id is not None
    }
    leaked_non_member_ids = sorted(train_ids & non_member_ids)
    unexpected_train_ids = sorted(train_ids - member_ids)
    missing_train_member_ids = sorted(member_ids - train_ids)
    invalid_sample_splits = sorted(
        str(record.get("sample_id"))
        for record in samples
        if (
            record.get("is_member") is True
            and record.get("split") != "train"
        )
        or (
            record.get("is_member") is False
            and record.get("split") != "non_member"
        )
    )
    bad_non_member_links = sorted(
        str(record.get("sample_id"))
        for record in samples
        if record.get("is_member") is False
        and str(record.get("matched_member_id")) not in member_ids
    )
    matched_member_ids = [
        str(record.get("member_sample_id")) for record in matched_pairs
    ]
    matched_non_member_ids = [
        str(record.get("non_member_sample_id")) for record in matched_pairs
    ]
    bad_matched_members = sorted(
        sample_id for sample_id in set(matched_member_ids) if sample_id not in member_ids
    )
    bad_matched_non_members = sorted(
        sample_id
        for sample_id in set(matched_non_member_ids)
        if sample_id not in non_member_ids
    )
    training_config = train_metadata.get("training_config", {})
    max_train_samples = (
        training_config.get("max_train_samples")
        if isinstance(training_config, Mapping)
        else None
    )
    full_member_coverage_required = max_train_samples is None
    full_member_coverage_passed = (
        not full_member_coverage_required or train_ids == member_ids
    )
    counts = manifest.get("counts", {})
    count_mismatches: list[str] = []
    if isinstance(counts, Mapping):
        expected_members = counts.get("members")
        expected_non_members = counts.get("non_members")
        if expected_members is not None and expected_members != len(member_ids):
            count_mismatches.append("members")
        if expected_non_members is not None and expected_non_members != len(non_member_ids):
            count_mismatches.append("non_members")
    checks = {
        "manifest_valid": manifest_verification.get("valid") is True,
        "git_clean": (
            manifest.get("execution", {}).get("git", {}).get("dirty") is False
            if isinstance(manifest.get("execution"), Mapping)
            and isinstance(manifest.get("execution", {}).get("git"), Mapping)
            else False
        ),
        "samples_available": bool(samples),
        "train_metadata_available": bool(train_metadata),
        "matched_pairs_available": bool(matched_pairs),
        "sample_ids_unique": not duplicate_sample_ids,
        "sample_splits_valid": not invalid_sample_splits,
        "train_ids_subset_of_members": train_ids <= member_ids,
        "no_non_member_train_ids": not leaked_non_member_ids,
        "full_member_coverage": full_member_coverage_passed,
        "non_members_link_to_members": not bad_non_member_links,
        "matched_pairs_reference_partitions": (
            not bad_matched_members and not bad_matched_non_members
        ),
        "matched_pair_count_matches_non_members": (
            len(matched_pairs) == len(non_member_ids)
        ),
        "manifest_counts_match_samples": not count_mismatches,
    }
    passed = all(checks.values())
    return {
        "run_id": manifest.get("run_id"),
        "manifest_path": _portable_path(manifest_file),
        "manifest_verification": manifest_verification,
        "passed": passed,
        "checks": checks,
        "counts": {
            "member_count": len(member_ids),
            "non_member_count": len(non_member_ids),
            "train_sample_count": len(train_ids),
            "matched_pair_count": len(matched_pairs),
        },
        "diagnostics": {
            "duplicate_sample_ids": duplicate_sample_ids,
            "invalid_sample_splits": invalid_sample_splits,
            "leaked_non_member_ids": leaked_non_member_ids,
            "unexpected_train_ids": unexpected_train_ids,
            "missing_train_member_ids": missing_train_member_ids,
            "bad_non_member_links": bad_non_member_links,
            "bad_matched_members": bad_matched_members,
            "bad_matched_non_members": bad_matched_non_members,
            "count_mismatches": count_mismatches,
            "full_member_coverage_required": full_member_coverage_required,
        },
    }


def build_privacy_training_audit(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
    manifest_paths: Sequence[str | Path] | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    paths = (
        [str(path) for path in manifest_paths]
        if manifest_paths is not None
        else _read_privacy_manifest_paths(repo_root=root, reports_dir=reports_dir)
    )
    run_audits = [
        audit_training_run(path, repo_root=root)
        for path in paths
    ]
    leaked = [
        leaked_id
        for run in run_audits
        for leaked_id in run.get("diagnostics", {}).get(
            "leaked_non_member_ids",
            [],
        )
    ]
    valid = bool(run_audits) and all(run.get("passed") is True for run in run_audits)
    return {
        "schema_version": PRIVACY_TRAINING_AUDIT_SCHEMA_VERSION,
        "generated_at": generated_at or _now_iso(),
        "valid": valid,
        "summary": {
            "run_count": len(run_audits),
            "passed_run_count": sum(run.get("passed") is True for run in run_audits),
            "failed_run_count": sum(run.get("passed") is not True for run in run_audits),
            "total_train_sample_count": sum(
                int(run.get("counts", {}).get("train_sample_count", 0))
                for run in run_audits
            ),
            "total_non_member_count": sum(
                int(run.get("counts", {}).get("non_member_count", 0))
                for run in run_audits
            ),
            "leaked_non_member_count": len(leaked),
            "leaked_non_member_ids": sorted(set(leaked)),
        },
        "runs": run_audits,
        "claim_boundary": [
            "audits recorded training sample IDs and matched-control metadata",
            "does not inspect checkpoint weights or prove absence of memorization",
            "synthetic Privacy runs only",
        ],
    }


def render_privacy_training_audit_markdown(report: Mapping[str, Any]) -> str:
    summary = report.get("summary", {})
    lines = [
        "# FairBench-Privacy Training Isolation Audit",
        "",
        f"- Generated at: `{report.get('generated_at')}`",
        f"- Schema: `{report.get('schema_version')}`",
        f"- Valid: `{report.get('valid')}`",
    ]
    if isinstance(summary, Mapping):
        lines.extend(
            [
                f"- Run count: `{summary.get('run_count')}`",
                f"- Failed run count: `{summary.get('failed_run_count')}`",
                (
                    "- Leaked matched non-member train IDs: "
                    f"`{summary.get('leaked_non_member_count')}`"
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## Runs",
            "",
            "| run | status | members | non-members | train ids | matched pairs |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for run in report.get("runs", []):
        if not isinstance(run, Mapping):
            continue
        counts = run.get("counts", {})
        if not isinstance(counts, Mapping):
            counts = {}
        lines.append(
            "| "
            + " | ".join(
                [
                    str(run.get("run_id")),
                    "pass" if run.get("passed") is True else "fail",
                    str(counts.get("member_count")),
                    str(counts.get("non_member_count")),
                    str(counts.get("train_sample_count")),
                    str(counts.get("matched_pair_count")),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Claim Boundary", ""])
    boundaries = report.get("claim_boundary", [])
    if isinstance(boundaries, list):
        lines.extend(f"- {boundary}" for boundary in boundaries)
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```powershell",
            (
                "python -m fairbench.modules.privacy.training_audit "
                "--repo-root . --reports-dir reports "
                "--output-dir reports/privacy-training-audit"
            ),
            (
                "python -m fairbench.modules.privacy.training_audit "
                "--verify reports/privacy-training-audit/privacy_training_audit.json"
            ),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def verify_privacy_training_audit_report(
    report_path: str | Path,
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
) -> dict[str, Any]:
    stored = read_json_object(report_path)
    fresh = build_privacy_training_audit(
        repo_root=repo_root,
        reports_dir=reports_dir,
    )
    errors: list[str] = []
    if stored.get("schema_version") != PRIVACY_TRAINING_AUDIT_SCHEMA_VERSION:
        errors.append(
            f"unsupported schema_version: {stored.get('schema_version')!r}"
        )
    if stored.get("valid") is not True:
        errors.append("stored report is not valid")
    if fresh.get("valid") is not True:
        errors.append("fresh training isolation audit failed")
    if stored.get("summary") != fresh.get("summary"):
        errors.append("stored summary differs from fresh audit")
    stored_runs = {
        str(run.get("run_id")): run.get("passed")
        for run in stored.get("runs", [])
        if isinstance(run, Mapping)
    }
    fresh_runs = {
        str(run.get("run_id")): run.get("passed")
        for run in fresh.get("runs", [])
        if isinstance(run, Mapping)
    }
    if stored_runs != fresh_runs:
        errors.append("stored run statuses differ from fresh audit")
    return {
        "valid": not errors,
        "report_path": str(report_path),
        "schema_version": stored.get("schema_version"),
        "run_count": fresh.get("summary", {}).get("run_count")
        if isinstance(fresh.get("summary"), Mapping)
        else None,
        "leaked_non_member_count": fresh.get("summary", {}).get(
            "leaked_non_member_count"
        )
        if isinstance(fresh.get("summary"), Mapping)
        else None,
        "errors": errors,
    }


def write_privacy_training_audit_artifacts(
    *,
    repo_root: str | Path = ".",
    reports_dir: str | Path = "reports",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    output_root = _resolve(root, output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    report = build_privacy_training_audit(
        repo_root=root,
        reports_dir=reports_dir,
    )
    json_path = output_root / DEFAULT_JSON_NAME
    markdown_path = output_root / DEFAULT_MARKDOWN_NAME
    write_json(json_path, report)
    markdown_path.write_text(
        render_privacy_training_audit_markdown(report),
        encoding="utf-8",
    )
    return {
        "json_path": str(json_path),
        "markdown_path": str(markdown_path),
        "valid": report["valid"],
        "summary": report["summary"],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit that paper-facing FairBench-Privacy training metadata "
            "excludes matched non-member controls."
        )
    )
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--verify")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify:
        result = verify_privacy_training_audit_report(
            args.verify,
            repo_root=args.repo_root,
            reports_dir=args.reports_dir,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["valid"] else 1
    result = write_privacy_training_audit_artifacts(
        repo_root=args.repo_root,
        reports_dir=args.reports_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
