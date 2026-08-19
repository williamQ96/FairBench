"""Paired comparison of an untreated pilot and a dose-controlled mitigation arm.

The independent unit is a model-training run. Item-level observations are first
aggregated within a run; inference is then performed over paired run contrasts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from stratummia.analysis import cluster_bootstrap_interval, student_t_interval
from stratummia.run_attacks import verify_attack_bundle
from stratummia.run_model import verify_model_run
from stratummia.schema import StudySpec, load_study_spec


MITIGATION_COMPARISON_SCHEMA_VERSION = "stratummia.mitigation_comparison.v2"
MITIGATION_COMPARISON_MANIFEST_VERSION = "stratummia.mitigation_comparison_manifest.v2"


class MitigationAnalysisError(RuntimeError):
    """Raised when two pilot arms cannot support a paired comparison."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _exact_sign_flip_p_value(values: tuple[float, ...]) -> float:
    """Two-sided exact paired randomization p-value for at most 20 pairs."""

    if not values:
        raise MitigationAnalysisError("a paired test needs at least one contrast")
    if len(values) > 20:
        raise MitigationAnalysisError("exact sign-flip enumeration is capped at 20 pairs")
    observed = abs(statistics.fmean(values))
    exceedances = 0
    total = 1 << len(values)
    for mask in range(total):
        permuted = statistics.fmean(
            value if mask & (1 << index) else -value
            for index, value in enumerate(values)
        )
        if abs(permuted) >= observed - 1e-15:
            exceedances += 1
    return exceedances / total


def paired_summary(
    baseline: Iterable[float],
    mitigation: Iterable[float],
    *,
    seed: int,
    resamples: int = 10_000,
) -> dict[str, object]:
    left = tuple(float(value) for value in baseline)
    right = tuple(float(value) for value in mitigation)
    if len(left) != len(right) or len(left) < 2:
        raise MitigationAnalysisError("paired arms need the same number of at least two runs")
    differences = tuple(b - a for a, b in zip(left, right))
    return {
        "baseline_mean": statistics.fmean(left),
        "mitigation_mean": statistics.fmean(right),
        "paired_difference_mitigation_minus_baseline": statistics.fmean(differences),
        "paired_difference_standard_error": statistics.stdev(differences) / math.sqrt(len(differences)),
        "paired_difference_student_t_confidence_interval": list(
            student_t_interval(differences)
        ),
        "paired_difference_percentile_bootstrap_interval_descriptive": list(
            cluster_bootstrap_interval(differences, resamples=resamples, seed=seed)
        ),
        "exact_two_sided_sign_flip_p_value": _exact_sign_flip_p_value(differences),
        "effective_sample_size_paired_runs": len(differences),
        "positive_paired_difference_count": sum(value > 0.0 for value in differences),
        "run_values": [
            {
                "assignment_replicate": index,
                "baseline": left[index],
                "mitigation": right[index],
                "paired_difference": differences[index],
            }
            for index in range(len(differences))
        ],
    }


def _run_attack_summaries(
    study: StudySpec, rows: list[dict[str, object]]
) -> dict[str, dict[str, list[float]]]:
    cells = {cell.cell_id: cell for cell in study.treatment_cells}
    grouped: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["attack_name"]), int(row["assignment_replicate"]))].append(row)
    attacks = sorted({key[0] for key in grouped})
    result: dict[str, dict[str, list[float]]] = {}
    for attack in attacks:
        overall: list[float] = []
        duplication: list[float] = []
        for replicate in range(study.assignment_replicates):
            run = grouped.get((attack, replicate), [])
            if not run:
                raise MitigationAnalysisError(f"missing {attack} rows for run {replicate}")
            low = [
                float(row["gap"])
                for row in run
                if cells[str(row["treatment_cell_id"])].duplication_count == 1
            ]
            high = [
                float(row["gap"])
                for row in run
                if cells[str(row["treatment_cell_id"])].duplication_count == 8
            ]
            if not low or not high:
                raise MitigationAnalysisError("a run is missing a duplication level")
            overall.append(statistics.fmean(float(row["gap"]) for row in run))
            duplication.append(statistics.fmean(high) - statistics.fmean(low))
        result[attack] = {"overall_pair_gap": overall, "duplication_effect": duplication}
    return result


def _nonmember_nll_by_run(root: Path, checkpoint: str, runs: int) -> list[float]:
    values: list[float] = []
    for replicate in range(runs):
        path = root / f"a_{replicate:04d}" / "scores" / checkpoint / "item_scores.jsonl"
        rows = _jsonl(path)
        nonmembers = [
            float(row["target_negative_log_likelihood"])
            for row in rows
            if not bool(row["is_member"])
        ]
        if not nonmembers:
            raise MitigationAnalysisError(f"no nonmembers in {path}")
        values.append(statistics.fmean(nonmembers))
    return values


def compare_mitigation(
    study: StudySpec,
    *,
    baseline_root: str | Path,
    mitigation_root: str | Path,
    output_dir: str | Path,
    checkpoints: Iterable[str],
    utility_checkpoint: str,
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 8201,
) -> dict[str, object]:
    baseline = Path(baseline_root).resolve()
    mitigation = Path(mitigation_root).resolve()
    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError(f"immutable mitigation comparison already exists: {destination}")

    source_files: list[dict[str, object]] = []
    dose_rows: list[dict[str, object]] = []
    for replicate in range(study.assignment_replicates):
        manifests = []
        for arm_name, root in (("baseline", baseline), ("mitigation", mitigation)):
            run_root = root / f"a_{replicate:04d}"
            verification = verify_model_run(run_root)
            if not verification["valid"]:
                raise MitigationAnalysisError(f"invalid {arm_name} model run: {run_root}")
            path = run_root / "run_manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifests.append(manifest)
            source_files.append({"path": str(path), "sha256": _sha256(path)})
        base_counts, mitigated_counts = manifests[0]["counts"], manifests[1]["counts"]
        dose_rows.append(
            {
                "assignment_replicate": replicate,
                "baseline_effective_training_records": base_counts["effective_training_records"],
                "mitigation_effective_training_records": mitigated_counts["effective_training_records"],
                "baseline_optimizer_steps": base_counts["optimizer_steps"],
                "mitigation_optimizer_steps": mitigated_counts["optimizer_steps"],
                "mitigation_decoy_training_records": mitigated_counts.get("decoy_training_records", 0),
            }
        )
    if any(
        row["baseline_effective_training_records"] != row["mitigation_effective_training_records"]
        or row["baseline_optimizer_steps"] != row["mitigation_optimizer_steps"]
        for row in dose_rows
    ):
        raise MitigationAnalysisError("record count or optimizer-step dose is not paired")

    comparisons: list[dict[str, object]] = []
    seed_offset = 0
    for checkpoint in checkpoints:
        arm_summaries = []
        for arm_name, root in (("baseline", baseline), ("mitigation", mitigation)):
            rows: list[dict[str, object]] = []
            for replicate in range(study.assignment_replicates):
                attack_root = root / f"attacks_a_{replicate:04d}_{checkpoint}"
                verification = verify_attack_bundle(attack_root)
                if not verification["valid"]:
                    raise MitigationAnalysisError(f"invalid {arm_name} attack bundle: {attack_root}")
                manifest_path = attack_root / "attack_manifest.json"
                source_files.append({"path": str(manifest_path), "sha256": _sha256(manifest_path)})
                rows.extend(_jsonl(attack_root / "pair_gaps.jsonl"))
            arm_summaries.append(_run_attack_summaries(study, rows))
        if set(arm_summaries[0]) != set(arm_summaries[1]):
            raise MitigationAnalysisError("attack ladders differ between arms")
        for attack in sorted(arm_summaries[0]):
            for estimand in ("overall_pair_gap", "duplication_effect"):
                comparisons.append(
                    {
                        "checkpoint_id": checkpoint,
                        "attack_name": attack,
                        "estimand": estimand,
                        **paired_summary(
                            arm_summaries[0][attack][estimand],
                            arm_summaries[1][attack][estimand],
                            seed=bootstrap_seed + seed_offset,
                            resamples=bootstrap_resamples,
                        ),
                    }
                )
                seed_offset += 1

    utility = paired_summary(
        _nonmember_nll_by_run(baseline, utility_checkpoint, study.assignment_replicates),
        _nonmember_nll_by_run(mitigation, utility_checkpoint, study.assignment_replicates),
        seed=bootstrap_seed + seed_offset,
        resamples=bootstrap_resamples,
    )
    result = {
        "schema_version": MITIGATION_COMPARISON_SCHEMA_VERSION,
        "study_id": study.study_id,
        "analysis_status": "exploratory_post_pilot_paired_comparison",
        "independent_paired_model_runs": study.assignment_replicates,
        "dose_control": {
            "record_count_and_optimizer_steps_exactly_matched": True,
            "serialized_token_dose_matched": False,
            "serialized_token_dose_note": "Decoys preserve character length, not tokenizer length; token-dose balance requires a separate audit.",
            "runs": dose_rows,
        },
        "attack_comparisons": comparisons,
        "utility_proxy": {
            "name": "mean_nonmember_target_negative_log_likelihood",
            "interpretation": "Higher values indicate worse held-out matched-target prediction; this is not a general-language utility benchmark.",
            "checkpoint_id": utility_checkpoint,
            **utility,
        },
        "claim_boundaries": [
            "All inference is over paired independent model-training runs, not item rows.",
            "Endpoints and the mitigation comparison were selected after pilot data and are exploratory.",
            "The decoy intervention isolates repeated evaluation-record exposure while matching record count and optimizer steps, but not necessarily token dose or semantic training distribution.",
            "Results from Pythia-14M do not establish architecture or scale generality.",
        ],
    }

    destination.mkdir(parents=True)
    result_path = destination / "mitigation_comparison.json"
    sources_path = destination / "sources.json"
    _write_json(result_path, result)
    _write_json(sources_path, source_files)
    manifest = {
        "schema_version": MITIGATION_COMPARISON_MANIFEST_VERSION,
        "study_id": study.study_id,
        "artifacts": {
            result_path.name: {"sha256": _sha256(result_path), "bytes": result_path.stat().st_size},
            sources_path.name: {"sha256": _sha256(sources_path), "bytes": sources_path.stat().st_size},
        },
    }
    _write_json(destination / "comparison_manifest.json", manifest)
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare paired StratumMIA pilot arms.")
    parser.add_argument("--study-spec", required=True)
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--mitigation-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--utility-checkpoint", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    manifest = compare_mitigation(
        load_study_spec(args.study_spec),
        baseline_root=args.baseline_root,
        mitigation_root=args.mitigation_root,
        output_dir=args.output_dir,
        checkpoints=args.checkpoint,
        utility_checkpoint=args.utility_checkpoint,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
