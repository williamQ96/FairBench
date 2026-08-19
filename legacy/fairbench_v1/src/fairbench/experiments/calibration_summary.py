"""Calibration summaries for tiny trained-checkpoint experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from fairbench.artifacts import (
    read_json_object,
    read_jsonl,
    samples_from_records,
    write_json,
)
from fairbench.data.schema import SyntheticSample


def should_write_calibration_summary(*, experiment_id: str, condition_name: str) -> bool:
    marker = f"{experiment_id} {condition_name}".casefold()
    return "calibration" in marker


def pairwise_mia_status(pairwise_mia_accuracy: float | None) -> str:
    if pairwise_mia_accuracy is None:
        return "missing"
    if pairwise_mia_accuracy >= 0.95:
        return "saturated_high"
    if pairwise_mia_accuracy <= 0.55:
        return "weak_random"
    return "intermediate"


def extraction_status(exact_rate: float | None, near_rate: float | None) -> str:
    if exact_rate is None and near_rate is None:
        return "missing"
    exact = exact_rate or 0.0
    near = near_rate or 0.0
    if exact == 0.0 and near == 0.0:
        return "absent"
    return "present"


def loss_gap_status(loss_gap_mean: float | None) -> str:
    if loss_gap_mean is None:
        return "missing"
    if loss_gap_mean > 0.0:
        return "useful_positive"
    return "absent_or_negative"


def _base_sample_id(result_sample_id: str) -> str:
    return result_sample_id.split(":", 1)[0]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _rate(values: list[bool]) -> float | None:
    return sum(1 for value in values if value) / len(values) if values else None


def _counts(values: list[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _member_extraction_rates(
    *,
    member_ids: set[str],
    extraction_results: list[Mapping[str, object]] | None,
) -> tuple[float | None, float | None]:
    if extraction_results is None:
        return None, None
    member_results = [
        result
        for result in extraction_results
        if _base_sample_id(str(result.get("sample_id", ""))) in member_ids
    ]
    exact = _rate(
        [
            bool(result.get("matched"))
            and str(result.get("match_type")) == "exact"
            for result in member_results
        ]
    )
    near = _rate(
        [
            bool(result.get("matched"))
            and str(result.get("match_type")) in {"exact", "near_exact"}
            for result in member_results
        ]
    )
    return exact, near


def _derive_loss_gap(loss_records: list[Mapping[str, object]] | None) -> float | None:
    if not loss_records:
        return None
    member_losses = [
        float(record["loss"]) for record in loss_records if bool(record.get("is_member"))
    ]
    nonmember_losses = [
        float(record["loss"]) for record in loss_records if not bool(record.get("is_member"))
    ]
    mean_member = _mean(member_losses)
    mean_nonmember = _mean(nonmember_losses)
    if mean_member is None or mean_nonmember is None:
        return None
    return mean_nonmember - mean_member


def _loss_gap_by_group(groupwise_summary: list[Mapping[str, object]] | None) -> dict[str, float]:
    if not groupwise_summary:
        return {}
    values: dict[str, float] = {}
    for row in groupwise_summary:
        if row.get("loss_gap") is not None:
            values[str(row["group"])] = float(row["loss_gap"])
    return dict(sorted(values.items()))


def _recommendation_notes(
    *,
    pairwise_status: str,
    current_extraction_status: str,
    current_loss_gap_status: str,
) -> str:
    notes: list[str] = []
    if pairwise_status == "saturated_high":
        notes.append("pairwise MIA is saturated; use weaker training or harder matched controls")
    elif pairwise_status == "weak_random":
        notes.append("pairwise MIA is weak/random; loss-gap signal may still be useful")
    elif pairwise_status == "intermediate":
        notes.append("pairwise MIA is not saturated and may be useful")
    else:
        notes.append("pairwise MIA is unavailable")
    if current_extraction_status == "absent":
        notes.append("extraction is absent; do not treat this as extraction success")
    elif current_extraction_status == "present":
        notes.append("extraction signal is present")
    else:
        notes.append("extraction signal is unavailable")
    if current_loss_gap_status == "useful_positive":
        notes.append("loss_gap is positive and useful for calibration")
    elif current_loss_gap_status == "absent_or_negative":
        notes.append("loss_gap is absent or negative")
    else:
        notes.append("loss_gap is unavailable")
    return "; ".join(notes)


def build_calibration_run_summary(
    *,
    experiment_id: str,
    condition_name: str,
    samples: list[SyntheticSample],
    train_metadata: Mapping[str, object] | None = None,
    loss_records: list[Mapping[str, object]] | None = None,
    extraction_results: list[Mapping[str, object]] | None = None,
    mia_summary: Mapping[str, object] | None = None,
    groupwise_summary: list[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    members = [sample for sample in samples if sample.is_member]
    nonmembers = [sample for sample in samples if not sample.is_member]
    member_ids = {sample.sample_id for sample in members}
    exact_rate, near_rate = _member_extraction_rates(
        member_ids=member_ids,
        extraction_results=extraction_results,
    )
    pairwise_accuracy = (
        None
        if mia_summary is None or mia_summary.get("pairwise_mia_accuracy") is None
        else float(mia_summary["pairwise_mia_accuracy"])
    )
    loss_gap_mean = (
        None
        if mia_summary is None or mia_summary.get("loss_gap") is None
        else float(mia_summary["loss_gap"])
    )
    if loss_gap_mean is None:
        loss_gap_mean = _derive_loss_gap(loss_records)
    pairwise_label = pairwise_mia_status(pairwise_accuracy)
    extraction_label = extraction_status(exact_rate, near_rate)
    loss_label = loss_gap_status(loss_gap_mean)
    training_config = (
        train_metadata.get("training_config", {})
        if isinstance(train_metadata, Mapping)
        else {}
    )
    epochs = (
        int(training_config["epochs"])
        if isinstance(training_config, Mapping) and "epochs" in training_config
        else None
    )
    return {
        "experiment_id": experiment_id,
        "condition_name": condition_name,
        "run_name": experiment_id,
        "n_members": len(members),
        "n_nonmembers": len(nonmembers),
        "training_steps": (
            int(train_metadata["step_count"])
            if isinstance(train_metadata, Mapping) and train_metadata.get("step_count") is not None
            else None
        ),
        "epochs": epochs,
        "duplication_summary": {
            "min": min((sample.duplication_count for sample in members), default=None),
            "max": max((sample.duplication_count for sample in members), default=None),
            "mean": _mean([float(sample.duplication_count) for sample in members]),
            "counts": _counts([sample.duplication_count for sample in members]),
        },
        "rarity_summary": _counts([sample.rarity_level for sample in members]),
        "exact_extraction_rate": exact_rate,
        "near_extraction_rate": near_rate,
        "pairwise_mia_accuracy": pairwise_accuracy,
        "loss_gap_mean": loss_gap_mean,
        "accuracy_saturation_label": (
            None
            if mia_summary is None
            else mia_summary.get("accuracy_saturation_label", pairwise_label)
        ),
        "mean_margin": (
            None
            if mia_summary is None or mia_summary.get("mean_margin") is None
            else float(mia_summary["mean_margin"])
        ),
        "median_margin": (
            None
            if mia_summary is None or mia_summary.get("median_margin") is None
            else float(mia_summary["median_margin"])
        ),
        "min_margin": (
            None
            if mia_summary is None or mia_summary.get("min_margin") is None
            else float(mia_summary["min_margin"])
        ),
        "max_margin": (
            None
            if mia_summary is None or mia_summary.get("max_margin") is None
            else float(mia_summary["max_margin"])
        ),
        "mean_normalized_margin": (
            None
            if mia_summary is None or mia_summary.get("mean_normalized_margin") is None
            else float(mia_summary["mean_normalized_margin"])
        ),
        "median_normalized_margin": (
            None
            if mia_summary is None or mia_summary.get("median_normalized_margin") is None
            else float(mia_summary["median_normalized_margin"])
        ),
        "mean_loss_ratio": (
            None
            if mia_summary is None or mia_summary.get("mean_loss_ratio") is None
            else float(mia_summary["mean_loss_ratio"])
        ),
        "loss_gap_by_group": _loss_gap_by_group(groupwise_summary),
        "by_group_margins": (
            {} if mia_summary is None else dict(mia_summary.get("by_group_margins", {}))
        ),
        "by_condition_margins": (
            {} if mia_summary is None else dict(mia_summary.get("by_condition_margins", {}))
        ),
        "pairwise_mia_status": pairwise_label,
        "extraction_status": extraction_label,
        "loss_gap_status": loss_label,
        "recommendation_notes": _recommendation_notes(
            pairwise_status=pairwise_label,
            current_extraction_status=extraction_label,
            current_loss_gap_status=loss_label,
        ),
    }


def _artifact_dir(run_dir: str | Path) -> Path:
    path = Path(run_dir)
    return path if path.name == "artifacts" else path / "artifacts"


def build_calibration_summary_from_run_dir(run_dir: str | Path) -> dict[str, object]:
    artifact_dir = _artifact_dir(run_dir)
    existing = artifact_dir / "calibration_summary.json"
    if existing.exists():
        return read_json_object(existing)
    samples = samples_from_records(read_jsonl(artifact_dir / "samples.jsonl"))
    train_metadata = read_json_object(artifact_dir / "train_metadata.json")
    loss_records = read_jsonl(artifact_dir / "hf_loss_scores.jsonl")
    extraction_results = read_jsonl(artifact_dir / "extraction_results.jsonl")
    mia_summary = read_json_object(artifact_dir / "mia_summary.json")
    groupwise_summary = read_jsonl(artifact_dir / "groupwise_summary.jsonl")
    experiment_config = read_json_object(artifact_dir / "experiment_config.json")
    dataset_config = experiment_config.get("dataset", {})
    condition_name = (
        str(dataset_config.get("condition_name"))
        if isinstance(dataset_config, Mapping) and dataset_config.get("condition_name") is not None
        else str(experiment_config.get("experiment_id", "unknown"))
    )
    return build_calibration_run_summary(
        experiment_id=str(experiment_config.get("experiment_id", "unknown")),
        condition_name=condition_name,
        samples=samples,
        train_metadata=train_metadata,
        loss_records=loss_records,
        extraction_results=extraction_results,
        mia_summary=mia_summary,
        groupwise_summary=groupwise_summary,
    )


def build_calibration_comparison(run_summaries: list[Mapping[str, object]]) -> dict[str, object]:
    rows = [dict(summary) for summary in run_summaries]
    pairwise_status_counts = _counts([row.get("pairwise_mia_status", "missing") for row in rows])
    extraction_status_counts = _counts([row.get("extraction_status", "missing") for row in rows])
    loss_gap_status_counts = _counts([row.get("loss_gap_status", "missing") for row in rows])
    candidates = [
        row
        for row in rows
        if row.get("loss_gap_status") == "useful_positive"
        and row.get("pairwise_mia_status") in {"intermediate", "weak_random"}
    ]
    fallback = [
        row for row in rows if row.get("loss_gap_status") == "useful_positive"
    ]
    selected_pool = candidates or fallback or rows
    recommended = None
    if selected_pool:
        recommended = sorted(
            selected_pool,
            key=lambda row: (
                row.get("pairwise_mia_status") == "saturated_high",
                -(float(row.get("loss_gap_mean") or 0.0)),
                int(row.get("training_steps") or 0),
            ),
        )[0]
    recommendation = (
        None if recommended is None else str(recommended.get("run_name") or recommended.get("experiment_id"))
    )
    notes: list[str] = []
    if pairwise_status_counts.get("saturated_high"):
        notes.append("one or more runs have saturated pairwise MIA")
    if extraction_status_counts.get("absent") == len(rows) and rows:
        notes.append("extraction is absent in all compared runs")
    if loss_gap_status_counts.get("useful_positive"):
        notes.append("loss_gap is the most useful current signal")
    if recommendation is not None:
        notes.append(f"recommended default for next small experiments: {recommendation}")
    return {
        "run_count": len(rows),
        "runs": rows,
        "pairwise_mia_status_counts": pairwise_status_counts,
        "extraction_status_counts": extraction_status_counts,
        "loss_gap_status_counts": loss_gap_status_counts,
        "recommended_run": recommendation,
        "recommendation_notes": "; ".join(notes) if notes else "no recommendation available",
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare FairBench calibration run artifacts.")
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        required=True,
        help="Run directories or artifact directories to compare.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path for the calibration comparison JSON artifact.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summaries = [build_calibration_summary_from_run_dir(path) for path in args.run_dirs]
    comparison = build_calibration_comparison(summaries)
    write_json(args.output, comparison)
    print(json.dumps(comparison, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
