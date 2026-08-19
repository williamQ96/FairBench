"""Summaries for matched non-member hardness experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

from fairbench.artifacts import read_json_object, read_jsonl, write_json
from fairbench.metrics.privacy import privacy_gap
from fairbench.mia.pairwise_attack import accuracy_saturation_label


def should_write_pair_hardness_summary(*, experiment_id: str, condition_name: str) -> bool:
    marker = f"{experiment_id} {condition_name}".casefold()
    return "hard_pairs" in marker or "pair_hardness" in marker


def saturation_label(pairwise_mia_accuracy: float | None) -> str:
    return accuracy_saturation_label(pairwise_mia_accuracy)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    middle = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return sorted_values[middle]
    return (sorted_values[middle - 1] + sorted_values[middle]) / 2.0


def _match_modes(pair_records: list[Mapping[str, object]]) -> list[str]:
    modes = {str(record.get("match_mode", "unknown")) for record in pair_records}
    return sorted(modes)


def _mode_pair_counts(pair_records: list[Mapping[str, object]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in pair_records:
        mode = str(record.get("match_mode", "unknown"))
        counts[mode] = counts.get(mode, 0) + 1
    return dict(sorted(counts.items()))


def _group_privacy_gap(groupwise_summary: list[Mapping[str, object]] | None) -> float | None:
    if not groupwise_summary:
        return None
    values = {
        str(record["group"]): float(record["pairwise_mia_accuracy"])
        for record in groupwise_summary
        if record.get("pairwise_mia_accuracy") is not None
    }
    return privacy_gap(values) if values else None


def _group_margin_gap(groupwise_summary: list[Mapping[str, object]] | None) -> float | None:
    if not groupwise_summary:
        return None
    values = {
        str(record["group"]): float(record["mean_margin"])
        for record in groupwise_summary
        if record.get("mean_margin") is not None
    }
    return privacy_gap(values) if values else None


def _derive_loss_values(
    loss_records: list[Mapping[str, object]] | None,
) -> tuple[float | None, float | None, float | None]:
    if not loss_records:
        return None, None, None
    member_losses = [
        float(record["loss"]) for record in loss_records if bool(record.get("is_member"))
    ]
    nonmember_losses = [
        float(record["loss"]) for record in loss_records if not bool(record.get("is_member"))
    ]
    mean_member = _mean(member_losses)
    mean_nonmember = _mean(nonmember_losses)
    gap = (
        mean_nonmember - mean_member
        if mean_member is not None and mean_nonmember is not None
        else None
    )
    return mean_member, mean_nonmember, gap


def _margin_values(
    mia_pair_records: list[Mapping[str, object]] | None,
) -> tuple[list[float], list[float], list[float]]:
    if not mia_pair_records:
        return [], [], []
    margins = [
        float(record.get("margin", record.get("loss_gap")))
        for record in mia_pair_records
        if record.get("margin", record.get("loss_gap")) is not None
    ]
    normalized = [
        float(record["normalized_margin"])
        for record in mia_pair_records
        if record.get("normalized_margin") is not None
    ]
    ratios = [
        float(record["loss_ratio"])
        for record in mia_pair_records
        if record.get("loss_ratio") is not None
    ]
    return margins, normalized, ratios


def _notes(*, match_modes: list[str], label: str, loss_gap: float | None) -> str:
    notes: list[str] = []
    if "hard" in match_modes:
        notes.append("hard matched controls used")
    else:
        notes.append("legacy/easy matched controls used")
    if label == "saturated_high":
        notes.append("pairwise MIA remains saturated")
    elif label == "weak_or_random":
        notes.append("pairwise MIA is weak/random under these controls")
    elif label == "informative":
        notes.append("pairwise MIA is not saturated")
    else:
        notes.append("pairwise MIA unavailable")
    if loss_gap is None:
        notes.append("loss gap unavailable")
    elif loss_gap <= 0.0:
        notes.append("member loss is not lower than matched non-member loss")
    else:
        notes.append("member loss is lower than matched non-member loss")
    return "; ".join(notes)


def build_pair_hardness_summary(
    *,
    experiment_id: str,
    condition_name: str,
    pair_records: list[Mapping[str, object]],
    loss_records: list[Mapping[str, object]] | None = None,
    mia_pair_records: list[Mapping[str, object]] | None = None,
    mia_summary: Mapping[str, object] | None = None,
    groupwise_summary: list[Mapping[str, object]] | None = None,
) -> dict[str, object]:
    pairwise_accuracy = (
        None
        if mia_summary is None or mia_summary.get("pairwise_mia_accuracy") is None
        else float(mia_summary["pairwise_mia_accuracy"])
    )
    mean_member_loss = (
        None
        if mia_summary is None or mia_summary.get("mean_member_loss") is None
        else float(mia_summary["mean_member_loss"])
    )
    mean_nonmember_loss = (
        None
        if mia_summary is None or mia_summary.get("mean_nonmember_loss") is None
        else float(mia_summary["mean_nonmember_loss"])
    )
    loss_gap = (
        None
        if mia_summary is None or mia_summary.get("loss_gap") is None
        else float(mia_summary["loss_gap"])
    )
    if mean_member_loss is None or mean_nonmember_loss is None or loss_gap is None:
        derived_member, derived_nonmember, derived_gap = _derive_loss_values(loss_records)
        mean_member_loss = mean_member_loss if mean_member_loss is not None else derived_member
        mean_nonmember_loss = (
            mean_nonmember_loss if mean_nonmember_loss is not None else derived_nonmember
        )
        loss_gap = loss_gap if loss_gap is not None else derived_gap
    match_modes = _match_modes(pair_records)
    label = saturation_label(pairwise_accuracy)
    margins, normalized_margins, ratios = _margin_values(mia_pair_records)
    mean_margin = (
        None
        if mia_summary is None or mia_summary.get("mean_margin") is None
        else float(mia_summary["mean_margin"])
    )
    median_margin = (
        None
        if mia_summary is None or mia_summary.get("median_margin") is None
        else float(mia_summary["median_margin"])
    )
    min_margin = (
        None
        if mia_summary is None or mia_summary.get("min_margin") is None
        else float(mia_summary["min_margin"])
    )
    max_margin = (
        None
        if mia_summary is None or mia_summary.get("max_margin") is None
        else float(mia_summary["max_margin"])
    )
    mean_normalized_margin = (
        None
        if mia_summary is None or mia_summary.get("mean_normalized_margin") is None
        else float(mia_summary["mean_normalized_margin"])
    )
    median_normalized_margin = (
        None
        if mia_summary is None or mia_summary.get("median_normalized_margin") is None
        else float(mia_summary["median_normalized_margin"])
    )
    mean_loss_ratio = (
        None
        if mia_summary is None or mia_summary.get("mean_loss_ratio") is None
        else float(mia_summary["mean_loss_ratio"])
    )
    if not margins and loss_gap is not None:
        margins = [loss_gap]
    return {
        "experiment_id": experiment_id,
        "condition_name": condition_name,
        "match_modes": match_modes,
        "match_mode": match_modes[0] if len(match_modes) == 1 else "mixed",
        "n_pairs": len(pair_records),
        "mode_pair_counts": _mode_pair_counts(pair_records),
        "pairwise_mia_accuracy": pairwise_accuracy,
        "mean_member_loss": mean_member_loss,
        "mean_nonmember_loss": mean_nonmember_loss,
        "loss_gap": loss_gap,
        "privacy_gap": _group_privacy_gap(groupwise_summary),
        "margin_privacy_gap": _group_margin_gap(groupwise_summary),
        "mean_margin": mean_margin if mean_margin is not None else _mean(margins),
        "median_margin": median_margin if median_margin is not None else _median(margins),
        "min_margin": min_margin if min_margin is not None else (min(margins) if margins else None),
        "max_margin": max_margin if max_margin is not None else (max(margins) if margins else None),
        "mean_normalized_margin": (
            mean_normalized_margin
            if mean_normalized_margin is not None
            else _mean(normalized_margins)
        ),
        "median_normalized_margin": (
            median_normalized_margin
            if median_normalized_margin is not None
            else _median(normalized_margins)
        ),
        "mean_loss_ratio": mean_loss_ratio if mean_loss_ratio is not None else _mean(ratios),
        "by_group_margins": (
            {} if mia_summary is None else dict(mia_summary.get("by_group_margins", {}))
        ),
        "by_condition_margins": (
            {} if mia_summary is None else dict(mia_summary.get("by_condition_margins", {}))
        ),
        "accuracy_saturation_label": label,
        "saturation_label": label,
        "notes": _notes(match_modes=match_modes, label=label, loss_gap=loss_gap),
    }


def _artifact_dir(run_dir: str | Path) -> Path:
    path = Path(run_dir)
    return path if path.name == "artifacts" else path / "artifacts"


def build_pair_hardness_summary_from_run_dir(run_dir: str | Path) -> dict[str, object]:
    artifact_dir = _artifact_dir(run_dir)
    existing = artifact_dir / "pair_hardness_summary.json"
    if existing.exists():
        cached = read_json_object(existing)
        if cached.get("mean_margin") is not None and cached.get("accuracy_saturation_label") is not None:
            return cached
    pair_records = read_jsonl(artifact_dir / "matched_pairs.jsonl")
    loss_records = read_jsonl(artifact_dir / "hf_loss_scores.jsonl")
    mia_pair_records = read_jsonl(artifact_dir / "mia_pairs.jsonl")
    mia_summary = read_json_object(artifact_dir / "mia_summary.json")
    groupwise_summary = read_jsonl(artifact_dir / "groupwise_summary.jsonl")
    experiment_config = read_json_object(artifact_dir / "experiment_config.json")
    dataset_config = experiment_config.get("dataset", {})
    condition_name = (
        str(dataset_config.get("condition_name"))
        if isinstance(dataset_config, Mapping) and dataset_config.get("condition_name") is not None
        else str(experiment_config.get("experiment_id", "unknown"))
    )
    return build_pair_hardness_summary(
        experiment_id=str(experiment_config.get("experiment_id", "unknown")),
        condition_name=condition_name,
        pair_records=pair_records,
        loss_records=loss_records,
        mia_pair_records=mia_pair_records,
        mia_summary=mia_summary,
        groupwise_summary=groupwise_summary,
    )


def build_pair_hardness_comparison(run_summaries: list[Mapping[str, object]]) -> dict[str, object]:
    rows = [dict(summary) for summary in run_summaries]
    easy = [
        row for row in rows if str(row.get("match_mode")) == "easy"
    ]
    hard = [
        row for row in rows if str(row.get("match_mode")) == "hard"
    ]
    easy_acc = _mean(
        [
            float(row["pairwise_mia_accuracy"])
            for row in easy
            if row.get("pairwise_mia_accuracy") is not None
        ]
    )
    hard_acc = _mean(
        [
            float(row["pairwise_mia_accuracy"])
            for row in hard
            if row.get("pairwise_mia_accuracy") is not None
        ]
    )
    notes: list[str] = []
    if easy_acc is not None and hard_acc is not None:
        if hard_acc < easy_acc:
            notes.append("hard controls reduced pairwise MIA accuracy")
        elif hard_acc == easy_acc:
            notes.append("hard controls did not change pairwise MIA accuracy")
        else:
            notes.append("hard controls increased pairwise MIA accuracy in this run")
    if any(row.get("saturation_label") == "saturated_high" for row in rows):
        notes.append("one or more runs remain saturated")
    easy_margin = _mean(
        [float(row["mean_margin"]) for row in easy if row.get("mean_margin") is not None]
    )
    hard_margin = _mean(
        [float(row["mean_margin"]) for row in hard if row.get("mean_margin") is not None]
    )
    easy_normalized = _mean(
        [
            float(row["mean_normalized_margin"])
            for row in easy
            if row.get("mean_normalized_margin") is not None
        ]
    )
    hard_normalized = _mean(
        [
            float(row["mean_normalized_margin"])
            for row in hard
            if row.get("mean_normalized_margin") is not None
        ]
    )
    easy_ratio = _mean(
        [float(row["mean_loss_ratio"]) for row in easy if row.get("mean_loss_ratio") is not None]
    )
    hard_ratio = _mean(
        [float(row["mean_loss_ratio"]) for row in hard if row.get("mean_loss_ratio") is not None]
    )
    if easy_margin is not None and hard_margin is not None:
        if hard_margin < easy_margin:
            notes.append("hard controls reduced continuous margin")
        elif hard_margin == easy_margin:
            notes.append("hard controls did not change continuous margin")
        else:
            notes.append("hard controls increased continuous margin in this run")
    return {
        "run_count": len(rows),
        "runs": rows,
        "easy_mean_pairwise_mia_accuracy": easy_acc,
        "hard_mean_pairwise_mia_accuracy": hard_acc,
        "hard_minus_easy_pairwise_mia_accuracy": (
            hard_acc - easy_acc if hard_acc is not None and easy_acc is not None else None
        ),
        "easy_mean_margin": easy_margin,
        "hard_mean_margin": hard_margin,
        "hard_minus_easy_mean_margin": (
            hard_margin - easy_margin if hard_margin is not None and easy_margin is not None else None
        ),
        "easy_mean_normalized_margin": easy_normalized,
        "hard_mean_normalized_margin": hard_normalized,
        "hard_minus_easy_mean_normalized_margin": (
            hard_normalized - easy_normalized
            if hard_normalized is not None and easy_normalized is not None
            else None
        ),
        "easy_mean_loss_ratio": easy_ratio,
        "hard_mean_loss_ratio": hard_ratio,
        "hard_minus_easy_mean_loss_ratio": (
            hard_ratio - easy_ratio if hard_ratio is not None and easy_ratio is not None else None
        ),
        "recommendation_notes": "; ".join(notes) if notes else "no comparison available",
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare FairBench pair-hardness run artifacts.")
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        required=True,
        help="Run directories or artifact directories to compare.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path for the pair-hardness comparison JSON artifact.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summaries = [build_pair_hardness_summary_from_run_dir(path) for path in args.run_dirs]
    comparison = build_pair_hardness_comparison(summaries)
    write_json(args.output, comparison)
    print(json.dumps(comparison, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
