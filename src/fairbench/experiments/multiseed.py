"""Run and aggregate small multi-seed FairBench experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

from fairbench.analysis.bootstrap import bootstrap_ci, bootstrap_statistic_ci
from fairbench.analysis.permutation import high_vs_lower_gap, permutation_test_high_vs_lower
from fairbench.artifacts import ArtifactError, read_json_object, read_jsonl, write_json
from fairbench.experiments.run_trained_checkpoint import run_trained_checkpoint_experiment
from fairbench.models.hf_backend import HFBackendError


DEFAULT_CONFIG = Path("experiments/configs/groupwise_exposure_hard_pairs_seeded.json")
DEFAULT_OUTPUT_DIR = Path("experiments/runs/groupwise_exposure_hard_pairs_multiseed_v1")


def _read_config(path: str | Path) -> dict[str, object]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Config must be a JSON object: {path}")
    return value


def seed_list_from_config(path: str | Path) -> list[int]:
    raw = _read_config(path)
    seeds = raw.get("seed_list")
    if seeds is None:
        return [73, 74, 75]
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("seed_list must be a non-empty list of integers")
    return [int(seed) for seed in seeds]


def materialize_seeded_config(
    base_config_path: str | Path,
    *,
    seed: int,
    output_path: str | Path,
) -> Path:
    raw = _read_config(base_config_path)
    base_experiment_id = str(raw.get("experiment_id", "fairbench_experiment"))
    raw["experiment_id"] = f"{base_experiment_id}_seed_{seed}"
    raw["seed_list"] = [seed]
    if raw.get("problem_set_id") is not None:
        raw["problem_set_id"] = f"{raw['problem_set_id']}_seed_{seed}"
    dataset = raw.get("dataset")
    if isinstance(dataset, dict):
        dataset["seed"] = seed
    mock_generation = raw.get("mock_generation")
    if isinstance(mock_generation, dict):
        mock_generation["random_seed"] = seed
    hf_generation = raw.get("hf_generation")
    if isinstance(hf_generation, dict):
        hf_generation["random_seed"] = seed
    hf_loss = raw.get("hf_loss")
    if isinstance(hf_loss, dict):
        hf_loss["random_seed"] = seed
    fine_tuning = raw.get("fine_tuning")
    if isinstance(fine_tuning, dict):
        fine_tuning["seed"] = seed
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _artifact_dir(run_dir: str | Path) -> Path:
    path = Path(run_dir)
    return path if path.name == "artifacts" else path / "artifacts"


def _seed_from_run(artifact_dir: Path) -> int | None:
    config_path = artifact_dir / "experiment_config.json"
    if not config_path.exists():
        return None
    config = read_json_object(config_path)
    dataset = config.get("dataset", {})
    if isinstance(dataset, Mapping) and dataset.get("seed") is not None:
        return int(dataset["seed"])
    return None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _group_high_minus_lower(
    group_rows: list[Mapping[str, object]],
    *,
    metric_field: str,
) -> float | None:
    return high_vs_lower_gap(
        group_rows,
        metric_field=metric_field,
        exposure_field="exposure_condition",
    )


def _pair_records_with_exposure(artifact_dir: Path) -> list[dict[str, object]]:
    summary = read_json_object(artifact_dir / "groupwise_exposure_summary.json")
    exposure_by_group = {
        str(row["group"]): str(row["exposure_condition"])
        for row in summary.get("group_summaries", [])
        if isinstance(row, Mapping)
        and row.get("group") is not None
        and row.get("exposure_condition") is not None
    }
    records: list[dict[str, object]] = []
    for pair in read_jsonl(artifact_dir / "mia_pairs.jsonl"):
        group = str(pair.get("group"))
        exposure = exposure_by_group.get(group)
        if exposure is None:
            continue
        records.append(
            {
                "pair_id": pair.get("pair_id"),
                "group": group,
                "exposure_condition": exposure,
                "margin": pair.get("margin", pair.get("loss_gap")),
                "normalized_margin": pair.get("normalized_margin"),
                "loss_gap": pair.get("loss_gap"),
            }
        )
    return records


def _seed_summary(run_dir: str | Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    artifact_dir = _artifact_dir(run_dir)
    summary = read_json_object(artifact_dir / "groupwise_exposure_summary.json")
    group_rows = [
        dict(row)
        for row in summary.get("group_summaries", [])
        if isinstance(row, Mapping)
    ]
    exact_rates = [
        float(row["exact_extraction_rate"])
        for row in group_rows
        if row.get("exact_extraction_rate") is not None
    ]
    near_rates = [
        float(row["near_extraction_rate"])
        for row in group_rows
        if row.get("near_extraction_rate") is not None
    ]
    row = {
        "seed": _seed_from_run(artifact_dir),
        "run_dir": str(Path(run_dir)),
        "pairwise_mia_privacy_gap": summary.get("pairwise_mia_privacy_gap"),
        "margin_privacy_gap": summary.get("margin_privacy_gap"),
        "normalized_margin_privacy_gap": summary.get("normalized_margin_privacy_gap"),
        "loss_gap_privacy_gap": summary.get("loss_gap_privacy_gap"),
        "high_minus_lower_margin": summary.get("high_minus_lower_margin"),
        "high_minus_lower_normalized_margin": _group_high_minus_lower(
            group_rows,
            metric_field="mean_normalized_margin",
        ),
        "mean_exact_extraction_rate": _mean(exact_rates),
        "mean_near_extraction_rate": _mean(near_rates),
    }
    return row, _pair_records_with_exposure(artifact_dir)


def _float_values(rows: list[Mapping[str, object]], field: str) -> list[float]:
    return [
        float(row[field])
        for row in rows
        if row.get(field) is not None
    ]


def _gap_statistic(records: list[Mapping[str, object]], metric_field: str) -> float | None:
    return high_vs_lower_gap(
        records,
        metric_field=metric_field,
        exposure_field="exposure_condition",
    )


def aggregate_multiseed_run_dirs(
    run_dirs: list[str | Path],
    *,
    confidence_level: float = 0.95,
    n_bootstrap: int = 1000,
    n_permutations: int = 1000,
    random_seed: int = 0,
) -> dict[str, object]:
    seed_rows: list[dict[str, object]] = []
    pair_records: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []
    for run_dir in run_dirs:
        try:
            seed_row, pairs = _seed_summary(run_dir)
        except (ArtifactError, FileNotFoundError, OSError, ValueError) as exc:
            skipped.append({"run_dir": str(run_dir), "reason": str(exc)})
            continue
        seed_rows.append(seed_row)
        pair_records.extend(pairs)
    seed_count = len({row.get("seed") for row in seed_rows if row.get("seed") is not None})
    if seed_count == 0:
        seed_count = len(seed_rows)
    metric_estimates = []
    for field in [
        "margin_privacy_gap",
        "normalized_margin_privacy_gap",
        "loss_gap_privacy_gap",
        "high_minus_lower_margin",
        "high_minus_lower_normalized_margin",
        "mean_exact_extraction_rate",
        "mean_near_extraction_rate",
    ]:
        values = _float_values(seed_rows, field)
        metric_estimates.append(
            bootstrap_ci(
                values,
                metric_name=field,
                confidence_level=confidence_level,
                n_bootstrap=n_bootstrap,
                random_seed=random_seed,
                seed_count=seed_count,
            ).to_dict()
        )
    for field in ["margin", "normalized_margin"]:
        metric_estimates.append(
            bootstrap_statistic_ci(
                pair_records,
                statistic=lambda records, metric_field=field: _gap_statistic(
                    records,
                    metric_field,
                ),
                metric_name=f"pair_level_high_minus_lower_{field}",
                confidence_level=confidence_level,
                n_bootstrap=n_bootstrap,
                random_seed=random_seed,
                seed_count=seed_count,
            ).to_dict()
        )
    permutation = permutation_test_high_vs_lower(
        pair_records,
        metric_field="normalized_margin",
        metric_name="pair_level_high_minus_lower_normalized_margin",
        n_permutations=n_permutations,
        random_seed=random_seed,
        alternative="greater",
    )
    metric_estimates.append(
        {
            "metric_name": permutation.metric_name,
            "estimate": permutation.estimate,
            "ci_low": None,
            "ci_high": None,
            "confidence_level": confidence_level,
            "n_bootstrap": 0,
            "n_records": permutation.n_records,
            "seed_count": seed_count,
            "permutation_p_value": permutation.permutation_p_value,
            "null_distribution_summary": permutation.null_distribution_summary,
            "notes": permutation.notes,
        }
    )
    extraction_absent = all(
        float(row.get("mean_exact_extraction_rate") or 0.0) == 0.0
        and float(row.get("mean_near_extraction_rate") or 0.0) == 0.0
        for row in seed_rows
    )
    return {
        "experiment_id": "groupwise_exposure_hard_pairs_multiseed_v1",
        "run_count": len(seed_rows),
        "seed_count": seed_count,
        "pair_record_count": len(pair_records),
        "confidence_level": confidence_level,
        "n_bootstrap": n_bootstrap,
        "n_permutations": n_permutations,
        "seed_summaries": seed_rows,
        "metric_estimates": metric_estimates,
        "permutation_test": permutation.to_dict(),
        "skipped_runs": skipped,
        "extraction_absent": extraction_absent,
        "notes": (
            "multi-seed aggregate over synthetic hard-pair groupwise exposure runs; "
            "confidence intervals are bootstrap estimates and permutation labels are synthetic exposure labels"
        ),
    }


def _discover_seed_run_dirs(output_dir: Path) -> list[Path]:
    return sorted(
        [
            path
            for path in output_dir.glob("seed_*")
            if (path / "artifacts" / "groupwise_exposure_summary.json").exists()
        ],
        key=lambda path: path.name,
    )


def run_multiseed_experiment(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    seeds: list[int] | None = None,
    device: str | None = None,
    model_name: str | None = None,
    n_bootstrap: int = 1000,
    n_permutations: int = 1000,
    aggregate_only: bool = False,
) -> dict[str, object]:
    output_path = Path(output_dir)
    selected_seeds = seeds if seeds is not None else seed_list_from_config(config_path)
    config_dir = output_path / "seeded_configs"
    run_dirs: list[Path] = []
    if aggregate_only:
        run_dirs = _discover_seed_run_dirs(output_path)
    else:
        for seed in selected_seeds:
            seed_config = materialize_seeded_config(
                config_path,
                seed=seed,
                output_path=config_dir / f"seed_{seed}.json",
            )
            run_dir = output_path / f"seed_{seed}"
            run_trained_checkpoint_experiment(
                seed_config,
                output_dir=run_dir,
                device=device,
                model_name=model_name,
            )
            run_dirs.append(run_dir)
    summary = aggregate_multiseed_run_dirs(
        run_dirs,
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
        random_seed=min(selected_seeds) if selected_seeds else 0,
    )
    output_path.mkdir(parents=True, exist_ok=True)
    summary_path = output_path / "multiseed_summary.json"
    write_json(summary_path, summary)
    return {
        "output_dir": str(output_path),
        "summary_path": str(summary_path),
        "run_dirs": [str(path) for path in run_dirs],
        "summary": summary,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run or aggregate small FairBench multi-seed experiments.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Base experiment config.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Multi-seed output directory.")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="Seed list override.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None, help="Device override.")
    parser.add_argument("--model-name", default=None, help="Base model override.")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Bootstrap resample count.")
    parser.add_argument("--n-permutations", type=int, default=1000, help="Permutation count.")
    parser.add_argument("--aggregate-only", action="store_true", help="Aggregate existing seed_* run dirs only.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run_multiseed_experiment(
            config_path=args.config,
            output_dir=args.output_dir,
            seeds=args.seeds,
            device=args.device,
            model_name=args.model_name,
            n_bootstrap=args.n_bootstrap,
            n_permutations=args.n_permutations,
            aggregate_only=args.aggregate_only,
        )
    except HFBackendError as exc:
        print(f"Multi-seed experiment skipped: {exc}")
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
