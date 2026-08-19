"""Reproduce simulation audits for interval coverage and randomization type-I error."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from stratummia.analysis import (
    ENDPOINT_SCHEMA_VERSION,
    EndpointRecord,
    cluster_bootstrap_interval,
    restricted_randomization_test,
)
from stratummia.builder import build_assignments
from stratummia.schema import StudySpec, load_study_spec


def run_statistical_calibration(
    study: StudySpec,
    *,
    bootstrap_simulations: int = 500,
    bootstrap_draws: int = 1_000,
    randomization_simulations: int = 100,
    randomization_draws: int = 199,
) -> dict[str, object]:
    true_effect = 0.3
    covered = 0
    for simulation in range(bootstrap_simulations):
        rng = random.Random(80_000 + simulation)
        contrasts = [
            true_effect + rng.gauss(0.0, 1.0)
            for _ in range(study.assignment_replicates)
        ]
        lower, upper = cluster_bootstrap_interval(
            contrasts,
            confidence_level=0.95,
            resamples=bootstrap_draws,
            seed=90_000 + simulation,
        )
        covered += lower <= true_effect <= upper

    assignments = build_assignments(study)
    rejections = 0
    for simulation in range(randomization_simulations):
        rng = random.Random(100_000 + simulation)
        endpoints = tuple(
            EndpointRecord(
                schema_version=ENDPOINT_SCHEMA_VERSION,
                study_id=study.study_id,
                model_run_id=f"run_{row.assignment_replicate:04d}",
                assignment_id=row.assignment_id,
                assignment_replicate=row.assignment_replicate,
                checkpoint_id="final",
                stratum_id=row.stratum_id,
                treatment_cell_id=row.treatment_cell_id,
                metric_name="null_metric",
                observation_id=f"obs_{row.assignment_replicate}_{row.stratum_id}",
                value=rng.gauss(0.0, 1.0),
            )
            for row in assignments
        )
        result = restricted_randomization_test(
            study,
            endpoints,
            factor_name="duplication_count",
            metric_name="null_metric",
            checkpoint_id="final",
            randomizations=randomization_draws,
            seed=110_000 + simulation,
        )
        rejections += result.p_value <= 0.05
    return {
        "schema_version": "stratummia.statistical_calibration.v1",
        "bootstrap_coverage": {
            "simulations": bootstrap_simulations,
            "bootstrap_draws_per_simulation": bootstrap_draws,
            "covered": covered,
            "coverage": covered / bootstrap_simulations,
        },
        "restricted_randomization_type_1": {
            "simulations": randomization_simulations,
            "randomization_draws_per_simulation": randomization_draws,
            "rejections": rejections,
            "rejection_rate": rejections / randomization_simulations,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce StratumMIA calibration audits.")
    parser.add_argument("--study-spec", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    result = run_statistical_calibration(load_study_spec(args.study_spec))
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
