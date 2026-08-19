"""Pilot-informed resampling power for paired model-run contrasts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

from stratummia.analysis import student_t_cdf, student_t_interval


POWER_SCHEMA_VERSION = "stratummia.empirical_power.v1"


class EmpiricalPowerError(ValueError):
    """Raised when pilot evidence cannot support the requested simulation."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _two_sided_t_p_value(values: list[float]) -> float:
    if len(values) < 2:
        raise EmpiricalPowerError("a t test needs at least two independent runs")
    standard_error = statistics.stdev(values) / math.sqrt(len(values))
    if standard_error == 0.0:
        return 0.0 if statistics.fmean(values) != 0.0 else 1.0
    statistic = abs(statistics.fmean(values) / standard_error)
    return 2.0 * (1.0 - student_t_cdf(statistic, len(values) - 1))


def simulate_empirical_power(
    pilot_differences: list[float],
    *,
    sample_sizes: list[int],
    target_effects: list[float],
    simulations: int = 10_000,
    alpha: float = 0.05,
    seed: int = 9301,
) -> dict[str, object]:
    if len(pilot_differences) < 8:
        raise EmpiricalPowerError("empirical power needs at least eight pilot run pairs")
    if simulations < 500:
        raise EmpiricalPowerError("empirical power needs at least 500 simulations")
    if any(size < 2 for size in sample_sizes):
        raise EmpiricalPowerError("sample sizes must be at least two")
    pilot_mean = statistics.fmean(pilot_differences)
    residuals = [value - pilot_mean for value in pilot_differences]
    rng = random.Random(seed)
    rows: list[dict[str, object]] = []
    for effect in target_effects:
        for sample_size in sample_sizes:
            rejected = 0
            covered = 0
            for _ in range(simulations):
                sample = [effect + rng.choice(residuals) for _ in range(sample_size)]
                rejected += _two_sided_t_p_value(sample) < alpha
                lower, upper = student_t_interval(sample, confidence_level=1.0 - alpha)
                covered += lower <= effect <= upper
            rows.append(
                {
                    "target_effect": effect,
                    "paired_run_count": sample_size,
                    "rejection_probability": rejected / simulations,
                    "student_t_interval_coverage": covered / simulations,
                }
            )
    return {
        "schema_version": POWER_SCHEMA_VERSION,
        "method": "centered_empirical_residual_resampling_with_two_sided_student_t_test",
        "pilot_run_count": len(pilot_differences),
        "pilot_mean": pilot_mean,
        "pilot_standard_deviation": statistics.stdev(pilot_differences),
        "simulations_per_cell": simulations,
        "alpha": alpha,
        "seed": seed,
        "rows": rows,
        "limitations": [
            "The empirical residual distribution contains only the pilot run pairs.",
            "Power applies to repeated runs of the same model/data construction, not generalization across model families or scales.",
            "A target effect must be justified scientifically; the observed pilot effect is not an unbiased planning effect after endpoint selection.",
        ],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run pilot-informed paired power simulations.")
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--attack", required=True)
    parser.add_argument("--estimand", required=True)
    parser.add_argument("--sample-size", action="append", type=int, required=True)
    parser.add_argument("--target-effect", action="append", type=float, required=True)
    parser.add_argument("--simulations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=9301)
    parser.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    source = Path(args.comparison).resolve()
    raw = json.loads(source.read_text(encoding="utf-8"))
    matches = [
        row
        for row in raw["attack_comparisons"]
        if row["checkpoint_id"] == args.checkpoint
        and row["attack_name"] == args.attack
        and row["estimand"] == args.estimand
    ]
    if len(matches) != 1:
        raise EmpiricalPowerError("comparison endpoint did not resolve uniquely")
    differences = [float(row["paired_difference"]) for row in matches[0]["run_values"]]
    result = simulate_empirical_power(
        differences,
        sample_sizes=args.sample_size,
        target_effects=args.target_effect,
        simulations=args.simulations,
        seed=args.seed,
    )
    result["source"] = {
        "path": str(source),
        "sha256": _sha256(source),
        "checkpoint_id": args.checkpoint,
        "attack_name": args.attack,
        "estimand": args.estimand,
    }
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"immutable power output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
