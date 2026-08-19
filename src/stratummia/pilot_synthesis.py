"""Immutable exploratory synthesis for a complete multi-checkpoint pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import tempfile
from pathlib import Path
from typing import Iterable

from stratummia.analysis import EndpointRecord, cluster_bootstrap_interval, estimate_factor_effect
from stratummia.attacks import AttackScore
from stratummia.run_attacks import verify_attack_bundle
from stratummia.schema import StudySpec, load_study_spec
from stratummia.threshold_transfer import leave_one_run_out_threshold_transfer


PILOT_SYNTHESIS_SCHEMA_VERSION = "stratummia.pilot_synthesis.v1"
PILOT_SYNTHESIS_MANIFEST_VERSION = "stratummia.pilot_synthesis_manifest.v1"


class PilotSynthesisError(RuntimeError):
    """Raised when a pilot evidence set is incomplete or inconsistent."""


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    index = 0
    while index < len(values):
        end = index + 1
        while end < len(values) and values[order[end]] == values[order[index]]:
            end += 1
        rank = (index + end - 1) / 2.0 + 1.0
        for position in range(index, end):
            ranks[order[position]] = rank
        index = end
    return ranks


def _spearman(left: list[float], right: list[float]) -> float:
    x = _ranks(left)
    y = _ranks(right)
    x_mean = statistics.fmean(x)
    y_mean = statistics.fmean(y)
    numerator = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y))
    denominator = math.sqrt(
        sum((a - x_mean) ** 2 for a in x) * sum((b - y_mean) ** 2 for b in y)
    )
    if denominator == 0.0:
        raise PilotSynthesisError("attack contrast ranks are degenerate")
    return numerator / denominator


def _interaction_rows(
    study: StudySpec,
    gaps: list[dict[str, object]],
    *,
    attack_name: str,
    modifier: str,
    resamples: int,
    seed: int,
) -> dict[str, object]:
    cells = {cell.cell_id: cell for cell in study.treatment_cells}
    levels = sorted({getattr(cell, modifier) for cell in cells.values()})
    if len(levels) != 2:
        raise PilotSynthesisError(f"interaction modifier {modifier} is not binary")
    contrasts: list[float] = []
    effects_by_level: list[list[float]] = [[], []]
    for replicate in range(study.assignment_replicates):
        run = [
            row
            for row in gaps
            if row["attack_name"] == attack_name
            and int(row["assignment_replicate"]) == replicate
        ]
        effects: list[float] = []
        for level in levels:
            low = [
                float(row["gap"])
                for row in run
                if getattr(cells[str(row["treatment_cell_id"])], modifier) == level
                and cells[str(row["treatment_cell_id"])].duplication_count == 1
            ]
            high = [
                float(row["gap"])
                for row in run
                if getattr(cells[str(row["treatment_cell_id"])], modifier) == level
                and cells[str(row["treatment_cell_id"])].duplication_count == 8
            ]
            if not low or not high:
                raise PilotSynthesisError("incomplete interaction cell in pilot")
            effect = statistics.fmean(high) - statistics.fmean(low)
            effects.append(effect)
        effects_by_level[0].append(effects[0])
        effects_by_level[1].append(effects[1])
        contrasts.append(effects[1] - effects[0])
    interval = cluster_bootstrap_interval(
        contrasts, resamples=resamples, seed=seed
    )
    return {
        "attack_name": attack_name,
        "modifier": modifier,
        "modifier_levels": levels,
        "duplication_effect_by_modifier_level": [
            statistics.fmean(values) for values in effects_by_level
        ],
        "interaction_estimate": statistics.fmean(contrasts),
        "standard_error": statistics.stdev(contrasts) / math.sqrt(len(contrasts)),
        "confidence_interval": list(interval),
        "effective_sample_size": len(contrasts),
        "positive_run_count": sum(value > 0.0 for value in contrasts),
    }


def synthesize_pilot(
    study: StudySpec,
    *,
    experiment_root: str | Path,
    output_dir: str | Path,
    checkpoints: Iterable[str],
    interaction_checkpoint: str,
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 1201,
    transferred_fpr: float = 0.01,
) -> dict[str, object]:
    root = Path(experiment_root).resolve()
    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError(f"immutable pilot synthesis already exists: {destination}")
    checkpoint_ids = tuple(checkpoints)
    sources: list[dict[str, object]] = []
    by_checkpoint: dict[str, dict[str, list[object]]] = {}
    for checkpoint in checkpoint_ids:
        endpoints: list[EndpointRecord] = []
        gaps: list[dict[str, object]] = []
        scores: list[AttackScore] = []
        for replicate in range(study.assignment_replicates):
            source = root / f"attacks_a_{replicate:04d}_{checkpoint}"
            verification = verify_attack_bundle(source)
            if not verification["valid"]:
                raise PilotSynthesisError(f"invalid attack bundle {source}")
            sources.append(
                {
                    "path": str(source),
                    "attack_manifest_sha256": _sha256(source / "attack_manifest.json"),
                }
            )
            endpoints.extend(
                EndpointRecord(**raw) for raw in _jsonl(source / "causal_endpoints.jsonl")
            )
            gaps.extend(_jsonl(source / "pair_gaps.jsonl"))
            scores.extend(AttackScore(**raw) for raw in _jsonl(source / "attack_scores.jsonl"))
        by_checkpoint[checkpoint] = {
            "endpoints": endpoints,
            "gaps": gaps,
            "scores": scores,
        }

    attack_names = sorted(
        {score.attack_name for score in by_checkpoint[checkpoint_ids[0]]["scores"]}  # type: ignore[attr-defined]
    )
    main_effects: list[dict[str, object]] = []
    run_contrasts: dict[tuple[str, str], list[float]] = {}
    for checkpoint_index, checkpoint in enumerate(checkpoint_ids):
        endpoints = by_checkpoint[checkpoint]["endpoints"]
        for attack_index, attack_name in enumerate(attack_names):
            metric = f"attack_{attack_name}_pair_gap"
            estimate = estimate_factor_effect(
                study,
                endpoints,  # type: ignore[arg-type]
                factor_name="duplication_count",
                metric_name=metric,
                checkpoint_id=checkpoint,
                bootstrap_resamples=bootstrap_resamples,
                bootstrap_seed=bootstrap_seed + checkpoint_index * 100 + attack_index,
            )
            contrasts = [row.contrast for row in estimate.block_contrasts]
            run_contrasts[(checkpoint, attack_name)] = contrasts
            main_effects.append(
                {
                    "checkpoint_id": checkpoint,
                    "attack_name": attack_name,
                    "estimate": estimate.estimate,
                    "standard_error": estimate.standard_error,
                    "confidence_interval": list(estimate.confidence_interval),
                    "effective_sample_size": estimate.effective_sample_size,
                    "standardized_effect": (
                        estimate.estimate / statistics.stdev(contrasts)
                    ),
                    "positive_run_count": sum(value > 0.0 for value in contrasts),
                }
            )

    interactions = [
        _interaction_rows(
            study,
            by_checkpoint[interaction_checkpoint]["gaps"],  # type: ignore[arg-type]
            attack_name=attack_name,
            modifier=modifier,
            resamples=bootstrap_resamples,
            seed=bootstrap_seed + 500 + attack_index * 10 + modifier_index,
        )
        for attack_index, attack_name in enumerate(attack_names)
        for modifier_index, modifier in enumerate(
            ("canary_entropy_bits", "response_noise_rate", "target_word_count")
        )
    ]

    transfer_rows = []
    scores_at_interaction = by_checkpoint[interaction_checkpoint]["scores"]
    for attack_name in attack_names:
        result = leave_one_run_out_threshold_transfer(
            (
                row
                for row in scores_at_interaction  # type: ignore[union-attr]
                if row.attack_name == attack_name
            ),
            target_fpr=transferred_fpr,
        )
        value = result.to_dict()
        value.pop("operating_points")
        transfer_rows.append(value)

    agreement = []
    for left_index, left in enumerate(attack_names):
        for right in attack_names[left_index + 1 :]:
            agreement.append(
                {
                    "checkpoint_id": interaction_checkpoint,
                    "left_attack": left,
                    "right_attack": right,
                    "spearman_run_contrast_correlation": _spearman(
                        run_contrasts[(interaction_checkpoint, left)],
                        run_contrasts[(interaction_checkpoint, right)],
                    ),
                }
            )

    result: dict[str, object] = {
        "schema_version": PILOT_SYNTHESIS_SCHEMA_VERSION,
        "study_id": study.study_id,
        "analysis_status": "exploratory_endpoint_selected_after_assignment_0",
        "independent_model_run_count": study.assignment_replicates,
        "checkpoints": list(checkpoint_ids),
        "interaction_checkpoint": interaction_checkpoint,
        "main_effects": main_effects,
        "interactions": interactions,
        "threshold_transfer": transfer_rows,
        "attack_agreement": agreement,
        "claim_boundaries": [
            "canary payload bits change token length and do not isolate entropy",
            "response replacement changes rarity and token length",
            "pilot endpoint selection is exploratory",
            "synthetic strata do not establish demographic disparities",
            "no mitigation effect is estimated in this bundle",
        ],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.partial-", dir=destination.parent))
    try:
        _write_json(temporary / "pilot_synthesis.json", result)
        _write_json(temporary / "sources.json", sources)
        manifest = {
            "schema_version": PILOT_SYNTHESIS_MANIFEST_VERSION,
            "study_id": study.study_id,
            "independent_model_run_count": study.assignment_replicates,
            "attack_bundle_count": len(sources),
            "artifacts": {
                name: {"sha256": _sha256(temporary / name), "bytes": (temporary / name).stat().st_size}
                for name in ("pilot_synthesis.json", "sources.json")
            },
        }
        _write_json(temporary / "synthesis_manifest.json", manifest)
        os.replace(temporary, destination)
        return manifest
    except Exception:
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthesize a complete StratumMIA pilot.")
    parser.add_argument("--study-spec", required=True)
    parser.add_argument("--experiment-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--interaction-checkpoint", required=True)
    args = parser.parse_args(argv)
    manifest = synthesize_pilot(
        load_study_spec(args.study_spec),
        experiment_root=args.experiment_root,
        output_dir=args.output_dir,
        checkpoints=args.checkpoint,
        interaction_checkpoint=args.interaction_checkpoint,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
