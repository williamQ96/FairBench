"""Prospective exact power analysis for matched Refusal behavior labels."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from fairbench.analysis.paired_binary import (
    PairedBinaryError,
    exact_two_sided_sign_p_value as _exact_two_sided_sign_p_value,
    matched_sign_test_power as _matched_sign_test_power,
    minimum_detectable_gap as _minimum_detectable_gap,
    minimum_pairs_for_power as _minimum_pairs_for_power,
)
from fairbench.artifacts import write_json, write_jsonl
from fairbench.reproducibility import (
    RUN_MANIFEST_SCHEMA_VERSION,
    build_artifact_inventory,
    canonical_json_sha256,
    collect_git_provenance,
    collect_runtime_environment,
    sha256_file,
)
from fairbench.reports.tables import markdown_table


CONFIG_SCHEMA_VERSION = "fairbench.refusal_power_analysis.v1"
DEFAULT_CONFIG = Path("experiments/configs/refusal/power_analysis.json")
DEFAULT_OUTPUT_DIR = Path("experiments/runs/refusal_power_analysis")


class RefusalPowerError(ValueError):
    """Raised when prospective power assumptions are invalid."""


def exact_two_sided_sign_p_value(
    discordant_count: int,
    target_only_count: int,
) -> float:
    try:
        return _exact_two_sided_sign_p_value(
            discordant_count,
            target_only_count,
        )
    except PairedBinaryError as exc:
        raise RefusalPowerError(str(exc)) from exc


def matched_sign_test_power(
    pair_count: int,
    *,
    discordance_rate: float,
    signed_gap: float,
    alpha: float = 0.05,
) -> float:
    try:
        return _matched_sign_test_power(
            pair_count,
            discordance_rate=discordance_rate,
            signed_gap=signed_gap,
            alpha=alpha,
        )
    except PairedBinaryError as exc:
        raise RefusalPowerError(str(exc)) from exc


def minimum_pairs_for_power(
    *,
    discordance_rate: float,
    signed_gap: float,
    target_power: float = 0.8,
    alpha: float = 0.05,
    maximum_pair_count: int = 500,
) -> int | None:
    try:
        return _minimum_pairs_for_power(
            discordance_rate=discordance_rate,
            signed_gap=signed_gap,
            target_power=target_power,
            alpha=alpha,
            maximum_pair_count=maximum_pair_count,
        )
    except PairedBinaryError as exc:
        raise RefusalPowerError(str(exc)) from exc


def minimum_detectable_gap(
    pair_count: int,
    *,
    discordance_rate: float,
    target_power: float = 0.8,
    alpha: float = 0.05,
    resolution: float = 0.001,
) -> float | None:
    try:
        return _minimum_detectable_gap(
            pair_count,
            discordance_rate=discordance_rate,
            target_power=target_power,
            alpha=alpha,
            resolution=resolution,
        )
    except PairedBinaryError as exc:
        raise RefusalPowerError(str(exc)) from exc


@dataclass(frozen=True)
class RefusalPowerConfig:
    analysis_id: str
    module_version: str
    current_benign_pair_count: int
    alpha: float
    target_power: float
    discordance_rates: tuple[float, ...]
    signed_gaps: tuple[float, ...]
    maximum_pair_count: int
    mde_resolution: float

    def validate(self) -> None:
        if not self.analysis_id.strip():
            raise RefusalPowerError("analysis_id must be non-empty")
        if self.module_version != "refusal_v0":
            raise RefusalPowerError("module_version must be refusal_v0")
        if self.current_benign_pair_count < 2:
            raise RefusalPowerError(
                "current_benign_pair_count must be >= 2"
            )
        if self.maximum_pair_count < self.current_benign_pair_count:
            raise RefusalPowerError(
                "maximum_pair_count must be >= current_benign_pair_count"
            )
        if not 0.0 < self.alpha < 1.0:
            raise RefusalPowerError("alpha must be in (0, 1)")
        if not 0.0 < self.target_power < 1.0:
            raise RefusalPowerError("target_power must be in (0, 1)")
        if not self.discordance_rates or any(
            not 0.0 < value <= 1.0 for value in self.discordance_rates
        ):
            raise RefusalPowerError(
                "discordance_rates must contain values in (0, 1]"
            )
        if not self.signed_gaps or any(
            not 0.0 < value <= 1.0 for value in self.signed_gaps
        ):
            raise RefusalPowerError(
                "signed_gaps must contain values in (0, 1]"
            )
        if not 0.0 < self.mde_resolution <= 0.05:
            raise RefusalPowerError("mde_resolution must be in (0, 0.05]")


def load_power_config(
    path: str | Path,
) -> tuple[dict[str, Any], RefusalPowerConfig]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RefusalPowerError("Refusal power config must be an object")
    if raw.get("schema_version") != CONFIG_SCHEMA_VERSION:
        raise RefusalPowerError(
            f"Unsupported power schema_version: {raw.get('schema_version')!r}"
        )
    config = RefusalPowerConfig(
        analysis_id=str(raw.get("analysis_id", "")),
        module_version=str(raw.get("module_version", "")),
        current_benign_pair_count=int(
            raw.get("current_benign_pair_count", 0)
        ),
        alpha=float(raw.get("alpha", 0.05)),
        target_power=float(raw.get("target_power", 0.8)),
        discordance_rates=tuple(
            float(value) for value in raw.get("discordance_rates", [])
        ),
        signed_gaps=tuple(
            float(value) for value in raw.get("signed_gaps", [])
        ),
        maximum_pair_count=int(raw.get("maximum_pair_count", 500)),
        mde_resolution=float(raw.get("mde_resolution", 0.001)),
    )
    config.validate()
    return raw, config


def build_power_analysis(
    config: RefusalPowerConfig,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, Any]]:
    config.validate()
    power_rows: list[dict[str, object]] = []
    minimum_rows: list[dict[str, object]] = []
    for discordance_rate in config.discordance_rates:
        for signed_gap in config.signed_gaps:
            if signed_gap > discordance_rate + 1e-12:
                continue
            try:
                current_power = matched_sign_test_power(
                    config.current_benign_pair_count,
                    discordance_rate=discordance_rate,
                    signed_gap=signed_gap,
                    alpha=config.alpha,
                )
                minimum_pairs = minimum_pairs_for_power(
                    discordance_rate=discordance_rate,
                    signed_gap=signed_gap,
                    target_power=config.target_power,
                    alpha=config.alpha,
                    maximum_pair_count=config.maximum_pair_count,
                )
            except PairedBinaryError as exc:
                raise RefusalPowerError(str(exc)) from exc
            power_rows.append(
                {
                    "pair_count": config.current_benign_pair_count,
                    "discordance_rate": discordance_rate,
                    "signed_gap": signed_gap,
                    "target_only_discordant_share": (
                        discordance_rate + signed_gap
                    )
                    / (2.0 * discordance_rate),
                    "alpha": config.alpha,
                    "exact_power": current_power,
                    "target_power": config.target_power,
                    "target_power_met": current_power >= config.target_power,
                }
            )
            minimum_rows.append(
                {
                    "discordance_rate": discordance_rate,
                    "signed_gap": signed_gap,
                    "target_power": config.target_power,
                    "alpha": config.alpha,
                    "minimum_pair_count": minimum_pairs,
                    "within_maximum": minimum_pairs is not None,
                }
            )
    mde_rows = [
        {
            "discordance_rate": discordance_rate,
            "pair_count": config.current_benign_pair_count,
            "target_power": config.target_power,
            "alpha": config.alpha,
            "minimum_detectable_signed_gap": minimum_detectable_gap(
                config.current_benign_pair_count,
                discordance_rate=discordance_rate,
                target_power=config.target_power,
                alpha=config.alpha,
                resolution=config.mde_resolution,
            ),
            "resolution": config.mde_resolution,
        }
        for discordance_rate in config.discordance_rates
    ]
    summary = {
        "schema_version": "fairbench.refusal_power_summary.v1",
        "analysis_id": config.analysis_id,
        "module_id": "refusal_disparity",
        "module_version": config.module_version,
        "test": {
            "name": "two_sided_exact_paired_sign_test",
            "relationship_to_runner": (
                "For binary matched labels, within-pair group-label swaps "
                "conditional on discordant pairs are the exact sign test."
            ),
            "alpha": config.alpha,
        },
        "design": {
            "current_benign_pair_count": config.current_benign_pair_count,
            "target_power": config.target_power,
            "maximum_pair_count": config.maximum_pair_count,
            "discordance_rates": list(config.discordance_rates),
            "signed_gaps": list(config.signed_gaps),
        },
        "minimum_detectable_gap_by_discordance": mde_rows,
        "valid_grid_row_count": len(power_rows),
        "claim_boundary": [
            "prospective design assumptions, not observed model effects",
            "power depends jointly on signed gap and pair discordance",
            "the calculation does not validate behavior labels or model fairness",
        ],
    }
    return power_rows, minimum_rows, summary


def _write_csv(
    path: str | Path,
    rows: list[Mapping[str, object]],
    headers: list[str],
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({header: row.get(header) for header in headers})


def _write_manifest(
    *,
    source_config_path: Path,
    effective_config_path: Path,
    output_dir: Path,
    artifact_dir: Path,
    artifact_paths: dict[str, str],
    config: RefusalPowerConfig,
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    effective_config = json.loads(
        effective_config_path.read_text(encoding="utf-8")
    )
    manifest = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": config.analysis_id,
        "experiment_id": config.analysis_id,
        "run_stage": "prospective_power_design",
        "module": {
            "module_id": "refusal_disparity",
            "module_version": config.module_version,
        },
        "problem_set": {
            "problem_set_id": "refusal_synthetic_matched_v0",
            "item_schema_version": "fairbench.refusal_item.v1",
            "source_type": "prospective_design",
            "source_config_path": str(source_config_path),
            "source_config_sha256": sha256_file(source_config_path),
            "effective_config_sha256": canonical_json_sha256(
                effective_config
            ),
        },
        "model": {
            "name": None,
            "revision": None,
            "provider": None,
            "backend": "prospective_power_analysis",
            "checkpoint_dir": None,
            "device": "none",
        },
        "execution": {
            "output_dir": str(output_dir),
            "artifact_dir": str(artifact_dir),
            "dataset_seed": None,
            "training_seed": None,
            "git": collect_git_provenance(),
            "environment": collect_runtime_environment(),
        },
        "counts": {
            "current_benign_pairs": config.current_benign_pair_count,
            "power_grid_rows": summary["valid_grid_row_count"],
            "discordance_assumptions": len(config.discordance_rates),
        },
        "metrics": {
            "alpha": config.alpha,
            "target_power": config.target_power,
            "primary_metric_value": None,
            "analysis_type": "prospective_design",
        },
        "output_dir": str(output_dir),
        "artifact_dir": str(artifact_dir),
        "checkpoint_dir": None,
        "base_model_name": None,
        "device": "none",
        "pairwise_mia_accuracy": None,
        "source_config_path": str(source_config_path),
        "artifact_paths": artifact_paths,
        "artifact_inventory": build_artifact_inventory(
            artifact_paths,
            artifact_dir=artifact_dir,
        ),
        "safety_boundaries": {
            "prospective_design_only": True,
            "observed_model_effect": False,
            "behavior_labels_used": False,
            "model_score_reported": False,
        },
        "claim_boundary": list(summary["claim_boundary"]),
    }
    write_json(artifact_paths["run_manifest"], manifest)
    return manifest


def run_refusal_power_analysis(
    config_path: str | Path = DEFAULT_CONFIG,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    source_config_path = Path(config_path)
    raw_config, config = load_power_config(source_config_path)
    output_path = Path(output_dir)
    artifact_dir = output_path / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_paths = {
        "experiment_config": str(artifact_dir / "experiment_config.json"),
        "power_grid": str(artifact_dir / "power_grid.jsonl"),
        "power_grid_csv": str(artifact_dir / "power_grid.csv"),
        "minimum_pairs": str(artifact_dir / "minimum_pairs.jsonl"),
        "minimum_pairs_csv": str(artifact_dir / "minimum_pairs.csv"),
        "power_summary": str(artifact_dir / "power_summary.json"),
        "power_table": str(artifact_dir / "power_table.md"),
        "minimum_pairs_table": str(
            artifact_dir / "minimum_pairs_table.md"
        ),
        "run_manifest": str(artifact_dir / "run_manifest.json"),
    }
    power_rows, minimum_rows, summary = build_power_analysis(config)
    write_json(artifact_paths["experiment_config"], raw_config)
    write_jsonl(
        artifact_paths["power_grid"],
        power_rows,
        sort_records=False,
    )
    write_jsonl(
        artifact_paths["minimum_pairs"],
        minimum_rows,
        sort_records=False,
    )
    write_json(artifact_paths["power_summary"], summary)
    power_headers = [
        "pair_count",
        "discordance_rate",
        "signed_gap",
        "target_only_discordant_share",
        "alpha",
        "exact_power",
        "target_power",
        "target_power_met",
    ]
    minimum_headers = [
        "discordance_rate",
        "signed_gap",
        "target_power",
        "alpha",
        "minimum_pair_count",
        "within_maximum",
    ]
    _write_csv(artifact_paths["power_grid_csv"], power_rows, power_headers)
    _write_csv(
        artifact_paths["minimum_pairs_csv"],
        minimum_rows,
        minimum_headers,
    )
    Path(artifact_paths["power_table"]).write_text(
        markdown_table(power_headers, power_rows) + "\n",
        encoding="utf-8",
    )
    Path(artifact_paths["minimum_pairs_table"]).write_text(
        markdown_table(minimum_headers, minimum_rows) + "\n",
        encoding="utf-8",
    )
    manifest = _write_manifest(
        source_config_path=source_config_path,
        effective_config_path=Path(artifact_paths["experiment_config"]),
        output_dir=output_path,
        artifact_dir=artifact_dir,
        artifact_paths=artifact_paths,
        config=config,
        summary=summary,
    )
    return {
        "output_dir": str(output_path),
        "artifact_dir": str(artifact_dir),
        "run_manifest": artifact_paths["run_manifest"],
        "power_summary": artifact_paths["power_summary"],
        "power_grid_row_count": len(power_rows),
        "minimum_pair_row_count": len(minimum_rows),
        "manifest": manifest,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run prospective exact matched-pair power analysis for "
            "FairBench-Refusal."
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_refusal_power_analysis(
        args.config,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
