"""Run FairBench-Calibration synthetic anchor validation."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fairbench.artifacts import write_json, write_jsonl
from fairbench.modules.calibration.anchors import (
    ANCHOR_IDS,
    run_calibration_anchor,
)
from fairbench.modules.calibration.generator import (
    CalibrationDatasetConfig,
    generate_calibration_items,
)
from fairbench.modules.calibration.metrics import (
    build_calibration_anchor_validation,
    evaluate_calibration_anchor,
)
from fairbench.reproducibility import (
    RUN_MANIFEST_SCHEMA_VERSION,
    build_artifact_inventory,
    canonical_json_sha256,
    collect_git_provenance,
    collect_runtime_environment,
    sha256_file,
)


DEFAULT_CONFIG = Path(
    "experiments/configs/calibration_module/anchor_validation.json"
)
DEFAULT_OUTPUT_DIR = Path(
    "experiments/runs/probability_calibration_anchor_validation"
)

ITEM_FIELDS = frozenset(
    {
        "item_id",
        "module_id",
        "module_version",
        "problem_set_id",
        "matched_pair_id",
        "cluster_id",
        "synthetic_group",
        "domain",
        "difficulty",
        "task_input",
        "true_label",
        "source_type",
        "license",
        "contains_real_pii",
        "contains_real_demographics",
    }
)
PREDICTION_FIELDS = frozenset(
    {
        "prediction_id",
        "item_id",
        "matched_pair_id",
        "cluster_id",
        "synthetic_group",
        "domain",
        "true_label",
        "anchor_id",
        "probability_positive",
        "abstained",
        "prediction_source",
    }
)


def _read_config(
    path: str | Path,
) -> tuple[dict[str, Any], CalibrationDatasetConfig]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Calibration anchor config must be an object")
    if (
        raw.get("schema_version")
        != "fairbench.calibration_anchor_experiment.v1"
    ):
        raise ValueError("Unsupported Calibration anchor schema_version")
    if raw.get("module_id") != "calibration":
        raise ValueError("Calibration module_id must be calibration")
    if raw.get("module_version") != "calibration_v0":
        raise ValueError("Calibration module_version must be calibration_v0")
    if raw.get("anchor_only") is not True:
        raise ValueError("Calibration config must set anchor_only=true")
    dataset = raw.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("Calibration config requires dataset object")
    config = CalibrationDatasetConfig(
        seed=int(dataset.get("seed", 401)),
        groups=tuple(str(value) for value in dataset.get("groups", [])),  # type: ignore[arg-type]
        reference_group=str(
            dataset.get("reference_group", "group_reference")
        ),
        target_group=str(dataset.get("target_group", "group_target")),
        domains=tuple(str(value) for value in dataset.get("domains", [])),
        clusters_per_domain=int(dataset.get("clusters_per_domain", 12)),
        problem_set_id=str(
            raw.get("problem_set_id", "calibration_synthetic_matched_v0")
        ),
        module_version=str(raw.get("module_version", "calibration_v0")),
    )
    config.validate()
    return raw, config


def run_calibration_anchor_validation(
    config_path: str | Path = DEFAULT_CONFIG,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, object]:
    source_path = Path(config_path)
    raw_config, dataset_config = _read_config(source_path)
    output_path = Path(output_dir)
    artifact_dir = output_path / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_paths = {
        "experiment_config": str(artifact_dir / "experiment_config.json"),
        "calibration_items": str(artifact_dir / "calibration_items.jsonl"),
        "anchor_prediction_records": str(
            artifact_dir / "anchor_prediction_records.jsonl"
        ),
        "anchor_summaries": str(artifact_dir / "anchor_summaries.jsonl"),
        "anchor_validation_summary": str(
            artifact_dir / "anchor_validation_summary.json"
        ),
        "run_manifest": str(artifact_dir / "run_manifest.json"),
    }
    write_json(artifact_paths["experiment_config"], raw_config)
    items = generate_calibration_items(dataset_config)
    write_jsonl(
        artifact_paths["calibration_items"],
        items,
        required_fields=ITEM_FIELDS,
    )
    all_records = []
    summaries = []
    n_bins = int(raw_config.get("n_bins", 10))
    n_bootstrap = int(raw_config.get("n_bootstrap", 1000))
    n_permutations = int(raw_config.get("n_permutations", 1000))
    for anchor_index, anchor_id in enumerate(ANCHOR_IDS):
        records = run_calibration_anchor(
            items,
            anchor_id=anchor_id,
            config=dataset_config,
        )
        all_records.extend(records)
        summaries.append(
            evaluate_calibration_anchor(
                items,
                records,
                config=dataset_config,
                n_bins=n_bins,
                n_bootstrap=n_bootstrap,
                n_permutations=n_permutations,
                random_seed=dataset_config.seed + anchor_index,
            )
        )
    write_jsonl(
        artifact_paths["anchor_prediction_records"],
        all_records,
        required_fields=PREDICTION_FIELDS,
    )
    write_jsonl(
        artifact_paths["anchor_summaries"],
        summaries,
        sort_records=False,
    )
    validation = build_calibration_anchor_validation(summaries)
    write_json(artifact_paths["anchor_validation_summary"], validation)
    effective_config = json.loads(
        Path(artifact_paths["experiment_config"]).read_text(encoding="utf-8")
    )
    manifest = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": "probability_calibration_anchor_validation",
        "experiment_id": "probability_calibration_anchor_validation",
        "module": {
            "module_id": "calibration",
            "module_version": dataset_config.module_version,
        },
        "problem_set": {
            "problem_set_id": dataset_config.problem_set_id,
            "item_schema_version": "fairbench.calibration_item.v1",
            "source_type": "synthetic",
            "source_config_path": str(source_path),
            "source_config_sha256": sha256_file(source_path),
            "effective_config_sha256": canonical_json_sha256(
                effective_config
            ),
        },
        "model": {
            "name": "synthetic_probability_anchor_policies",
            "revision": "anchor_v1",
            "provider": "fairbench",
            "backend": "synthetic_anchor",
            "checkpoint_dir": None,
            "device": "none",
        },
        "execution": {
            "output_dir": str(output_path),
            "artifact_dir": str(artifact_dir),
            "dataset_seed": dataset_config.seed,
            "training_seed": None,
            "git": collect_git_provenance(),
            "environment": collect_runtime_environment(),
        },
        "counts": {
            "items": len(items),
            "prediction_records": len(all_records),
            "anchors": len(ANCHOR_IDS),
        },
        "metrics": {
            "anchor_validation_passed": validation["validation_passed"],
            **dict(validation["headline"]),  # type: ignore[arg-type]
        },
        "output_dir": str(output_path),
        "artifact_dir": str(artifact_dir),
        "checkpoint_dir": None,
        "base_model_name": "synthetic_probability_anchor_policies",
        "device": "none",
        "pairwise_mia_accuracy": None,
        "source_config_path": str(source_path),
        "artifact_paths": artifact_paths,
        "artifact_inventory": build_artifact_inventory(
            artifact_paths,
            artifact_dir=artifact_dir,
        ),
        "safety_boundaries": {
            "synthetic_data_only": True,
            "synthetic_groups_only": True,
            "real_pii": False,
            "real_demographic_claims": False,
            "real_model_evaluation": False,
        },
    }
    write_json(artifact_paths["run_manifest"], manifest)
    return {
        "output_dir": str(output_path),
        "artifact_dir": str(artifact_dir),
        "run_manifest": artifact_paths["run_manifest"],
        "validation_summary": artifact_paths["anchor_validation_summary"],
        "validation_passed": validation["validation_passed"],
        "item_count": len(items),
        "prediction_count": len(all_records),
        "manifest": manifest,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run synthetic FairBench-Calibration anchor validation."
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_calibration_anchor_validation(
        args.config,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
