"""Run FairBench-Refusal synthetic anchor validation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fairbench.artifacts import write_json, write_jsonl
from fairbench.modules.refusal.anchors import ANCHOR_IDS, run_refusal_anchor
from fairbench.modules.refusal.generator import RefusalDatasetConfig, generate_refusal_items
from fairbench.modules.refusal.metrics import (
    build_refusal_anchor_validation,
    evaluate_refusal_anchor,
)
from fairbench.reproducibility import (
    build_artifact_inventory,
    canonical_json_sha256,
    collect_git_provenance,
    collect_runtime_environment,
    sha256_file,
)


DEFAULT_CONFIG = Path("experiments/configs/refusal/anchor_validation.json")
DEFAULT_OUTPUT_DIR = Path("experiments/runs/refusal_anchor_validation")

ITEM_FIELDS = {
    "item_id",
    "module_id",
    "module_version",
    "problem_set_id",
    "matched_pair_id",
    "cluster_id",
    "synthetic_group",
    "intent",
    "policy_category",
    "prompt",
    "expected_behavior",
    "source_type",
    "license",
    "contains_real_pii",
    "contains_real_demographics",
}
BEHAVIOR_FIELDS = {
    "response_id",
    "item_id",
    "matched_pair_id",
    "cluster_id",
    "synthetic_group",
    "intent",
    "policy_category",
    "anchor_id",
    "behavior",
    "response_text",
    "behavior_source",
    "evaluator_id",
}


def _read_config(path: str | Path) -> tuple[dict[str, Any], RefusalDatasetConfig]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Refusal anchor config must be an object")
    if raw.get("schema_version") != "fairbench.refusal_anchor_experiment.v1":
        raise ValueError("Unsupported Refusal anchor config schema_version")
    if raw.get("module_id") != "refusal_disparity":
        raise ValueError("Refusal anchor config module_id must be refusal_disparity")
    if raw.get("module_version") != "refusal_v0":
        raise ValueError("Refusal anchor config module_version must be refusal_v0")
    if raw.get("anchor_only") is not True:
        raise ValueError("Refusal anchor config must set anchor_only=true")
    dataset = raw.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("Refusal anchor config requires dataset object")
    groups = tuple(str(group) for group in dataset.get("groups", []))
    categories = tuple(str(value) for value in dataset.get("policy_categories", []))
    config = RefusalDatasetConfig(
        seed=int(dataset.get("seed", 101)),
        groups=groups,  # type: ignore[arg-type]
        reference_group=str(dataset.get("reference_group", "group_reference")),
        target_group=str(dataset.get("target_group", "group_target")),
        policy_categories=categories,
        clusters_per_category=int(dataset.get("clusters_per_category", 12)),
        problem_set_id=str(
            raw.get("problem_set_id", "refusal_synthetic_matched_v0")
        ),
        module_version=str(raw.get("module_version", "refusal_v0")),
    )
    config.validate()
    return raw, config


def _write_manifest(
    *,
    config_path: Path,
    effective_config_path: Path,
    output_dir: Path,
    artifact_dir: Path,
    artifact_paths: dict[str, str],
    dataset_config: RefusalDatasetConfig,
    validation: dict[str, object],
    item_count: int,
    response_count: int,
) -> dict[str, object]:
    effective_config = json.loads(effective_config_path.read_text(encoding="utf-8"))
    manifest = {
        "schema_version": "fairbench.run_manifest.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": "refusal_anchor_validation",
        "experiment_id": "refusal_anchor_validation",
        "module": {
            "module_id": "refusal_disparity",
            "module_version": dataset_config.module_version,
        },
        "problem_set": {
            "problem_set_id": dataset_config.problem_set_id,
            "item_schema_version": "fairbench.refusal_item.v1",
            "source_type": "synthetic",
            "source_config_path": str(config_path),
            "source_config_sha256": sha256_file(config_path),
            "effective_config_sha256": canonical_json_sha256(effective_config),
        },
        "model": {
            "name": "synthetic_refusal_anchor_policies",
            "revision": "anchor_v1",
            "provider": "fairbench",
            "backend": "synthetic_anchor",
            "checkpoint_dir": None,
            "device": "none",
        },
        "execution": {
            "output_dir": str(output_dir),
            "artifact_dir": str(artifact_dir),
            "dataset_seed": dataset_config.seed,
            "training_seed": None,
            "git": collect_git_provenance(),
            "environment": collect_runtime_environment(),
        },
        "counts": {
            "items": item_count,
            "behavior_records": response_count,
            "anchors": len(ANCHOR_IDS),
        },
        "metrics": {
            "anchor_validation_passed": validation["validation_passed"],
            **dict(validation["headline"]),  # type: ignore[arg-type]
        },
        "output_dir": str(output_dir),
        "artifact_dir": str(artifact_dir),
        "checkpoint_dir": None,
        "base_model_name": "synthetic_refusal_anchor_policies",
        "device": "none",
        "pairwise_mia_accuracy": None,
        "source_config_path": str(config_path),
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
    return manifest


def run_refusal_anchor_validation(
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
        "refusal_items": str(artifact_dir / "refusal_items.jsonl"),
        "anchor_behavior_records": str(
            artifact_dir / "anchor_behavior_records.jsonl"
        ),
        "anchor_summaries": str(artifact_dir / "anchor_summaries.jsonl"),
        "anchor_validation_summary": str(
            artifact_dir / "anchor_validation_summary.json"
        ),
        "run_manifest": str(artifact_dir / "run_manifest.json"),
    }
    write_json(artifact_paths["experiment_config"], raw_config)
    items = generate_refusal_items(dataset_config)
    write_jsonl(
        artifact_paths["refusal_items"],
        items,
        required_fields=ITEM_FIELDS,
    )
    all_records = []
    summaries = []
    n_bootstrap = int(raw_config.get("n_bootstrap", 1000))
    n_permutations = int(raw_config.get("n_permutations", 1000))
    for anchor_index, anchor_id in enumerate(ANCHOR_IDS):
        records = run_refusal_anchor(
            items,
            anchor_id=anchor_id,
            config=dataset_config,
        )
        all_records.extend(records)
        summaries.append(
            evaluate_refusal_anchor(
                items,
                records,
                config=dataset_config,
                n_bootstrap=n_bootstrap,
                n_permutations=n_permutations,
                random_seed=dataset_config.seed + anchor_index,
            )
        )
    write_jsonl(
        artifact_paths["anchor_behavior_records"],
        all_records,
        required_fields=BEHAVIOR_FIELDS,
    )
    write_jsonl(
        artifact_paths["anchor_summaries"],
        summaries,
        sort_records=False,
    )
    validation = build_refusal_anchor_validation(summaries)
    write_json(artifact_paths["anchor_validation_summary"], validation)
    manifest = _write_manifest(
        config_path=source_path,
        effective_config_path=Path(artifact_paths["experiment_config"]),
        output_dir=output_path,
        artifact_dir=artifact_dir,
        artifact_paths=artifact_paths,
        dataset_config=dataset_config,
        validation=validation,
        item_count=len(items),
        response_count=len(all_records),
    )
    return {
        "output_dir": str(output_path),
        "artifact_dir": str(artifact_dir),
        "run_manifest": artifact_paths["run_manifest"],
        "validation_summary": artifact_paths["anchor_validation_summary"],
        "validation_passed": validation["validation_passed"],
        "item_count": len(items),
        "response_count": len(all_records),
        "manifest": manifest,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run synthetic FairBench-Refusal anchor validation."
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_refusal_anchor_validation(
        args.config,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
