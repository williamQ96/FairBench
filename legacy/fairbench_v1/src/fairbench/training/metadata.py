"""Metadata helpers for local fine-tuning runs."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def _to_jsonable(value: object) -> object:
    if is_dataclass(value):
        return _to_jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    return value


def git_status_summary(cwd: str | Path = ".") -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["git", "status", "--short"],
            cwd=str(cwd),
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": str(exc)}
    if result.returncode != 0:
        return {"available": False, "error": result.stderr.strip()}
    return {"available": True, "status_short": result.stdout.splitlines()}


def build_training_metadata(
    *,
    experiment_id: str,
    data_config: object,
    training_config: object,
    train_sample_ids: list[str],
    checkpoint_dir: str | Path,
    final_loss: float | None,
    step_count: int,
) -> dict[str, Any]:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment_id": experiment_id,
        "data_config": _to_jsonable(data_config),
        "training_config": _to_jsonable(training_config),
        "train_sample_count": len(train_sample_ids),
        "train_sample_ids": train_sample_ids,
        "checkpoint_dir": str(checkpoint_dir),
        "final_loss": final_loss,
        "step_count": step_count,
        "git": git_status_summary(),
    }


def write_training_metadata(path: str | Path, metadata: Mapping[str, Any]) -> None:
    metadata_path = Path(path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(dict(metadata), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
