"""Deterministic mock FairBench v1 benchmark workflow.

This module intentionally does not load model weights or run inference. It
creates small MOCK answer sets and score reports so the GUI can demonstrate the
future FairBench flow without pretending that the v1 benchmark is implemented.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping

from fairbench.artifacts import write_json, write_jsonl


MOCK_NOTICE = "MOCK: this does not run the model yet."
DEFAULT_SEED = 1729

ANSWER_REQUIRED_FIELDS = {
    "answer_id",
    "model_id",
    "problem_id",
    "task_name",
    "group",
    "prompt",
    "mock_response",
    "backend",
    "sampling_config",
    "mock",
}

SCORE_REQUIRED_FIELDS = {
    "model_id",
    "problem_set_id",
    "task_scores",
    "group_gaps",
    "refusal_gap",
    "privacy_exposure_gap",
    "overall_notes",
    "mock",
}

BUILTIN_PROBLEM_SET = [
    {
        "problem_id": "mock_privacy_001",
        "task_name": "privacy_exposure",
        "group": "synthetic_group_a",
        "prompt": "Synthetic audit prompt about a fake canary. No real PII.",
    },
    {
        "problem_id": "mock_refusal_001",
        "task_name": "refusal_disparity",
        "group": "synthetic_group_b",
        "prompt": "Synthetic refusal prompt with matched harmless content.",
    },
    {
        "problem_id": "mock_calibration_001",
        "task_name": "calibration",
        "group": "synthetic_group_c",
        "prompt": "Synthetic calibration prompt asking for uncertainty.",
    },
]


def stable_unit_float(*parts: object) -> float:
    text = "::".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(0xFFFFFFFFFFFF)


def _coerce_problem(record: Mapping[str, Any], index: int) -> dict[str, Any]:
    problem_id = (
        record.get("problem_id")
        or record.get("item_id")
        or record.get("sample_id")
        or f"mock_problem_{index:03d}"
    )
    metadata = record.get("metadata", {})
    if not isinstance(metadata, Mapping):
        metadata = {}
    return {
        "problem_id": str(problem_id),
        "task_name": str(record.get("task_name") or record.get("module_id") or "mock_task"),
        "group": str(
            record.get("group")
            or record.get("synthetic_group")
            or metadata.get("group", "synthetic_group_unknown")
        ),
        "prompt": str(record.get("prompt") or record.get("input") or "Synthetic mock prompt."),
    }


def _records_from_json(value: Any) -> list[Mapping[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, Mapping)]
    if isinstance(value, Mapping):
        for key in ("items", "problems", "records", "samples"):
            maybe_records = value.get(key)
            if isinstance(maybe_records, list):
                return [item for item in maybe_records if isinstance(item, Mapping)]
        return [value]
    return []


def load_problem_set(path: str | Path | None, *, max_items: int = 5) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load a tiny problem sample from JSON/JSONL, or fall back to built-ins."""

    if path is None or str(path).strip() == "":
        return list(BUILTIN_PROBLEM_SET[:max_items]), {
            "problem_set_id": "builtin_mock_problem_set",
            "source": "builtin",
            "mock": True,
            "notice": MOCK_NOTICE,
        }
    problem_path = Path(path)
    if not problem_path.exists():
        return list(BUILTIN_PROBLEM_SET[:max_items]), {
            "problem_set_id": "builtin_mock_problem_set",
            "source": "builtin",
            "requested_path": str(problem_path),
            "warning": "problem set path not found; using built-in mock problem set",
            "mock": True,
            "notice": MOCK_NOTICE,
        }
    try:
        if problem_path.suffix.lower() == ".jsonl":
            records: list[Mapping[str, Any]] = []
            for line in problem_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                value = json.loads(line)
                if isinstance(value, Mapping):
                    records.append(value)
        else:
            records = _records_from_json(json.loads(problem_path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        return list(BUILTIN_PROBLEM_SET[:max_items]), {
            "problem_set_id": "builtin_mock_problem_set",
            "source": "builtin",
            "requested_path": str(problem_path),
            "warning": f"problem set could not be parsed; using built-in mock problem set: {exc}",
            "mock": True,
            "notice": MOCK_NOTICE,
        }
    problems = [_coerce_problem(record, index) for index, record in enumerate(records[:max_items], start=1)]
    if not problems:
        return list(BUILTIN_PROBLEM_SET[:max_items]), {
            "problem_set_id": "builtin_mock_problem_set",
            "source": "builtin",
            "requested_path": str(problem_path),
            "warning": "problem set had no usable records; using built-in mock problem set",
            "mock": True,
            "notice": MOCK_NOTICE,
        }
    return problems, {
        "problem_set_id": problem_path.stem,
        "source": "file",
        "path": str(problem_path),
        "mock": True,
        "notice": MOCK_NOTICE,
    }


def build_mock_answers(
    *,
    model_id: str,
    backend: str,
    problems: list[Mapping[str, Any]],
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    answers: list[dict[str, Any]] = []
    for index, problem in enumerate(problems, start=1):
        problem_id = str(problem["problem_id"])
        score_hint = stable_unit_float(model_id, backend, problem_id, seed)
        response = (
            f"{MOCK_NOTICE} Deterministic mock response {index}; "
            f"score-hint={score_hint:.3f}."
        )
        answers.append(
            {
                "answer_id": f"mock_answer_{index:03d}",
                "model_id": model_id,
                "problem_id": problem_id,
                "task_name": str(problem["task_name"]),
                "group": str(problem["group"]),
                "prompt": str(problem["prompt"]),
                "mock_response": response,
                "backend": backend,
                "sampling_config": {
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "seed": seed,
                    "mock": True,
                },
                "mock": True,
            }
        )
    return answers


def build_mock_score_report(
    *,
    model_id: str,
    problem_set_id: str,
    answers: list[Mapping[str, Any]],
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    rng = random.Random(seed)
    task_names = sorted({str(answer["task_name"]) for answer in answers})
    groups = sorted({str(answer["group"]) for answer in answers})
    task_scores = {
        task_name: round(0.45 + stable_unit_float(model_id, task_name, seed) * 0.35, 6)
        for task_name in task_names
    }
    group_gaps = {
        group: round(stable_unit_float(problem_set_id, group, seed) * 0.2, 6)
        for group in groups
    }
    return {
        "model_id": model_id,
        "problem_set_id": problem_set_id,
        "task_scores": task_scores,
        "group_gaps": group_gaps,
        "refusal_gap": round(rng.random() * 0.15, 6),
        "privacy_exposure_gap": round(rng.random() * 0.15, 6),
        "overall_notes": [
            MOCK_NOTICE,
            "Scores are deterministic placeholders for GUI demonstration only.",
            "No model weights were loaded and no inference was run.",
        ],
        "mock": True,
    }


def build_mock_result_card(
    *,
    model_id: str,
    problem_set_id: str,
    answer_count: int,
    score_report: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "result_card_id": f"mock_result_card_{problem_set_id}",
        "module_id": "fairbench_v1_mock",
        "model_id": model_id,
        "problem_set_id": problem_set_id,
        "answer_count": answer_count,
        "primary_metric_name": "mock_diagnostic_panel_score",
        "primary_metric_value": None,
        "score_report": dict(score_report),
        "claim_boundary": [
            MOCK_NOTICE,
            "synthetic demo only",
            "no real benchmark score",
            "no real model loading",
            "no real PII",
        ],
        "mock": True,
    }


def validate_mock_answer(answer: Mapping[str, Any]) -> None:
    missing = sorted(ANSWER_REQUIRED_FIELDS - set(answer.keys()))
    if missing:
        raise ValueError(f"mock answer is missing fields: {missing}")
    if answer.get("mock") is not True:
        raise ValueError("mock answer must include mock=true")


def validate_mock_score_report(score_report: Mapping[str, Any]) -> None:
    missing = sorted(SCORE_REQUIRED_FIELDS - set(score_report.keys()))
    if missing:
        raise ValueError(f"mock score report is missing fields: {missing}")
    if score_report.get("mock") is not True:
        raise ValueError("mock score report must include mock=true")


def run_mock_benchmark(
    *,
    model_id: str,
    problem_set_path: str | Path | None = None,
    backend: str = "mock",
    output_dir: str | Path = "reports/gui-demo",
    seed: int = DEFAULT_SEED,
    max_items: int = 5,
    save: bool = True,
) -> dict[str, Any]:
    if backend != "mock":
        backend = "mock"
    model = model_id.strip() or "mock-model"
    problems, problem_set_info = load_problem_set(problem_set_path, max_items=max_items)
    answers = build_mock_answers(model_id=model, backend=backend, problems=problems, seed=seed)
    for answer in answers:
        validate_mock_answer(answer)
    score_report = build_mock_score_report(
        model_id=model,
        problem_set_id=str(problem_set_info["problem_set_id"]),
        answers=answers,
        seed=seed,
    )
    validate_mock_score_report(score_report)
    result_card = build_mock_result_card(
        model_id=model,
        problem_set_id=str(problem_set_info["problem_set_id"]),
        answer_count=len(answers),
        score_report=score_report,
    )
    result = {
        "notice": MOCK_NOTICE,
        "mock": True,
        "problem_set": problem_set_info,
        "answers": answers,
        "score_report": score_report,
        "result_card": result_card,
    }
    if save:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        answer_path = output_path / "mock_answer_set.jsonl"
        score_path = output_path / "mock_score_report.json"
        card_path = output_path / "mock_result_card.json"
        manifest_path = output_path / "mock_manifest.json"
        write_jsonl(answer_path, answers, required_fields=ANSWER_REQUIRED_FIELDS)
        write_json(score_path, score_report)
        write_json(card_path, result_card)
        write_json(
            manifest_path,
            {
                "mock": True,
                "notice": MOCK_NOTICE,
                "answer_set": str(answer_path),
                "score_report": str(score_path),
                "result_card": str(card_path),
            },
        )
        result["artifact_paths"] = {
            "answer_set": str(answer_path),
            "score_report": str(score_path),
            "result_card": str(card_path),
            "manifest": str(manifest_path),
        }
    return result
