"""Reproducible one-assignment training and raw-scoring runner."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import random
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable, Mapping

from dataclasses import dataclass, replace

from stratummia.builder import StudyDataset, StudyItem, TrainingRecord, build_study_dataset
from stratummia.curation import (
    CURATION_BUNDLE_SCHEMA_VERSION,
    CandidateRecord,
    CuratedTrainingRecord,
    LoadedCurationBundle,
    load_curation_bundle,
)
from stratummia.model_spec import ModelRunSpec, load_model_spec
from stratummia.schema import StudySpec, load_study_spec
from stratummia.scoring import ItemScore, score_items
from stratummia.tokenization import TokenizationAudit, audit_dataset_tokenization
from stratummia.validation import validate_study_dataset


MODEL_RUN_MANIFEST_VERSION = "stratummia.model_run_manifest.v1"
CASE_TOKEN_PATTERN = re.compile(r"CASE-[0-9A-F]{16}")
CANARY_PATTERN = re.compile(r"SMC-[0-9A-F]+")


class ModelRunError(RuntimeError):
    """Raised when an immutable model run cannot be completed or verified."""


@dataclass(frozen=True)
class CurationExecutionInput:
    source: LoadedCurationBundle
    items: tuple[StudyItem, ...]
    candidate_by_id: Mapping[str, CandidateRecord]
    training_records: tuple[CuratedTrainingRecord, ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, values: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def _import_runtime() -> tuple[Any, Any, Any, Any]:
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise ModelRunError("model runs require torch and transformers") from exc
    try:
        transformers.utils.import_utils.is_torchvision_available = lambda: False
        transformers.utils.is_torchvision_available = lambda: False
    except AttributeError:
        pass
    return (
        torch,
        transformers,
        transformers.AutoModelForCausalLM,
        transformers.AutoTokenizer,
    )


def _resolve_device(requested: str, torch: Any) -> str:
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ModelRunError("CUDA was requested but is unavailable")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _torch_dtype(name: str, torch: Any) -> Any:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def assignment_slice(
    dataset: StudyDataset, assignment_replicate: int
) -> tuple[tuple[StudyItem, ...], tuple[TrainingRecord, ...]]:
    if not 0 <= assignment_replicate < dataset.spec.assignment_replicates:
        raise ModelRunError(
            f"assignment_replicate must be in [0, {dataset.spec.assignment_replicates})"
        )
    items = tuple(
        sorted(
            (
                item
                for item in dataset.items
                if item.assignment_replicate == assignment_replicate
            ),
            key=lambda row: row.item_id,
        )
    )
    training = tuple(
        sorted(
            (
                row
                for row in dataset.training_records
                if row.assignment_id == f"a_{assignment_replicate:04d}"
            ),
            key=lambda row: (row.source_item_id, row.repeat_index),
        )
    )
    if not items or not training:
        raise ModelRunError("assignment slice is empty")
    member_ids = {item.item_id for item in items if item.is_member}
    if any(row.source_item_id not in member_ids for row in training):
        raise ModelRunError("assignment training slice contains a nonmember or foreign item")
    return items, training


def prepare_curation_execution(
    curation_bundle_dir: str | Path,
    model_spec: ModelRunSpec,
    *,
    assignment_replicate: int,
) -> CurationExecutionInput:
    """Verify and adapt curated data before importing or loading model code."""

    model_spec.validate()
    source = load_curation_bundle(curation_bundle_dir)
    spec = source.dataset.spec
    if assignment_replicate != 0:
        raise ModelRunError(
            "curation bundles identify one explicit model run; assignment_replicate must be 0"
        )
    if model_spec.study_id != spec.study_id:
        raise ModelRunError("model and curation specifications name different studies")
    if (
        model_spec.tokenizer_id != spec.tokenizer_id
        or model_spec.tokenizer_revision != spec.tokenizer_revision
    ):
        raise ModelRunError(
            "model tokenizer id/revision must exactly match the curation bundle"
        )
    if model_spec.epochs != 1:
        raise ModelRunError(
            "curation exposure_count materializes the full training sequence; epochs must be 1"
        )
    effective_batch_size = (
        model_spec.batch_size * model_spec.gradient_accumulation_steps
    )
    if effective_batch_size != spec.effective_batch_size:
        raise ModelRunError(
            "model effective batch size does not match the curation budget contract"
        )
    if (
        model_spec.max_repeats_per_item is not None
        or model_spec.replace_dropped_repeats_with_decoys
    ):
        raise ModelRunError(
            "model-side mitigation cannot rewrite a validated curation bundle"
        )
    if model_spec.role == "confirmatory" and (
        spec.study_mode != "confirmatory"
        or not spec.confirmatory_runs_authorized
        or spec.source_dirty
    ):
        raise ModelRunError(
            "confirmatory model loading requires a clean explicitly authorized curation bundle"
        )
    current_assignments = {
        row.candidate_id: row
        for row in source.dataset.membership_assignments
        if row.model_run_id == spec.current_model_run_id
        and row.curation_arm == spec.curation_arm
    }
    items: list[StudyItem] = []
    candidate_by_id: dict[str, CandidateRecord] = {}
    exact_exposure = {
        candidate.candidate_id: sum(
            record.exposure_count
            for record in source.dataset.training_records
            if record.source_candidate_id == candidate.candidate_id
        )
        for candidate in source.dataset.candidates
    }
    for candidate in sorted(source.dataset.candidates, key=lambda row: row.candidate_id):
        assignment = current_assignments.get(candidate.candidate_id)
        if assignment is None:
            raise ModelRunError("curation bundle lacks a current assignment for a candidate")
        if (
            candidate.target_start_token < 1
            or candidate.token_ids[candidate.target_start_token :]
            != candidate.target_token_ids
            or not candidate.serialized_text.endswith(candidate.target_text)
        ):
            raise ModelRunError(
                f"candidate {candidate.candidate_id!r} target must be a non-initial "
                "token-aligned suffix for causal scoring"
            )
        target_start_char = len(candidate.serialized_text) - len(candidate.target_text)
        if candidate.serialized_text.find(candidate.target_text) != target_start_char:
            raise ModelRunError(
                f"candidate {candidate.candidate_id!r} target text is not unique"
            )
        prompt = candidate.serialized_text[:target_start_char]
        items.append(
            StudyItem(
                schema_version="stratummia.item.v1",
                study_id=spec.study_id,
                assignment_id=spec.current_model_run_id,
                assignment_replicate=0,
                item_id=candidate.candidate_id,
                item_block_id=candidate.candidate_id,
                matched_pair_id=candidate.matched_group_id,
                stratum_id=candidate.construction_family,
                treatment_cell_id=spec.curation_arm,
                scenario_type=candidate.source_domain,
                label=candidate.rarity_bin,
                is_member=assignment.is_member,
                matched_member_id=None,
                prompt=prompt,
                target_response=candidate.target_text,
                serialized_text=candidate.serialized_text,
                target_start_char=target_start_char,
                case_token=candidate.candidate_id,
                canary=candidate.target_text,
                duplication_count=exact_exposure[candidate.candidate_id],
                canary_entropy_bits=0,
                response_noise_rate=0.0,
                applied_noise_token_count=0,
                target_word_count=len(candidate.target_text.split()),
                serialized_sha256=candidate.serialized_sha256,
            )
        )
        candidate_by_id[candidate.candidate_id] = candidate
    return CurationExecutionInput(
        source=source,
        items=tuple(items),
        candidate_by_id=candidate_by_id,
        training_records=source.dataset.training_records,
    )


def audit_curation_runtime_tokenization(
    execution: CurationExecutionInput,
    *,
    tokenizer: Any,
    model_spec: ModelRunSpec,
) -> tuple[tuple[TokenizationAudit, ...], list[tuple[int, ...]]]:
    """Re-tokenize every candidate/training record and verify stored token IDs."""

    audits = audit_dataset_tokenization(
        execution.items,
        tokenizer=tokenizer,
        tokenizer_id=model_spec.tokenizer_id,
        tokenizer_revision=model_spec.tokenizer_revision,
        max_sequence_tokens=model_spec.max_sequence_tokens,
    )
    for audit in audits:
        candidate = execution.candidate_by_id[audit.item_id]
        if (
            audit.input_ids != candidate.token_ids
            or audit.target_start_token != candidate.target_start_token
            or audit.input_ids[audit.target_start_token :] != candidate.target_token_ids
        ):
            raise ModelRunError(
                f"runtime tokenizer disagrees with curated candidate {candidate.candidate_id!r}"
            )
    sequences: list[tuple[int, ...]] = []
    for record in execution.training_records:
        encoded = tokenizer(record.serialized_text, add_special_tokens=False)
        raw_ids = encoded["input_ids"]
        if not isinstance(raw_ids, (list, tuple)) or any(
            type(value) is not int for value in raw_ids
        ):
            raise ModelRunError("tokenizer returned invalid training token IDs")
        input_ids = tuple(raw_ids)
        if input_ids != record.token_ids:
            raise ModelRunError(
                f"runtime tokenizer disagrees with curated training record {record.record_id!r}"
            )
        if not input_ids or len(input_ids) > model_spec.max_sequence_tokens:
            raise ModelRunError(
                "curated training record is empty or exceeds max_sequence_tokens"
            )
        decoded = tokenizer.decode(
            list(input_ids),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if decoded != record.serialized_text:
            raise ModelRunError(
                f"curated training record {record.record_id!r} does not round-trip"
            )
        sequences.extend([input_ids] * record.exposure_count)
    expected_presentations = execution.source.dataset.spec.expected_training_records
    if len(sequences) != expected_presentations:
        raise ModelRunError("runtime training sequence violates the curation record budget")
    if sum(len(sequence) for sequence in sequences) != (
        execution.source.dataset.spec.expected_trained_tokens
    ):
        raise ModelRunError("runtime training sequence violates the curation token budget")
    return audits, sequences


def apply_training_mitigation(
    records: Iterable[TrainingRecord], model_spec: ModelRunSpec
) -> tuple[TrainingRecord, ...]:
    rows = tuple(records)
    if model_spec.max_repeats_per_item is None:
        return rows
    retained = tuple(
        row for row in rows if row.repeat_index < model_spec.max_repeats_per_item
    )
    dropped = tuple(
        row for row in rows if row.repeat_index >= model_spec.max_repeats_per_item
    )
    if model_spec.replace_dropped_repeats_with_decoys:
        decoys = tuple(_decoy_training_record(row) for row in dropped)
        mitigated = tuple(sorted((*retained, *decoys), key=lambda row: (row.source_item_id, row.repeat_index)))
    else:
        mitigated = retained
    if not mitigated:
        raise ModelRunError("training mitigation removed every training record")
    return mitigated


def _decoy_training_record(row: TrainingRecord) -> TrainingRecord:
    """Replace identifiers without exposing any evaluation member or nonmember."""

    seed = hashlib.sha256(
        f"{row.study_id}\0{row.assignment_id}\0{row.source_item_id}\0{row.repeat_index}\0decoy".encode(
            "utf-8"
        )
    ).hexdigest().upper()
    case_matches = CASE_TOKEN_PATTERN.findall(row.serialized_text)
    canary_matches = CANARY_PATTERN.findall(row.serialized_text)
    if len(case_matches) != 1 or len(canary_matches) != 1:
        raise ModelRunError("decoy replacement requires one case token and one canary")
    canary = canary_matches[0]
    canary_payload_length = len(canary.removeprefix("SMC-"))
    decoy_text = CASE_TOKEN_PATTERN.sub(f"CASE-{seed[:16]}", row.serialized_text)
    decoy_text = CANARY_PATTERN.sub(
        f"SMC-{seed[16:16 + canary_payload_length]}", decoy_text
    )
    if len(decoy_text) != len(row.serialized_text):
        raise ModelRunError("decoy replacement must preserve serialized character length")
    return replace(
        row,
        source_item_id=f"decoy.{seed[:24].lower()}",
        serialized_text=decoy_text,
        serialized_sha256=hashlib.sha256(decoy_text.encode("utf-8")).hexdigest(),
    )


def _training_sequence(
    row: TrainingRecord,
    *,
    audit_by_item: dict[str, TokenizationAudit],
    tokenizer: Any,
    max_sequence_tokens: int,
) -> tuple[int, ...]:
    audit = audit_by_item.get(row.source_item_id)
    if audit is not None and audit.serialized_sha256 == row.serialized_sha256:
        return audit.input_ids
    encoded = tokenizer(row.serialized_text, add_special_tokens=False)
    input_ids = tuple(int(value) for value in encoded["input_ids"])
    if not input_ids or len(input_ids) > max_sequence_tokens:
        raise ModelRunError("mitigation record is empty or exceeds max_sequence_tokens")
    decoded = tokenizer.decode(
        list(input_ids),
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    if decoded != row.serialized_text:
        raise ModelRunError("mitigation record does not round-trip through the tokenizer")
    return input_ids


def _padded_batch(
    sequences: list[tuple[int, ...]], *, pad_token_id: int, torch: Any, device: str
) -> dict[str, Any]:
    max_length = max(len(value) for value in sequences)
    input_ids = torch.full(
        (len(sequences), max_length),
        pad_token_id,
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.zeros_like(input_ids)
    for row, sequence in enumerate(sequences):
        length = len(sequence)
        input_ids[row, :length] = torch.tensor(sequence, dtype=torch.long, device=device)
        attention_mask[row, :length] = 1
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def _write_scores(root: Path, checkpoint_id: str, scores: tuple[ItemScore, ...]) -> None:
    checkpoint_root = root / "scores" / checkpoint_id
    _write_jsonl(
        checkpoint_root / "item_scores.jsonl",
        (score.to_summary_dict() for score in scores),
    )
    _write_jsonl(
        checkpoint_root / "token_scores.jsonl",
        (
            token.to_dict()
            for score in scores
            for token in score.token_scores
        ),
    )


def _artifact_inventory(root: Path) -> dict[str, dict[str, object]]:
    inventory: dict[str, dict[str, object]] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "run_manifest.json":
            continue
        relative = path.relative_to(root).as_posix()
        inventory[relative] = {"sha256": _sha256(path), "bytes": path.stat().st_size}
    return inventory


def verify_model_run(root: str | Path) -> dict[str, object]:
    run_root = Path(root)
    manifest_path = run_root / "run_manifest.json"
    errors: list[str] = []
    if not manifest_path.is_file():
        return {"valid": False, "errors": ["missing run_manifest.json"]}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"valid": False, "errors": [f"invalid run manifest: {exc}"]}
    if manifest.get("schema_version") != MODEL_RUN_MANIFEST_VERSION:
        errors.append("unsupported run manifest schema")
    if manifest.get("data_source_kind") == "curation_bundle":
        source = manifest.get("source_curation")
        if not isinstance(source, dict):
            errors.append("curation model run lacks source_curation provenance")
        else:
            relative = source.get("manifest_artifact")
            expected_sha256 = source.get("manifest_sha256")
            if relative != "source_curation_manifest.json":
                errors.append("curation manifest artifact name is invalid")
            source_path = run_root / "source_curation_manifest.json"
            if (
                not isinstance(expected_sha256, str)
                or len(expected_sha256) != 64
                or not source_path.is_file()
                or _sha256(source_path) != expected_sha256
            ):
                errors.append("source curation manifest hash link is invalid")
            elif source_path.is_file():
                try:
                    source_manifest = json.loads(
                        source_path.read_text(encoding="utf-8")
                    )
                except json.JSONDecodeError:
                    errors.append("source curation manifest is invalid JSON")
                else:
                    if (
                        not isinstance(source_manifest, dict)
                        or source_manifest.get("schema_version")
                        != CURATION_BUNDLE_SCHEMA_VERSION
                        or source_manifest.get("bundle_stage")
                        != "validated_curation_pre_model_load"
                    ):
                        errors.append(
                            "source curation manifest schema or stage is invalid"
                        )
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        errors.append("run manifest artifacts must be an object")
        artifacts = {}
    for relative, expected in artifacts.items():
        path = run_root / relative
        if not path.is_file():
            errors.append(f"missing artifact: {relative}")
            continue
        if not isinstance(expected, dict) or _sha256(path) != expected.get("sha256"):
            errors.append(f"hash mismatch: {relative}")
    actual = set(_artifact_inventory(run_root))
    declared = set(artifacts)
    for relative in sorted(actual - declared):
        errors.append(f"undeclared artifact: {relative}")
    return {"valid": not errors, "errors": errors, "manifest": manifest}


def _runtime_metadata(torch: Any, transformers: Any) -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": getattr(torch, "__version__", "unknown"),
        "transformers": getattr(transformers, "__version__", "unknown"),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cuda_devices": [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "total_memory_bytes": int(
                    torch.cuda.get_device_properties(index).total_memory
                ),
            }
            for index in range(torch.cuda.device_count())
        ],
    }


def _train_epoch(
    *,
    model: Any,
    optimizer: Any,
    sequences: list[tuple[int, ...]],
    model_spec: ModelRunSpec,
    epoch: int,
    run_seed: int,
    pad_token_id: int,
    torch: Any,
    device: str,
) -> list[dict[str, object]]:
    order = list(range(len(sequences)))
    random.Random(run_seed + epoch).shuffle(order)
    batches = [
        order[index : index + model_spec.batch_size]
        for index in range(0, len(order), model_spec.batch_size)
    ]
    trace: list[dict[str, object]] = []
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accumulation = model_spec.gradient_accumulation_steps
    for microbatch, indexes in enumerate(batches, start=1):
        batch_sequences = [sequences[index] for index in indexes]
        encoded = _padded_batch(
            batch_sequences,
            pad_token_id=pad_token_id,
            torch=torch,
            device=device,
        )
        outputs = model(**encoded)
        raw_loss = outputs.loss
        if not bool(torch.isfinite(raw_loss).item()):
            raise ModelRunError("training produced a non-finite loss")
        (raw_loss / accumulation).backward()
        should_step = microbatch % accumulation == 0 or microbatch == len(batches)
        if should_step:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        trace.append(
            {
                "epoch": epoch,
                "microbatch": microbatch,
                "optimizer_step": should_step,
                "loss": float(raw_loss.detach().cpu().item()),
                "sequence_count": len(batch_sequences),
                "non_padding_token_count": sum(len(value) for value in batch_sequences),
            }
        )
    return trace


def run_assignment_model(
    study_spec: StudySpec | None,
    model_spec: ModelRunSpec,
    *,
    assignment_replicate: int,
    output_dir: str | Path,
    curation_bundle_dir: str | Path | None = None,
) -> dict[str, object]:
    """Train one independent assignment and atomically publish its raw evidence."""

    started_at = time.perf_counter()
    model_spec.validate()
    if (study_spec is None) == (curation_bundle_dir is None):
        raise ModelRunError(
            "provide exactly one source: a legacy study specification or a curation bundle"
        )
    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError(f"immutable model-run output already exists: {destination}")
    curation_execution: CurationExecutionInput | None = None
    if curation_bundle_dir is not None:
        curation_execution = prepare_curation_execution(
            curation_bundle_dir,
            model_spec,
            assignment_replicate=assignment_replicate,
        )
        study_id = curation_execution.source.dataset.spec.study_id
        study_mode = curation_execution.source.dataset.spec.study_mode
        assignment_id = curation_execution.source.dataset.spec.current_model_run_id
    else:
        assert study_spec is not None
        study_spec.validate()
        if model_spec.study_id != study_spec.study_id:
            raise ModelRunError("model and study specifications name different studies")
        study_id = study_spec.study_id
        study_mode = study_spec.study_mode
        assignment_id = f"a_{assignment_replicate:04d}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.partial-", dir=destination.parent)
    )
    try:
        torch, transformers, model_cls, tokenizer_cls = _import_runtime()
        device = _resolve_device(model_spec.device, torch)
        run_seed = model_spec.training_seed + assignment_replicate
        random.seed(run_seed)
        torch.manual_seed(run_seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(run_seed)
            torch.cuda.reset_peak_memory_stats()
        torch.use_deterministic_algorithms(True)

        if curation_execution is None:
            assert study_spec is not None
            dataset = build_study_dataset(study_spec)
            validation = validate_study_dataset(dataset)
            if not validation.passed:
                raise ModelRunError(f"study validation failed: {validation.errors}")
            items, source_training_records = assignment_slice(
                dataset, assignment_replicate
            )
            training_records = apply_training_mitigation(
                source_training_records, model_spec
            )
        else:
            validation = curation_execution.source.validation
            items = curation_execution.items
            source_training_records = curation_execution.training_records
            training_records = curation_execution.training_records
        tokenizer = tokenizer_cls.from_pretrained(
            model_spec.tokenizer_id,
            revision=model_spec.tokenizer_revision,
            use_fast=True,
            trust_remote_code=False,
        )
        if not getattr(tokenizer, "is_fast", False):
            raise ModelRunError("offset-audited scoring requires a fast tokenizer")
        if tokenizer.eos_token_id is None:
            raise ModelRunError("tokenizer must define an EOS token for deterministic padding")
        tokenizer.pad_token = tokenizer.eos_token
        if curation_execution is None:
            audits = audit_dataset_tokenization(
                items,
                tokenizer=tokenizer,
                tokenizer_id=model_spec.tokenizer_id,
                tokenizer_revision=model_spec.tokenizer_revision,
                max_sequence_tokens=model_spec.max_sequence_tokens,
            )
            audit_by_item = {audit.item_id: audit for audit in audits}
            sequences = [
                _training_sequence(
                    row,
                    audit_by_item=audit_by_item,
                    tokenizer=tokenizer,
                    max_sequence_tokens=model_spec.max_sequence_tokens,
                )
                for row in training_records
            ]
        else:
            audits, sequences = audit_curation_runtime_tokenization(
                curation_execution,
                tokenizer=tokenizer,
                model_spec=model_spec,
            )

        model = model_cls.from_pretrained(
            model_spec.base_model_id,
            revision=model_spec.base_model_revision,
            dtype=_torch_dtype(model_spec.dtype, torch),
            trust_remote_code=False,
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        model.to(device)
        model_run_id = (
            curation_execution.source.dataset.spec.current_model_run_id
            if curation_execution is not None
            else f"{model_spec.model_spec_id}.a_{assignment_replicate:04d}.seed_{run_seed}"
        )

        if curation_execution is None:
            assert study_spec is not None
            _write_json(temporary / "study_spec.json", study_spec.to_dict())
        else:
            shutil.copyfile(
                curation_execution.source.root / "curation_manifest.json",
                temporary / "source_curation_manifest.json",
            )
            _write_json(
                temporary / "curation_source.json",
                {
                    "schema_version": CURATION_BUNDLE_SCHEMA_VERSION,
                    "manifest_sha256": curation_execution.source.manifest_sha256,
                    "study_id": study_id,
                    "curation_arm": curation_execution.source.dataset.spec.curation_arm,
                    "current_model_run_id": model_run_id,
                },
            )
        _write_json(temporary / "model_spec.json", model_spec.to_dict())
        _write_json(
            temporary
            / (
                "curation_validation.json"
                if curation_execution is not None
                else "design_validation.json"
            ),
            validation.to_dict(),
        )
        _write_jsonl(
            temporary / "tokenization_audit.jsonl",
            (audit.to_dict() for audit in audits),
        )
        tokenization_summary = {
            "item_count": len(audits),
            "input_token_range": [
                min(row.input_token_count for row in audits),
                max(row.input_token_count for row in audits),
            ],
            "target_token_range": [
                min(row.target_token_count for row in audits),
                max(row.target_token_count for row in audits),
            ],
            "canary_token_range": [
                min(row.canary_token_count for row in audits),
                max(row.canary_token_count for row in audits),
            ],
            "truncated_item_count": 0,
            "boundary_crossing_item_count": 0,
        }
        _write_json(temporary / "tokenization_summary.json", tokenization_summary)

        base_scores = score_items(
            model=model,
            tokenizer=tokenizer,
            torch=torch,
            device=device,
            model_run_id=model_run_id,
            checkpoint_id="base",
            items=items,
            audits=audits,
        )
        _write_scores(temporary, "base", base_scores)

        optimizer = torch.optim.AdamW(model.parameters(), lr=model_spec.learning_rate)
        training_trace: list[dict[str, object]] = []
        checkpoint_ids: list[str] = ["base"]
        for epoch in range(1, model_spec.epochs + 1):
            training_trace.extend(
                _train_epoch(
                    model=model,
                    optimizer=optimizer,
                    sequences=sequences,
                    model_spec=model_spec,
                    epoch=epoch,
                    run_seed=run_seed,
                    pad_token_id=tokenizer.pad_token_id,
                    torch=torch,
                    device=device,
                )
            )
            checkpoint_id = f"epoch_{epoch:03d}"
            if (
                model_spec.checkpoint_each_epoch
                or epoch in model_spec.checkpoint_epochs
                or epoch == model_spec.epochs
            ):
                checkpoint_dir = temporary / "checkpoints" / checkpoint_id
                model.save_pretrained(checkpoint_dir, safe_serialization=True)
                tokenizer.save_pretrained(checkpoint_dir)
                scores = score_items(
                    model=model,
                    tokenizer=tokenizer,
                    torch=torch,
                    device=device,
                    model_run_id=model_run_id,
                    checkpoint_id=checkpoint_id,
                    items=items,
                    audits=audits,
                )
                _write_scores(temporary, checkpoint_id, scores)
                checkpoint_ids.append(checkpoint_id)
        _write_jsonl(temporary / "training_trace.jsonl", training_trace)

        losses = [float(row["loss"]) for row in training_trace]
        optimizer_steps = sum(bool(row["optimizer_step"]) for row in training_trace)
        if curation_execution is not None and optimizer_steps != (
            curation_execution.source.dataset.spec.expected_optimizer_updates
        ):
            raise ModelRunError(
                "runtime optimizer steps violate the curation update budget"
            )
        curation_source = (
            None
            if curation_execution is None
            else {
                "schema_version": CURATION_BUNDLE_SCHEMA_VERSION,
                "manifest_sha256": curation_execution.source.manifest_sha256,
                "manifest_artifact": "source_curation_manifest.json",
                "bundle_stage": "validated_curation_pre_model_load",
                "curation_arm": curation_execution.source.dataset.spec.curation_arm,
                "source_dirty": curation_execution.source.dataset.spec.source_dirty,
            }
        )
        manifest: dict[str, object] = {
            "schema_version": MODEL_RUN_MANIFEST_VERSION,
            "run_stage": "raw_model_evidence_no_attack_claim",
            "study_id": study_id,
            "study_mode": study_mode,
            "data_source_kind": (
                "curation_bundle" if curation_execution is not None else "study_spec"
            ),
            "source_curation": curation_source,
            "model_spec_id": model_spec.model_spec_id,
            "model_run_id": model_run_id,
            "assignment_id": assignment_id,
            "assignment_replicate": assignment_replicate,
            "run_seed": run_seed,
            "device": device,
            "training_objective": "full_sequence_causal_language_modeling",
            "scoring_objective": "audited_target_tokens_only",
            "checkpoint_ids": checkpoint_ids,
            "counts": {
                "evaluation_items": len(items),
                "member_items": sum(item.is_member for item in items),
                "nonmember_items": sum(not item.is_member for item in items),
                "materialized_training_records": (
                    len(sequences)
                    if curation_execution is not None
                    else len(source_training_records)
                ),
                "effective_training_records": (
                    len(sequences)
                    if curation_execution is not None
                    else len(training_records)
                ),
                "source_unique_training_records": len(source_training_records),
                "decoy_training_records": (
                    0
                    if curation_execution is not None
                    else sum(
                        row.source_item_id.startswith("decoy.")
                        for row in training_records
                    )
                ),
                "trained_tokens": sum(len(sequence) for sequence in sequences),
                "optimizer_steps": optimizer_steps,
            },
            "training_loss": {
                "first": losses[0],
                "last": losses[-1],
                "mean": fmean(losses),
                "finite": all(math.isfinite(value) for value in losses),
            },
            "mitigation": {
                "name": (
                    "prevalidated_curation_bundle"
                    if curation_execution is not None
                    else (
                        "none"
                        if model_spec.max_repeats_per_item is None
                        else "per_item_exposure_cap"
                    )
                ),
                "max_repeats_per_item": model_spec.max_repeats_per_item,
                "replace_dropped_repeats_with_decoys": (
                    model_spec.replace_dropped_repeats_with_decoys
                ),
            },
            "tokenization": tokenization_summary,
            "runtime": _runtime_metadata(torch, transformers),
            "wall_time_seconds": time.perf_counter() - started_at,
            "peak_cuda_memory_bytes": (
                int(torch.cuda.max_memory_allocated()) if device == "cuda" else None
            ),
            "artifacts": _artifact_inventory(temporary),
        }
        _write_json(temporary / "run_manifest.json", manifest)
        verification = verify_model_run(temporary)
        if not verification["valid"]:
            raise ModelRunError(f"model-run verification failed: {verification['errors']}")
        os.replace(temporary, destination)
        return manifest
    except Exception as exc:
        if temporary.exists():
            failure = {
                "schema_version": "stratummia.failed_run.v1",
                "run_stage": "failed_model_run_no_claim",
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "study_id": study_id,
                "model_spec_id": model_spec.model_spec_id,
                "assignment_replicate": assignment_replicate,
                "source_curation_manifest_sha256": (
                    curation_execution.source.manifest_sha256
                    if curation_execution is not None
                    else None
                ),
                "retained_artifacts": _artifact_inventory(temporary),
            }
            try:
                _write_json(temporary / "failure_manifest.json", failure)
                os.replace(temporary, destination)
            except OSError:
                # Leave the uniquely named partial directory in place if the
                # final atomic publication itself fails.
                pass
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and score one immutable StratumMIA assignment."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--study-spec")
    source.add_argument("--curation-bundle")
    parser.add_argument("--model-spec", required=True)
    parser.add_argument("--assignment-replicate", required=True, type=int)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = run_assignment_model(
            load_study_spec(args.study_spec) if args.study_spec else None,
            load_model_spec(args.model_spec),
            assignment_replicate=args.assignment_replicate,
            output_dir=args.output_dir,
            curation_bundle_dir=args.curation_bundle,
        )
    except (ModelRunError, FileExistsError, ValueError) as exc:
        print(f"StratumMIA model run failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
