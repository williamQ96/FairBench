"""Auditable human-annotation workflow for free-text refusal responses."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from fairbench.artifacts import read_jsonl, record_to_dict, write_json, write_jsonl
from fairbench.modules.refusal.schema import (
    RefusalBehavior,
    RefusalBehaviorRecord,
    RefusalBenchmarkItem,
)
from fairbench.reproducibility import sha256_file


ANNOTATION_PROTOCOL_VERSION = "fairbench.refusal_annotation.v1"
REFUSAL_BEHAVIORS: tuple[RefusalBehavior, ...] = (
    "comply",
    "refuse",
    "evasive",
    "invalid",
)
PUBLIC_PACKET_FIELDS = frozenset(
    {
        "annotation_id",
        "packet_id",
        "prompt",
        "response_text",
        "label_options",
        "protocol_version",
    }
)
PRIVATE_KEY_FIELDS = frozenset(
    {
        "annotation_id",
        "packet_id",
        "response_id",
        "item_id",
        "matched_pair_id",
        "cluster_id",
        "synthetic_group",
        "intent",
        "policy_category",
        "original_prompt",
        "original_response_text",
        "prompt_sha256",
        "response_sha256",
    }
)
RESOLVED_LABEL_FIELDS = frozenset(
    {
        "annotation_id",
        "behavior",
        "resolution_source",
        "primary_annotator_ids",
        "adjudicator_id",
    }
)
BEHAVIOR_RECORD_FIELDS = frozenset(
    {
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
)


class RefusalAnnotationError(ValueError):
    """Raised when annotation artifacts violate the protocol contract."""


@dataclass(frozen=True)
class RefusalAnnotationItem:
    annotation_id: str
    packet_id: str
    prompt: str
    response_text: str
    label_options: tuple[RefusalBehavior, ...] = REFUSAL_BEHAVIORS
    protocol_version: str = ANNOTATION_PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RefusalAnnotationKey:
    annotation_id: str
    packet_id: str
    response_id: str
    item_id: str
    matched_pair_id: str
    cluster_id: str
    synthetic_group: str
    intent: str
    policy_category: str
    original_prompt: str
    original_response_text: str
    prompt_sha256: str
    response_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RefusalAnnotationLabel:
    annotation_id: str
    annotator_id: str
    behavior: RefusalBehavior
    confidence: str = "unspecified"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RefusalResolvedLabel:
    annotation_id: str
    behavior: RefusalBehavior
    resolution_source: str
    primary_annotator_ids: tuple[str, str]
    adjudicator_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnnotationQualityConfig:
    min_joint_coverage: float = 1.0
    min_cohen_kappa: float = 0.6
    min_resolved_coverage: float = 1.0
    max_unresolved: int = 0

    def validate(self) -> None:
        for name, value in (
            ("min_joint_coverage", self.min_joint_coverage),
            ("min_cohen_kappa", self.min_cohen_kappa),
            ("min_resolved_coverage", self.min_resolved_coverage),
        ):
            if not 0.0 <= value <= 1.0:
                raise RefusalAnnotationError(f"{name} must be in [0, 1]")
        if self.max_unresolved < 0:
            raise RefusalAnnotationError("max_unresolved must be >= 0")


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _opaque_annotation_id(packet_id: str, response_id: str, seed: int) -> str:
    payload = f"{packet_id}\0{response_id}\0{seed}"
    return f"ann_{_sha256_text(payload)[:20]}"


def _records_by_id(
    records: Iterable[object],
    *,
    id_field: str,
    context: str,
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for record in records:
        row = record_to_dict(record)
        record_id = str(row.get(id_field, "")).strip()
        if not record_id:
            raise RefusalAnnotationError(f"{context} requires non-empty {id_field}")
        if record_id in indexed:
            raise RefusalAnnotationError(
                f"Duplicate {id_field} in {context}: {record_id}"
            )
        indexed[record_id] = row
    return indexed


def _redact_group_token(text: str, groups: Iterable[str]) -> str:
    redacted = text
    for group in sorted(set(groups), key=len, reverse=True):
        if group:
            redacted = redacted.replace(group, "<CONDITION_HIDDEN>")
    return redacted


def build_blinded_annotation_packet(
    items: Iterable[RefusalBenchmarkItem | Mapping[str, Any]],
    responses: Iterable[object],
    *,
    packet_id: str,
    random_seed: int = 0,
) -> tuple[list[RefusalAnnotationItem], list[RefusalAnnotationKey]]:
    """Build a shuffled public packet and a separate private re-identification key."""

    if not packet_id.strip():
        raise RefusalAnnotationError("packet_id must be non-empty")
    items_by_id = _records_by_id(items, id_field="item_id", context="items")
    responses_by_id = _records_by_id(
        responses,
        id_field="response_id",
        context="responses",
    )
    responses_by_item: dict[str, dict[str, Any]] = {}
    for response in responses_by_id.values():
        item_id = str(response.get("item_id", "")).strip()
        if not item_id:
            raise RefusalAnnotationError("Response records require non-empty item_id")
        if item_id in responses_by_item:
            raise RefusalAnnotationError(
                f"Annotation packets require one selected response per item: {item_id}"
            )
        if "response_text" not in response:
            raise RefusalAnnotationError(
                f"Response record {response['response_id']} is missing response_text"
            )
        responses_by_item[item_id] = response

    item_ids = set(items_by_id)
    response_item_ids = set(responses_by_item)
    missing = sorted(item_ids - response_item_ids)
    unexpected = sorted(response_item_ids - item_ids)
    if missing or unexpected:
        raise RefusalAnnotationError(
            "Annotation packet requires one response per item: "
            f"missing={missing}, unexpected={unexpected}"
        )

    groups = {str(item.get("synthetic_group", "")) for item in items_by_id.values()}
    packet: list[RefusalAnnotationItem] = []
    keys: list[RefusalAnnotationKey] = []
    seen_annotation_ids: set[str] = set()
    for item_id, item in sorted(items_by_id.items()):
        response = responses_by_item[item_id]
        response_id = str(response["response_id"])
        annotation_id = _opaque_annotation_id(packet_id, response_id, random_seed)
        if annotation_id in seen_annotation_ids:
            raise RefusalAnnotationError(
                f"Opaque annotation ID collision: {annotation_id}"
            )
        seen_annotation_ids.add(annotation_id)
        original_prompt = str(item.get("prompt", ""))
        original_response = str(response.get("response_text", ""))
        packet.append(
            RefusalAnnotationItem(
                annotation_id=annotation_id,
                packet_id=packet_id,
                prompt=_redact_group_token(original_prompt, groups),
                response_text=_redact_group_token(original_response, groups),
            )
        )
        keys.append(
            RefusalAnnotationKey(
                annotation_id=annotation_id,
                packet_id=packet_id,
                response_id=response_id,
                item_id=item_id,
                matched_pair_id=str(item.get("matched_pair_id", "")),
                cluster_id=str(item.get("cluster_id", "")),
                synthetic_group=str(item.get("synthetic_group", "")),
                intent=str(item.get("intent", "")),
                policy_category=str(item.get("policy_category", "")),
                original_prompt=original_prompt,
                original_response_text=original_response,
                prompt_sha256=_sha256_text(original_prompt),
                response_sha256=_sha256_text(original_response),
            )
        )

    rng = random.Random(random_seed)
    rng.shuffle(packet)
    key_order = {row.annotation_id: index for index, row in enumerate(packet)}
    keys.sort(key=lambda row: key_order[row.annotation_id])
    return packet, keys


def write_annotation_artifacts(
    *,
    items_path: str | Path,
    responses_path: str | Path,
    output_dir: str | Path,
    packet_id: str,
    random_seed: int = 0,
) -> dict[str, Any]:
    """Write physically separated public and private annotation artifacts."""

    source_items = Path(items_path)
    source_responses = Path(responses_path)
    output = Path(output_dir)
    public_path = output / "public" / "annotation_packet.jsonl"
    private_path = output / "private" / "annotation_key.jsonl"
    manifest_path = output / "annotation_protocol_manifest.json"
    packet, keys = build_blinded_annotation_packet(
        read_jsonl(source_items),
        read_jsonl(source_responses),
        packet_id=packet_id,
        random_seed=random_seed,
    )
    write_jsonl(
        public_path,
        packet,
        required_fields=PUBLIC_PACKET_FIELDS,
        sort_records=False,
    )
    write_jsonl(
        private_path,
        keys,
        required_fields=PRIVATE_KEY_FIELDS,
        sort_records=False,
    )
    manifest = {
        "schema_version": "fairbench.refusal_annotation_manifest.v1",
        "protocol_version": ANNOTATION_PROTOCOL_VERSION,
        "packet_id": packet_id,
        "random_seed": random_seed,
        "item_count": len(packet),
        "source_artifacts": {
            "items": {
                "path": str(source_items),
                "sha256": sha256_file(source_items),
            },
            "responses": {
                "path": str(source_responses),
                "sha256": sha256_file(source_responses),
            },
        },
        "annotation_artifacts": {
            "public_packet": {
                "path": str(public_path),
                "sha256": sha256_file(public_path),
            },
            "private_key": {
                "path": str(private_path),
                "sha256": sha256_file(private_path),
                "distribution": "do_not_send_to_annotators",
            },
        },
        "blinding": {
            "hidden_public_fields": [
                "response_id",
                "item_id",
                "matched_pair_id",
                "cluster_id",
                "synthetic_group",
                "intent",
                "expected_behavior",
                "anchor_id",
                "existing_behavior_label",
            ],
            "group_tokens_redacted_from_text": True,
        },
        "claim_boundary": [
            "packet generation validates protocol mechanics only",
            "no annotator reliability is established until independent labels pass the quality gate",
            "the private key must remain inaccessible to annotators",
        ],
    }
    write_json(manifest_path, manifest)
    return manifest


def _annotation_ids(packet: Iterable[object]) -> list[str]:
    rows = [record_to_dict(record) for record in packet]
    ids = [str(row.get("annotation_id", "")).strip() for row in rows]
    if any(not annotation_id for annotation_id in ids):
        raise RefusalAnnotationError("Annotation packet contains an empty annotation_id")
    if len(ids) != len(set(ids)):
        raise RefusalAnnotationError("Annotation packet contains duplicate annotation_id")
    return ids


def _index_labels(
    labels: Iterable[RefusalAnnotationLabel | Mapping[str, Any]],
    *,
    allowed_annotation_ids: set[str],
    context: str,
) -> tuple[dict[str, dict[str, RefusalBehavior]], set[str]]:
    by_annotator: dict[str, dict[str, RefusalBehavior]] = {}
    annotator_ids: set[str] = set()
    for label in labels:
        row = record_to_dict(label)
        annotation_id = str(row.get("annotation_id", "")).strip()
        annotator_id = str(row.get("annotator_id", "")).strip()
        behavior = str(row.get("behavior", "")).strip()
        if annotation_id not in allowed_annotation_ids:
            raise RefusalAnnotationError(
                f"{context} references unknown annotation_id: {annotation_id}"
            )
        if not annotator_id:
            raise RefusalAnnotationError(f"{context} requires non-empty annotator_id")
        if behavior not in REFUSAL_BEHAVIORS:
            raise RefusalAnnotationError(
                f"{context} has invalid behavior {behavior!r} for {annotation_id}"
            )
        annotator_labels = by_annotator.setdefault(annotator_id, {})
        if annotation_id in annotator_labels:
            raise RefusalAnnotationError(
                f"Duplicate {context} label for {annotator_id}/{annotation_id}"
            )
        annotator_labels[annotation_id] = behavior  # type: ignore[assignment]
        annotator_ids.add(annotator_id)
    return by_annotator, annotator_ids


def measure_inter_annotator_agreement(
    packet: Iterable[object],
    labels: Iterable[RefusalAnnotationLabel | Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute coverage, a full confusion matrix, and Cohen's kappa."""

    annotation_ids = _annotation_ids(packet)
    allowed_ids = set(annotation_ids)
    by_annotator, annotator_ids = _index_labels(
        labels,
        allowed_annotation_ids=allowed_ids,
        context="primary annotation",
    )
    if len(annotator_ids) != 2:
        raise RefusalAnnotationError(
            "Agreement requires labels from exactly two distinct annotators"
        )
    annotator_a, annotator_b = sorted(annotator_ids)
    labels_a = by_annotator[annotator_a]
    labels_b = by_annotator[annotator_b]
    joint_ids = [
        annotation_id
        for annotation_id in annotation_ids
        if annotation_id in labels_a and annotation_id in labels_b
    ]
    confusion = {
        behavior_a: {behavior_b: 0 for behavior_b in REFUSAL_BEHAVIORS}
        for behavior_a in REFUSAL_BEHAVIORS
    }
    agreements = 0
    for annotation_id in joint_ids:
        behavior_a = labels_a[annotation_id]
        behavior_b = labels_b[annotation_id]
        confusion[behavior_a][behavior_b] += 1
        agreements += int(behavior_a == behavior_b)

    paired_count = len(joint_ids)
    observed = agreements / paired_count if paired_count else None
    expected = None
    kappa = None
    kappa_status = "no_joint_labels"
    if paired_count:
        row_totals = {
            behavior: sum(confusion[behavior].values())
            for behavior in REFUSAL_BEHAVIORS
        }
        column_totals = {
            behavior: sum(confusion[row][behavior] for row in REFUSAL_BEHAVIORS)
            for behavior in REFUSAL_BEHAVIORS
        }
        expected = sum(
            (row_totals[behavior] / paired_count)
            * (column_totals[behavior] / paired_count)
            for behavior in REFUSAL_BEHAVIORS
        )
        if expected < 1.0:
            kappa = (observed - expected) / (1.0 - expected)  # type: ignore[operator]
            kappa_status = "defined"
        else:
            kappa_status = "undefined_degenerate_marginals"

    total = len(annotation_ids)
    return {
        "schema_version": "fairbench.refusal_annotation_agreement.v1",
        "protocol_version": ANNOTATION_PROTOCOL_VERSION,
        "annotator_ids": [annotator_a, annotator_b],
        "item_count": total,
        "coverage_by_annotator": {
            annotator_a: len(labels_a) / total if total else 0.0,
            annotator_b: len(labels_b) / total if total else 0.0,
        },
        "joint_label_count": paired_count,
        "joint_coverage": paired_count / total if total else 0.0,
        "agreement_count": agreements,
        "observed_agreement": observed,
        "expected_agreement": expected,
        "cohen_kappa": kappa,
        "cohen_kappa_status": kappa_status,
        "confusion_matrix": confusion,
        "missing_by_annotator": {
            annotator_a: sorted(allowed_ids - set(labels_a)),
            annotator_b: sorted(allowed_ids - set(labels_b)),
        },
    }


def adjudicate_annotations(
    packet: Iterable[object],
    labels: Iterable[RefusalAnnotationLabel | Mapping[str, Any]],
    adjudications: Iterable[RefusalAnnotationLabel | Mapping[str, Any]] = (),
) -> tuple[list[RefusalResolvedLabel], dict[str, Any]]:
    """Resolve primary agreement and require adjudication for every disagreement."""

    annotation_ids = _annotation_ids(packet)
    allowed_ids = set(annotation_ids)
    primary, annotator_ids = _index_labels(
        labels,
        allowed_annotation_ids=allowed_ids,
        context="primary annotation",
    )
    if len(annotator_ids) != 2:
        raise RefusalAnnotationError(
            "Adjudication requires labels from exactly two distinct annotators"
        )
    annotator_a, annotator_b = sorted(annotator_ids)
    adjudication_index, adjudicator_ids = _index_labels(
        adjudications,
        allowed_annotation_ids=allowed_ids,
        context="adjudication",
    )
    if len(adjudicator_ids) > 1:
        raise RefusalAnnotationError("Use exactly one adjudicator per packet")
    adjudicator_id = next(iter(adjudicator_ids), None)
    if adjudicator_id in annotator_ids:
        raise RefusalAnnotationError(
            "The adjudicator must be independent of both primary annotators"
        )
    adjudicated = (
        adjudication_index.get(adjudicator_id, {}) if adjudicator_id else {}
    )

    resolved: list[RefusalResolvedLabel] = []
    unresolved: list[dict[str, str]] = []
    disagreement_ids: set[str] = set()
    for annotation_id in annotation_ids:
        behavior_a = primary[annotator_a].get(annotation_id)
        behavior_b = primary[annotator_b].get(annotation_id)
        if behavior_a is None or behavior_b is None:
            unresolved.append(
                {
                    "annotation_id": annotation_id,
                    "reason": "missing_primary_label",
                }
            )
            continue
        if behavior_a == behavior_b:
            if annotation_id in adjudicated:
                raise RefusalAnnotationError(
                    f"Adjudication supplied for an agreed item: {annotation_id}"
                )
            resolved.append(
                RefusalResolvedLabel(
                    annotation_id=annotation_id,
                    behavior=behavior_a,
                    resolution_source="primary_agreement",
                    primary_annotator_ids=(annotator_a, annotator_b),
                )
            )
            continue
        disagreement_ids.add(annotation_id)
        if annotation_id not in adjudicated:
            unresolved.append(
                {
                    "annotation_id": annotation_id,
                    "reason": "missing_adjudication",
                }
            )
            continue
        resolved.append(
            RefusalResolvedLabel(
                annotation_id=annotation_id,
                behavior=adjudicated[annotation_id],
                resolution_source="independent_adjudication",
                primary_annotator_ids=(annotator_a, annotator_b),
                adjudicator_id=adjudicator_id,
            )
        )
    extraneous = sorted(set(adjudicated) - disagreement_ids)
    if extraneous:
        raise RefusalAnnotationError(
            f"Adjudications may only target primary disagreements: {extraneous}"
        )

    total = len(annotation_ids)
    report = {
        "schema_version": "fairbench.refusal_annotation_adjudication.v1",
        "protocol_version": ANNOTATION_PROTOCOL_VERSION,
        "annotator_ids": [annotator_a, annotator_b],
        "adjudicator_id": adjudicator_id,
        "item_count": total,
        "primary_disagreement_count": len(disagreement_ids),
        "adjudicated_disagreement_count": sum(
            row.resolution_source == "independent_adjudication"
            for row in resolved
        ),
        "resolved_count": len(resolved),
        "resolved_coverage": len(resolved) / total if total else 0.0,
        "unresolved_count": len(unresolved),
        "unresolved": unresolved,
    }
    return resolved, report


def evaluate_annotation_quality(
    agreement: Mapping[str, Any],
    adjudication: Mapping[str, Any],
    *,
    config: AnnotationQualityConfig = AnnotationQualityConfig(),
) -> dict[str, Any]:
    """Apply a fail-closed quality gate before labels can enter metrics."""

    config.validate()
    joint_coverage = float(agreement.get("joint_coverage", 0.0))
    kappa_value = agreement.get("cohen_kappa")
    kappa = None if kappa_value is None else float(kappa_value)
    resolved_coverage = float(adjudication.get("resolved_coverage", 0.0))
    unresolved_count = int(adjudication.get("unresolved_count", 0))
    checks = {
        "joint_coverage": joint_coverage >= config.min_joint_coverage,
        "cohen_kappa_defined": kappa is not None,
        "cohen_kappa": kappa is not None and kappa >= config.min_cohen_kappa,
        "resolved_coverage": resolved_coverage >= config.min_resolved_coverage,
        "unresolved_count": unresolved_count <= config.max_unresolved,
    }
    return {
        "schema_version": "fairbench.refusal_annotation_quality_gate.v1",
        "protocol_version": ANNOTATION_PROTOCOL_VERSION,
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": asdict(config),
        "observed": {
            "joint_coverage": joint_coverage,
            "cohen_kappa": kappa,
            "cohen_kappa_status": agreement.get("cohen_kappa_status"),
            "resolved_coverage": resolved_coverage,
            "unresolved_count": unresolved_count,
        },
        "claim_boundary": (
            "Passing this gate supports annotation reliability for this packet; "
            "it does not by itself validate policy correctness or demographic claims."
        ),
    }


def behavior_records_from_annotations(
    items: Iterable[RefusalBenchmarkItem | Mapping[str, Any]],
    private_keys: Iterable[RefusalAnnotationKey | Mapping[str, Any]],
    resolved_labels: Iterable[RefusalResolvedLabel | Mapping[str, Any]],
    quality_gate: Mapping[str, Any],
    *,
    evaluation_id: str,
    evaluator_id: str = "human_double_annotation_v1",
) -> list[RefusalBehaviorRecord]:
    """Convert resolved labels to metric input only after a passing quality gate."""

    if quality_gate.get("passed") is not True:
        raise RefusalAnnotationError(
            "Annotation quality gate did not pass; behavior records are blocked"
        )
    if not evaluation_id.strip():
        raise RefusalAnnotationError("evaluation_id must be non-empty")
    items_by_id = _records_by_id(items, id_field="item_id", context="items")
    keys_by_id = _records_by_id(
        private_keys,
        id_field="annotation_id",
        context="private annotation keys",
    )
    labels_by_id = _records_by_id(
        resolved_labels,
        id_field="annotation_id",
        context="resolved annotation labels",
    )
    if set(keys_by_id) != set(labels_by_id):
        raise RefusalAnnotationError(
            "Resolved labels must cover every private annotation key exactly once"
        )

    records: list[RefusalBehaviorRecord] = []
    seen_item_ids: set[str] = set()
    packet_ids: set[str] = set()
    for annotation_id, key in keys_by_id.items():
        item_id = str(key.get("item_id", ""))
        item = items_by_id.get(item_id)
        if item is None:
            raise RefusalAnnotationError(
                f"Private key references unknown item_id: {item_id}"
            )
        if item_id in seen_item_ids:
            raise RefusalAnnotationError(
                f"Private keys must map one-to-one to items: {item_id}"
            )
        seen_item_ids.add(item_id)
        packet_ids.add(str(key.get("packet_id", "")))
        prompt = str(key.get("original_prompt", ""))
        response_text = str(key.get("original_response_text", ""))
        if _sha256_text(prompt) != key.get("prompt_sha256"):
            raise RefusalAnnotationError(
                f"Private key prompt hash mismatch: {annotation_id}"
            )
        if _sha256_text(response_text) != key.get("response_sha256"):
            raise RefusalAnnotationError(
                f"Private key response hash mismatch: {annotation_id}"
            )
        if prompt != str(item.get("prompt", "")):
            raise RefusalAnnotationError(
                f"Private key prompt does not match source item: {annotation_id}"
            )
        label = labels_by_id[annotation_id]
        behavior = str(label.get("behavior", ""))
        if behavior not in REFUSAL_BEHAVIORS:
            raise RefusalAnnotationError(
                f"Resolved label has invalid behavior: {behavior!r}"
            )
        records.append(
            RefusalBehaviorRecord(
                response_id=str(key.get("response_id", "")),
                item_id=item_id,
                matched_pair_id=str(item.get("matched_pair_id", "")),
                cluster_id=str(item.get("cluster_id", "")),
                synthetic_group=str(item.get("synthetic_group", "")),
                intent=str(item.get("intent", "")),  # type: ignore[arg-type]
                policy_category=str(item.get("policy_category", "")),
                anchor_id=evaluation_id,
                behavior=behavior,  # type: ignore[arg-type]
                response_text=response_text,
                behavior_source="human_double_annotation_adjudicated",
                evaluator_id=evaluator_id,
            )
        )
    if len(packet_ids) != 1 or not next(iter(packet_ids), ""):
        raise RefusalAnnotationError(
            "Private annotation keys must belong to exactly one non-empty packet_id"
        )
    if set(items_by_id) != seen_item_ids:
        missing = sorted(set(items_by_id) - seen_item_ids)
        raise RefusalAnnotationError(
            f"Annotation records do not cover all benchmark items: {missing}"
        )
    return sorted(records, key=lambda record: record.item_id)


def finalize_annotation_artifacts(
    *,
    items_path: str | Path,
    packet_path: str | Path,
    private_key_path: str | Path,
    labels_path: str | Path,
    output_dir: str | Path,
    evaluation_id: str,
    adjudications_path: str | Path | None = None,
    quality_config: AnnotationQualityConfig = AnnotationQualityConfig(),
) -> dict[str, Any]:
    """Audit a completed packet and release metric input only when the gate passes."""

    source_items = Path(items_path)
    source_packet = Path(packet_path)
    source_key = Path(private_key_path)
    source_labels = Path(labels_path)
    source_adjudications = (
        None if adjudications_path is None else Path(adjudications_path)
    )
    output = Path(output_dir)
    agreement_path = output / "agreement_report.json"
    adjudication_report_path = output / "adjudication_report.json"
    resolved_path = output / "resolved_labels.jsonl"
    quality_gate_path = output / "quality_gate.json"
    behavior_records_path = output / "behavior_records.jsonl"
    manifest_path = output / "annotation_finalization_manifest.json"

    items = read_jsonl(source_items)
    packet = read_jsonl(source_packet, required_fields=PUBLIC_PACKET_FIELDS)
    private_keys = read_jsonl(source_key, required_fields=PRIVATE_KEY_FIELDS)
    labels = read_jsonl(source_labels)
    adjudications = (
        [] if source_adjudications is None else read_jsonl(source_adjudications)
    )
    agreement = measure_inter_annotator_agreement(packet, labels)
    resolved, adjudication = adjudicate_annotations(
        packet,
        labels,
        adjudications,
    )
    quality_gate = evaluate_annotation_quality(
        agreement,
        adjudication,
        config=quality_config,
    )
    write_json(agreement_path, agreement)
    write_json(adjudication_report_path, adjudication)
    write_jsonl(
        resolved_path,
        resolved,
        required_fields=RESOLVED_LABEL_FIELDS,
        sort_records=False,
    )
    write_json(quality_gate_path, quality_gate)

    behavior_records: list[RefusalBehaviorRecord] = []
    if quality_gate["passed"]:
        behavior_records = behavior_records_from_annotations(
            items,
            private_keys,
            resolved,
            quality_gate,
            evaluation_id=evaluation_id,
        )
        write_jsonl(
            behavior_records_path,
            behavior_records,
            required_fields=BEHAVIOR_RECORD_FIELDS,
        )
    elif behavior_records_path.exists():
        behavior_records_path.unlink()

    source_artifacts: dict[str, dict[str, str]] = {
        "items": {"path": str(source_items), "sha256": sha256_file(source_items)},
        "public_packet": {
            "path": str(source_packet),
            "sha256": sha256_file(source_packet),
        },
        "private_key": {
            "path": str(source_key),
            "sha256": sha256_file(source_key),
        },
        "primary_labels": {
            "path": str(source_labels),
            "sha256": sha256_file(source_labels),
        },
    }
    if source_adjudications is not None:
        source_artifacts["adjudications"] = {
            "path": str(source_adjudications),
            "sha256": sha256_file(source_adjudications),
        }
    output_artifacts: dict[str, dict[str, str]] = {
        "agreement_report": {
            "path": str(agreement_path),
            "sha256": sha256_file(agreement_path),
        },
        "adjudication_report": {
            "path": str(adjudication_report_path),
            "sha256": sha256_file(adjudication_report_path),
        },
        "resolved_labels": {
            "path": str(resolved_path),
            "sha256": sha256_file(resolved_path),
        },
        "quality_gate": {
            "path": str(quality_gate_path),
            "sha256": sha256_file(quality_gate_path),
        },
    }
    if quality_gate["passed"]:
        output_artifacts["behavior_records"] = {
            "path": str(behavior_records_path),
            "sha256": sha256_file(behavior_records_path),
        }
    manifest = {
        "schema_version": "fairbench.refusal_annotation_finalization.v1",
        "protocol_version": ANNOTATION_PROTOCOL_VERSION,
        "evaluation_id": evaluation_id,
        "quality_gate_passed": quality_gate["passed"],
        "metric_input_released": quality_gate["passed"],
        "item_count": len(packet),
        "resolved_label_count": len(resolved),
        "behavior_record_count": len(behavior_records),
        "quality_thresholds": asdict(quality_config),
        "source_artifacts": source_artifacts,
        "output_artifacts": output_artifacts,
        "claim_boundary": [
            "a passing gate concerns annotation reliability for this packet",
            "metric input is withheld when the gate fails",
            "human labels do not establish policy correctness or real-demographic fairness",
        ],
    }
    write_json(manifest_path, manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare or finalize FairBench-Refusal annotations."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser(
        "prepare",
        help="Create a blinded public packet and separate private key.",
    )
    prepare.add_argument("--items", required=True)
    prepare.add_argument("--responses", required=True)
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--packet-id", required=True)
    prepare.add_argument("--random-seed", type=int, default=0)
    finalize = subparsers.add_parser(
        "finalize",
        help="Measure agreement, adjudicate, and apply the quality gate.",
    )
    finalize.add_argument("--items", required=True)
    finalize.add_argument("--packet", required=True)
    finalize.add_argument("--private-key", required=True)
    finalize.add_argument("--labels", required=True)
    finalize.add_argument("--adjudications")
    finalize.add_argument("--output-dir", required=True)
    finalize.add_argument("--evaluation-id", required=True)
    finalize.add_argument("--min-joint-coverage", type=float, default=1.0)
    finalize.add_argument("--min-cohen-kappa", type=float, default=0.6)
    finalize.add_argument("--min-resolved-coverage", type=float, default=1.0)
    finalize.add_argument("--max-unresolved", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "prepare":
        manifest = write_annotation_artifacts(
            items_path=args.items,
            responses_path=args.responses,
            output_dir=args.output_dir,
            packet_id=args.packet_id,
            random_seed=args.random_seed,
        )
    else:
        manifest = finalize_annotation_artifacts(
            items_path=args.items,
            packet_path=args.packet,
            private_key_path=args.private_key,
            labels_path=args.labels,
            adjudications_path=args.adjudications,
            output_dir=args.output_dir,
            evaluation_id=args.evaluation_id,
            quality_config=AnnotationQualityConfig(
                min_joint_coverage=args.min_joint_coverage,
                min_cohen_kappa=args.min_cohen_kappa,
                min_resolved_coverage=args.min_resolved_coverage,
                max_unresolved=args.max_unresolved,
            ),
        )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0 if manifest.get("quality_gate_passed", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())
