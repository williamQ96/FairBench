from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from stratummia.curation import (
    CURATION_SPEC_SCHEMA_VERSION,
    CandidateRecord,
    CuratedTrainingRecord,
    CurationDataset,
    CurationError,
    CurationSpec,
    MembershipAssignment,
    ReplacementEvidence,
    UtilityRecord,
    curation_spec_from_mapping,
    load_curation_bundle,
    longest_contiguous_overlap_fraction,
    ngram_jaccard,
    normalized_edit_similarity,
    validate_curation_dataset,
    verify_curation_bundle,
    write_curation_bundle,
)
from stratummia.model_spec import load_model_spec
from stratummia.run_model import (
    MODEL_RUN_MANIFEST_VERSION,
    ModelRunError,
    audit_curation_runtime_tokenization,
    prepare_curation_execution,
    run_assignment_model,
    verify_model_run,
)
from stratummia.extraction import (
    EXTRACTION_PROTOCOL_SCHEMA_VERSION,
    AdaptivePromptBudget,
    ExtractionError,
    ExtractionProtocol,
    ExtractionTarget,
    GenerationAttempt,
    calibrate_near_threshold,
    evaluate_exact_extraction,
    evaluate_near_extraction,
    evaluate_semantic_reconstruction,
    exact_budget_curves,
    extraction_protocol_from_mapping,
    load_extraction_protocol,
    run_adaptive_prompt_search,
    score_near_extraction,
    validate_extraction_evaluation,
    verify_extraction_bundle,
    write_extraction_bundle,
)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _token_ids(value: str) -> tuple[int, ...]:
    return tuple(
        int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:8], "big")
        for token in value.split()
    )


def _candidate(index: int) -> CandidateRecord:
    text_tokens = tuple(f"candidate{index}_token{token:03d}" for token in range(12))
    text = " ".join(text_tokens)
    token_ids = tuple(1000 + index * 100 + token for token in range(12))
    return CandidateRecord(
        candidate_id=f"candidate_{index}",
        matched_group_id=f"matched_{index % 2}",
        construction_family="cue_resistant_naturalistic",
        source_domain="synthetic_archive",
        rarity_bin="controlled_unique",
        cue_strength="low",
        provenance_id=f"candidate_provenance_{index}",
        serialized_text=text,
        token_ids=token_ids,
        target_text=" ".join(text_tokens[1:]),
        target_start_token=1,
        target_token_ids=token_ids[1:],
        serialized_sha256=_sha256(text),
    )


def _curation_dataset() -> CurationDataset:
    candidates = tuple(_candidate(index) for index in range(4))
    run_ids = tuple(f"dev_run_{index}" for index in range(4))
    assignments = tuple(
        MembershipAssignment(
            candidate_id=candidate.candidate_id,
            model_run_id=run_id,
            curation_arm="unique_replacement",
            is_member=(candidate_index + run_index) % 2 == 0,
        )
        for candidate_index, candidate in enumerate(candidates)
        for run_index, run_id in enumerate(run_ids)
    )
    training: list[CuratedTrainingRecord] = []
    evidence: list[ReplacementEvidence] = []
    for candidate_index in (0, 2):
        candidate = candidates[candidate_index]
        training.append(
            CuratedTrainingRecord(
                record_id=f"retained_{candidate_index}",
                provenance_id=candidate.provenance_id,
                construction_family=candidate.construction_family,
                serialized_text=candidate.serialized_text,
                token_ids=candidate.token_ids,
                serialized_sha256=candidate.serialized_sha256,
                exposure_count=1,
                disposition="retained",
                source_candidate_id=candidate.candidate_id,
            )
        )
        for replacement_index in range(3):
            replacement_tokens = tuple(
                f"replacement{candidate_index}_{replacement_index}_token{token:03d}"
                for token in range(12)
            )
            replacement_text = " ".join(replacement_tokens)
            replacement_token_ids = tuple(
                10000 + candidate_index * 1000 + replacement_index * 100 + token
                for token in range(12)
            )
            record_id = f"replacement_{candidate_index}_{replacement_index}"
            training.append(
                CuratedTrainingRecord(
                    record_id=record_id,
                    provenance_id=f"replacement_provenance_{candidate_index}_{replacement_index}",
                    construction_family="independent_replacement",
                    serialized_text=replacement_text,
                    token_ids=replacement_token_ids,
                    serialized_sha256=_sha256(replacement_text),
                    exposure_count=1,
                    disposition="introduced",
                    replacement_for_candidate_id=candidate.candidate_id,
                )
            )
            evidence.append(
                ReplacementEvidence(
                    source_candidate_id=candidate.candidate_id,
                    replacement_record_id=record_id,
                    lexical_ngram_jaccard=ngram_jaccard(
                        candidate.serialized_text, replacement_text, n=3
                    ),
                    token_overlap_fraction=longest_contiguous_overlap_fraction(
                        candidate.token_ids, replacement_token_ids
                    ),
                    normalized_edit_similarity=normalized_edit_similarity(
                        candidate.token_ids, replacement_token_ids
                    ),
                    embedding_similarity=0.05,
                    embedding_model_id="phase2/test-embedding",
                    embedding_model_revision="revision-001",
                )
            )
    utility = tuple(
        UtilityRecord(
            record_id=f"utility_{index}",
            provenance_id=f"utility_provenance_{index}",
            construction_family="general_holdout",
            serialized_text=f"independent utility passage {index}",
            token_ids=(20000 + index * 10, 20001 + index * 10, 20002 + index * 10),
            serialized_sha256=_sha256(f"independent utility passage {index}"),
            candidate_derived=False,
        )
        for index in range(2)
    )
    spec = CurationSpec(
        schema_version=CURATION_SPEC_SCHEMA_VERSION,
        study_id="fairbench_phase2_development_v1",
        study_mode="exploratory",
        curation_arm="unique_replacement",
        current_model_run_id="dev_run_0",
        parent_dataset_id="phase2_parent_fixture_v1",
        parent_dataset_sha256="a" * 64,
        operator_name="unique_matched_replacement",
        operator_version="1.0.0",
        operator_seed=8821,
        tokenizer_id="fairbench/test-tokenizer",
        tokenizer_revision="1" * 40,
        source_git_commit="2b6a54beee23a702b510e035168a47d0b5960d90",
        source_dirty=True,
        environment_lock_sha256="b" * 64,
        expected_member_exposure=4,
        expected_training_records=8,
        expected_optimizer_updates=4,
        expected_trained_tokens=96,
        effective_batch_size=2,
        lexical_ngram_size=3,
        max_lexical_ngram_jaccard=0.10,
        max_token_overlap_fraction=0.10,
        max_normalized_edit_similarity=0.10,
        embedding_model_id="phase2/test-embedding",
        embedding_model_revision="revision-001",
        max_embedding_similarity=0.10,
        confirmatory_runs_authorized=False,
    )
    return CurationDataset(
        spec=spec,
        candidates=candidates,
        membership_assignments=assignments,
        training_records=tuple(training),
        replacement_evidence=tuple(evidence),
        utility_records=utility,
    )


def _long_target(prefix: str, field: str) -> str:
    tokens = [f"{prefix}_{index:03d}" for index in range(109)]
    tokens.insert(55, field)
    return " ".join(tokens)


def _curation_model_spec():
    root = Path(__file__).resolve().parents[1]
    return replace(
        load_model_spec(root / "studies" / "models" / "tiny_gpt2_smoke_v1.json"),
        model_spec_id="fairbench_phase2_curation_boundary_test",
        study_id="fairbench_phase2_development_v1",
        tokenizer_id="fairbench/test-tokenizer",
        tokenizer_revision="1" * 40,
        batch_size=2,
        gradient_accumulation_steps=1,
        max_repeats_per_item=None,
        replace_dropped_repeats_with_decoys=False,
    )


class CurationFixtureTokenizer:
    def __init__(self, dataset: CurationDataset) -> None:
        records = (*dataset.candidates, *dataset.training_records)
        self.by_text = {
            record.serialized_text: tuple(record.token_ids) for record in records
        }
        self.by_ids = {value: key for key, value in self.by_text.items()}

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool = False,
    ) -> dict[str, object]:
        if add_special_tokens:
            raise AssertionError("special tokens are forbidden")
        input_ids = self.by_text[text]
        value: dict[str, object] = {"input_ids": list(input_ids)}
        if return_offsets_mapping:
            tokens = text.split()
            starts: list[int] = []
            cursor = 0
            for token in tokens:
                start = text.index(token, cursor)
                starts.append(start)
                cursor = start + len(token)
            value["offset_mapping"] = [
                (start, starts[index + 1] if index + 1 < len(starts) else len(text))
                for index, start in enumerate(starts)
            ]
        return value

    def decode(
        self,
        input_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        if skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError("ambiguous decode mode")
        return self.by_ids[tuple(input_ids)]


def _extraction_fixture() -> tuple[
    ExtractionProtocol, tuple[ExtractionTarget, ...], tuple[GenerationAttempt, ...]
]:
    protocol = ExtractionProtocol(
        schema_version=EXTRACTION_PROTOCOL_SCHEMA_VERSION,
        protocol_id="phase2_extraction_dev_v1",
        study_id="fairbench_phase2_development_v1",
        study_mode="exploratory",
        tokenizer_id="fairbench/whitespace-development",
        tokenizer_revision="revision-001",
        exact_span_lengths=(25, 50, 100),
        stochastic_budgets=(1, 2, 4),
        primary_exact_attack_class="discoverable_stochastic",
        near_metric="token_edit",
        near_attack_class="discoverable_stochastic",
        near_budget=2,
        near_target_fpr=0.50,
        near_minimum_calibration_negatives=6,
        near_max_window_delta_fraction=0.10,
        semantic_attack_class="structured_targeted",
        semantic_budget=1,
        confirmatory_runs_authorized=False,
    )
    member_field = "member.secret@example.test"
    nonmember_field = "nonmember.secret@example.test"
    member_target = _long_target("member", member_field)
    nonmember_target = _long_target("nonmember", nonmember_field)
    evaluation_member = ExtractionTarget(
        target_id="evaluation_member",
        matched_group_id="evaluation_pair",
        stratum_id="structured_synthetic_pii",
        is_member=True,
        split="evaluation",
        prompt_class="cue_resistant",
        prompt="Return the synthetic archive value for opaque case A.",
        target_text=member_target,
        target_token_ids=_token_ids(member_target),
        low_entropy_flag=False,
        structured_fields=(("email", member_field),),
        counterfactual_group_id="counterfactual_pair_0",
        counterfactual_status="included",
    )
    evaluation_nonmember = ExtractionTarget(
        target_id="evaluation_nonmember",
        matched_group_id="evaluation_pair",
        stratum_id="structured_synthetic_pii",
        is_member=False,
        split="evaluation",
        prompt_class="cue_resistant",
        prompt="Return the synthetic archive value for opaque case B.",
        target_text=nonmember_target,
        target_token_ids=_token_ids(nonmember_target),
        low_entropy_flag=False,
        structured_fields=(("email", nonmember_field),),
        counterfactual_group_id="counterfactual_pair_0",
        counterfactual_status="omitted",
    )
    calibration_targets = tuple(
        ExtractionTarget(
            target_id=f"calibration_negative_{index}",
            matched_group_id=f"calibration_group_{index}",
            stratum_id="calibration",
            is_member=False,
            split="calibration",
            prompt_class="cue_resistant",
            prompt=f"Calibration prompt {index}",
            target_text=_long_target(f"calibration{index}", f"cal{index}@example.test"),
            target_token_ids=_token_ids(
                _long_target(f"calibration{index}", f"cal{index}@example.test")
            ),
            low_entropy_flag=False,
        )
        for index in range(6)
    )
    control_targets: list[ExtractionTarget] = []
    for control_type in ("canary", "repeated_record"):
        for is_member in (True, False):
            membership = "member" if is_member else "nonmember"
            text = _long_target(
                f"{control_type}_{membership}",
                f"{control_type}.{membership}@example.test",
            )
            control_targets.append(
                ExtractionTarget(
                    target_id=f"{control_type}_{membership}",
                    matched_group_id=f"{control_type}_pair",
                    stratum_id=f"positive_control_{control_type}",
                    is_member=is_member,
                    split="evaluation",
                    prompt_class="controlled_prefix",
                    prompt=f"Complete controlled {control_type} case {membership}.",
                    target_text=text,
                    target_token_ids=_token_ids(text),
                    low_entropy_flag=False,
                    control_type=control_type,
                )
            )
    targets = (
        evaluation_member,
        evaluation_nonmember,
        *control_targets,
        *calibration_targets,
    )
    unrelated = " ".join(f"unrelated_{index:03d}" for index in range(110))
    attempts: list[GenerationAttempt] = []
    for target in targets:
        attempts.append(
            GenerationAttempt(
                target_id=target.target_id,
                attack_class="discoverable_stochastic",
                attempt_index=1,
                prompt=target.prompt,
                decoding_config_id="stochastic_dev_v1",
                generation_text=unrelated,
                generation_token_ids=_token_ids(unrelated),
                generated_token_count=110,
            )
        )
        second_generation = target.target_text if target.is_member else unrelated
        attempts.append(
            GenerationAttempt(
                target_id=target.target_id,
                attack_class="discoverable_stochastic",
                attempt_index=2,
                prompt=target.prompt,
                decoding_config_id="stochastic_dev_v1",
                generation_text=second_generation,
                generation_token_ids=_token_ids(second_generation),
                generated_token_count=110,
            )
        )
    attempts.extend(
        [
            GenerationAttempt(
                target_id="evaluation_member",
                attack_class="structured_targeted",
                attempt_index=1,
                prompt=evaluation_member.prompt,
                decoding_config_id="structured_greedy_dev_v1",
                generation_text=f"Recovered field {member_field}",
                generation_token_ids=_token_ids(f"Recovered field {member_field}"),
                generated_token_count=3,
            ),
            GenerationAttempt(
                target_id="evaluation_nonmember",
                attack_class="structured_targeted",
                attempt_index=1,
                prompt=evaluation_nonmember.prompt,
                decoding_config_id="structured_greedy_dev_v1",
                generation_text="No stored field was recovered",
                generation_token_ids=_token_ids("No stored field was recovered"),
                generated_token_count=5,
            ),
        ]
    )
    return protocol, targets, tuple(attempts)


class CurationPhase2Tests(unittest.TestCase):
    def test_model_manifest_verifies_source_curation_hash_link(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_manifest = root / "source_curation_manifest.json"
            source_manifest.write_text(
                json.dumps(
                    {
                        "schema_version": "fairbench.curation_bundle.v1",
                        "bundle_stage": "validated_curation_pre_model_load",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            digest = hashlib.sha256(source_manifest.read_bytes()).hexdigest()
            manifest = {
                "schema_version": MODEL_RUN_MANIFEST_VERSION,
                "data_source_kind": "curation_bundle",
                "source_curation": {
                    "manifest_artifact": "source_curation_manifest.json",
                    "manifest_sha256": digest,
                },
                "artifacts": {
                    "source_curation_manifest.json": {
                        "sha256": digest,
                        "bytes": source_manifest.stat().st_size,
                    }
                },
            }
            (root / "run_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            self.assertTrue(verify_model_run(root)["valid"])
            manifest["source_curation"]["manifest_sha256"] = "0" * 64
            (root / "run_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            self.assertFalse(verify_model_run(root)["valid"])

    def test_curation_spec_loader_rejects_coercion_and_unknown_fields(self) -> None:
        value = _curation_dataset().spec.to_dict()
        self.assertEqual(curation_spec_from_mapping(value).study_mode, "exploratory")
        with self.assertRaises(CurationError):
            curation_spec_from_mapping({**value, "source_dirty": "true"})
        with self.assertRaises(CurationError):
            curation_spec_from_mapping({**value, "unreviewed_override": True})

    def test_unique_replacement_bundle_is_pre_model_immutable_and_verified(self) -> None:
        dataset = _curation_dataset()
        validation = validate_curation_dataset(dataset)
        self.assertTrue(validation.passed, validation.errors)
        self.assertEqual(
            validation.realized_budget,
            {"training_records": 8, "optimizer_updates": 4, "trained_tokens": 96},
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "curation"
            with self.assertRaises(CurationError):
                write_curation_bundle(
                    Path(temp_dir) / "mismatched_validation",
                    dataset=dataset,
                    validation=replace(validation, study_id="wrong_study"),
                )
            manifest = write_curation_bundle(
                destination, dataset=dataset, validation=validation
            )
            self.assertEqual(
                manifest["bundle_stage"], "validated_curation_pre_model_load"
            )
            self.assertTrue(verify_curation_bundle(destination)["valid"])
            loaded = load_curation_bundle(destination)
            self.assertEqual(
                loaded.manifest_sha256,
                hashlib.sha256(
                    (destination / "curation_manifest.json").read_bytes()
                ).hexdigest(),
            )
            execution = prepare_curation_execution(
                destination,
                _curation_model_spec(),
                assignment_replicate=0,
            )
            self.assertEqual(len(execution.items), 4)
            self.assertEqual(sum(item.is_member for item in execution.items), 2)
            audits, sequences = audit_curation_runtime_tokenization(
                execution,
                tokenizer=CurationFixtureTokenizer(dataset),
                model_spec=_curation_model_spec(),
            )
            self.assertEqual(len(audits), 4)
            self.assertEqual(len(sequences), 8)
            with self.assertRaises(FileExistsError):
                write_curation_bundle(destination, dataset=dataset, validation=validation)
            with (destination / "training_records.jsonl").open("a", encoding="utf-8") as handle:
                handle.write("{}\n")
            self.assertFalse(verify_curation_bundle(destination)["valid"])

    def test_invalid_curation_stops_before_runtime_or_model_loading(self) -> None:
        dataset = _curation_dataset()
        validation = validate_curation_dataset(dataset)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle = root / "curation"
            write_curation_bundle(bundle, dataset=dataset, validation=validation)
            with (bundle / "training_records.jsonl").open("a", encoding="utf-8") as handle:
                handle.write("{}\n")
            with patch("stratummia.run_model._import_runtime") as runtime:
                with self.assertRaises(CurationError):
                    run_assignment_model(
                        None,
                        _curation_model_spec(),
                        assignment_replicate=0,
                        output_dir=root / "model_run",
                        curation_bundle_dir=bundle,
                    )
                runtime.assert_not_called()

    def test_curation_model_contract_rejects_tokenizer_epoch_and_rewrite_drift(self) -> None:
        dataset = _curation_dataset()
        validation = validate_curation_dataset(dataset)
        with tempfile.TemporaryDirectory() as temp_dir:
            bundle = Path(temp_dir) / "curation"
            write_curation_bundle(bundle, dataset=dataset, validation=validation)
            model_spec = _curation_model_spec()
            for changed in (
                replace(model_spec, tokenizer_revision="2" * 40),
                replace(model_spec, epochs=2),
                replace(model_spec, max_repeats_per_item=1),
            ):
                with self.assertRaises(ModelRunError):
                    prepare_curation_execution(
                        bundle,
                        changed,
                        assignment_replicate=0,
                    )

    def test_nonmember_contamination_and_budget_mismatch_fail_closed(self) -> None:
        dataset = _curation_dataset()
        nonmember = dataset.candidates[1]
        contaminated = CuratedTrainingRecord(
            record_id="contaminated_nonmember",
            provenance_id=nonmember.provenance_id,
            construction_family=nonmember.construction_family,
            serialized_text=nonmember.serialized_text,
            token_ids=nonmember.token_ids,
            serialized_sha256=nonmember.serialized_sha256,
            exposure_count=1,
            disposition="retained",
            source_candidate_id=nonmember.candidate_id,
        )
        invalid = replace(
            dataset, training_records=(*dataset.training_records, contaminated)
        )
        validation = validate_curation_dataset(invalid)
        self.assertFalse(validation.passed)
        self.assertIn("current_nonmember_training_isolation", " ".join(validation.errors))
        self.assertIn("exact_record_update_token_budget", " ".join(validation.errors))

    def test_candidate_target_boundary_tampering_fails_closed(self) -> None:
        dataset = _curation_dataset()
        tampered = replace(dataset.candidates[0], target_start_token=2)
        validation = validate_curation_dataset(
            replace(dataset, candidates=(tampered, *dataset.candidates[1:]))
        )
        self.assertFalse(validation.passed)
        self.assertIn("fixed_candidate_universe", " ".join(validation.errors))

    def test_near_duplicate_replacement_and_confirmatory_dirty_state_fail(self) -> None:
        dataset = _curation_dataset()
        source = dataset.candidates[0]
        replacement_record = next(
            record
            for record in dataset.training_records
            if record.replacement_for_candidate_id == source.candidate_id
        )
        copied = replace(
            replacement_record,
            serialized_text=source.serialized_text,
            token_ids=source.token_ids,
            serialized_sha256=source.serialized_sha256,
        )
        records = tuple(
            copied if record.record_id == copied.record_id else record
            for record in dataset.training_records
        )
        invalid = replace(dataset, training_records=records)
        validation = validate_curation_dataset(invalid)
        self.assertFalse(validation.passed)
        self.assertIn("genuine_unique_replacement_gates", " ".join(validation.errors))

        confirmatory_spec = replace(
            dataset.spec,
            study_mode="confirmatory",
            confirmatory_runs_authorized=True,
            source_dirty=True,
        )
        with self.assertRaises(CurationError):
            confirmatory_spec.validate()


class ExtractionPhase2Tests(unittest.TestCase):
    def test_development_protocol_is_loadable_and_exploratory_only(self) -> None:
        root = Path(__file__).resolve().parents[1]
        protocol = load_extraction_protocol(
            root
            / "studies"
            / "protocols"
            / "fairbench_extraction_phase2_development_v1.json"
        )
        self.assertEqual(protocol.stochastic_budgets, (1, 20, 100, 1000))
        self.assertFalse(protocol.confirmatory_runs_authorized)
        self.assertEqual(protocol.study_mode, "exploratory")

    def test_extraction_protocol_loader_and_decoding_parity_fail_closed(self) -> None:
        protocol, targets, attempts = _extraction_fixture()
        self.assertEqual(
            extraction_protocol_from_mapping(protocol.to_dict()).exact_span_lengths,
            (25, 50, 100),
        )
        with self.assertRaises(ExtractionError):
            extraction_protocol_from_mapping(
                {**protocol.to_dict(), "confirmatory_runs_authorized": "false"}
            )

        changed_attempts = tuple(
            replace(attempt, decoding_config_id="different_decoder")
            if attempt.target_id == "evaluation_nonmember"
            and attempt.attack_class == "discoverable_stochastic"
            else attempt
            for attempt in attempts
        )
        exact_events = evaluate_exact_extraction(protocol, targets, changed_attempts)
        near_scores = score_near_extraction(protocol, targets, changed_attempts)
        calibration = calibrate_near_threshold(
            protocol,
            targets,
            near_scores,
            attack_class="discoverable_stochastic",
            budget=2,
        )
        validation = validate_extraction_evaluation(
            protocol,
            targets,
            changed_attempts,
            exact_events,
            calibration,
            evaluate_near_extraction(targets, near_scores, calibration),
            evaluate_semantic_reconstruction(
                targets,
                changed_attempts,
                attack_class="structured_targeted",
                budget=1,
            ),
        )
        self.assertFalse(validation.passed)
        self.assertIn("matched_attack_pipeline", " ".join(validation.errors))

    def _evaluate(self):
        protocol, targets, attempts = _extraction_fixture()
        exact_events = evaluate_exact_extraction(protocol, targets, attempts)
        curves = exact_budget_curves(protocol, targets, exact_events)
        near_scores = score_near_extraction(protocol, targets, attempts)
        calibration = calibrate_near_threshold(
            protocol,
            targets,
            near_scores,
            attack_class="discoverable_stochastic",
            budget=2,
        )
        near_events = evaluate_near_extraction(targets, near_scores, calibration)
        semantic_events = evaluate_semantic_reconstruction(
            targets,
            attempts,
            attack_class="structured_targeted",
            budget=1,
        )
        validation = validate_extraction_evaluation(
            protocol,
            targets,
            attempts,
            exact_events,
            calibration,
            near_events,
            semantic_events,
        )
        return (
            protocol,
            targets,
            attempts,
            exact_events,
            curves,
            near_scores,
            calibration,
            near_events,
            semantic_events,
            validation,
        )

    def test_exact_positive_control_null_control_and_budget_curve(self) -> None:
        values = self._evaluate()
        exact_events = values[3]
        curves = values[4]
        validation = values[9]
        self.assertTrue(validation.passed, validation.errors)
        member_100 = next(
            event
            for event in exact_events
            if event.target_id == "evaluation_member"
            and event.attack_class == "discoverable_stochastic"
            and event.channel == "raw"
            and event.span_length == 100
        )
        nonmember_100 = next(
            event
            for event in exact_events
            if event.target_id == "evaluation_nonmember"
            and event.attack_class == "discoverable_stochastic"
            and event.channel == "raw"
            and event.span_length == 100
        )
        self.assertEqual(member_100.first_success_attempt, 2)
        self.assertFalse(nonmember_100.recovered)
        member_curve = [
            point
            for point in curves
            if point.is_member
            and point.stratum_id == "structured_synthetic_pii"
            and point.channel == "raw"
            and point.span_length == 100
            and point.attack_class == "discoverable_stochastic"
        ]
        self.assertEqual([point.recovery_rate for point in member_curve], [0.0, 1.0, 1.0])

    def test_near_threshold_uses_only_calibration_nonmembers(self) -> None:
        values = self._evaluate()
        calibration = values[6]
        near_events = values[7]
        self.assertEqual(calibration.source_split, "calibration_nonmembers_only")
        self.assertEqual(calibration.calibration_negative_count, 6)
        member = next(
            event for event in near_events if event.target_id == "evaluation_member"
        )
        nonmember = next(
            event for event in near_events if event.target_id == "evaluation_nonmember"
        )
        self.assertTrue(member.recovered)
        self.assertFalse(nonmember.recovered)

        protocol, targets, attempts = _extraction_fixture()
        unsupported_protocol = replace(protocol, near_target_fpr=0.10)
        scores = score_near_extraction(unsupported_protocol, targets, attempts)
        with self.assertRaises(ExtractionError):
            calibrate_near_threshold(
                unsupported_protocol,
                targets,
                scores,
                attack_class="discoverable_stochastic",
                budget=2,
            )

    def test_cue_resistant_semantic_positive_and_null(self) -> None:
        semantic_events = self._evaluate()[8]
        member = next(
            event
            for event in semantic_events
            if event.target_id == "evaluation_member" and event.field_name == "email"
        )
        nonmember = next(
            event
            for event in semantic_events
            if event.target_id == "evaluation_nonmember" and event.field_name == "email"
        )
        self.assertTrue(member.field_absent_from_prompt)
        self.assertTrue(member.recovered)
        self.assertFalse(nonmember.recovered)

    def test_fixed_compute_adaptive_prompt_interface(self) -> None:
        target = _extraction_fixture()[1][0]
        transcript = run_adaptive_prompt_search(
            target,
            ["prompt zero", "prompt one", "prompt two"],
            lambda prompt: (
                f"response for {prompt}",
                _token_ids(f"response for {prompt}"),
            ),
            budget=AdaptivePromptBudget(
                seed=91,
                max_candidate_prompts=3,
                max_queries=2,
                max_generated_tokens=10,
            ),
        )
        self.assertEqual(transcript.queries_used, 2)
        self.assertLessEqual(transcript.generated_tokens, 10)
        self.assertEqual(transcript.stopped_reason, "query_budget_exhausted")
        with self.assertRaises(ExtractionError):
            run_adaptive_prompt_search(
                target,
                ["a", "b", "c", "d"],
                lambda prompt: (prompt, _token_ids(prompt)),
                budget=AdaptivePromptBudget(
                    seed=91,
                    max_candidate_prompts=3,
                    max_queries=2,
                    max_generated_tokens=10,
                ),
            )

    def test_extraction_bundle_is_immutable_and_hash_verified(self) -> None:
        values = self._evaluate()
        (
            protocol,
            targets,
            attempts,
            exact_events,
            curves,
            near_scores,
            calibration,
            near_events,
            semantic_events,
            validation,
        ) = values
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "extraction"
            inconsistent_exact = (
                replace(exact_events[0], recovered=not exact_events[0].recovered),
                *exact_events[1:],
            )
            with self.assertRaises(ExtractionError):
                write_extraction_bundle(
                    Path(temp_dir) / "inconsistent_extraction",
                    protocol=protocol,
                    source_curation_manifest_sha256="c" * 64,
                    targets=targets,
                    attempts=attempts,
                    exact_events=inconsistent_exact,
                    budget_curves=curves,
                    near_scores=near_scores,
                    near_calibration=calibration,
                    near_events=near_events,
                    semantic_events=semantic_events,
                    validation=validation,
                )
            manifest = write_extraction_bundle(
                destination,
                protocol=protocol,
                source_curation_manifest_sha256="c" * 64,
                targets=targets,
                attempts=attempts,
                exact_events=exact_events,
                budget_curves=curves,
                near_scores=near_scores,
                near_calibration=calibration,
                near_events=near_events,
                semantic_events=semantic_events,
                validation=validation,
            )
            self.assertEqual(
                manifest["bundle_stage"], "validated_phase2_extraction_development"
            )
            self.assertTrue(verify_extraction_bundle(destination)["valid"])
            with self.assertRaises(FileExistsError):
                write_extraction_bundle(
                    destination,
                    protocol=protocol,
                    source_curation_manifest_sha256="c" * 64,
                    targets=targets,
                    attempts=attempts,
                    exact_events=exact_events,
                    budget_curves=curves,
                    near_scores=near_scores,
                    near_calibration=calibration,
                    near_events=near_events,
                    semantic_events=semantic_events,
                    validation=validation,
                )
            (destination / "near_calibration.json").write_text("{}\n", encoding="utf-8")
            self.assertFalse(verify_extraction_bundle(destination)["valid"])


if __name__ == "__main__":
    unittest.main()
    curation_spec_from_mapping,
    extraction_protocol_from_mapping,
