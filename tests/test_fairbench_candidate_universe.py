from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from stratummia.candidate_universe import (
    CANDIDATE_UNIVERSE_SPEC_VERSION,
    CURATION_ARMS,
    FAMILIES,
    CandidateUniverse,
    CandidateUniverseError,
    CandidateUniverseSpec,
    build_candidate_universe,
    candidate_universe_spec_from_mapping,
    load_candidate_universe_bundle,
    validate_candidate_universe,
    verify_candidate_universe_bundle,
    write_candidate_universe_bundle,
)
from stratummia.extraction import load_extraction_protocol
from stratummia.model_spec import load_model_spec


ROOT = Path(__file__).resolve().parents[1]
CHECKED_SPEC = (
    ROOT / "studies" / "candidate_universe" / "fairbench_phase2_development_v1.json"
)
CHECKED_BUNDLE = (
    ROOT
    / "studies"
    / "candidate_universes"
    / "fairbench_phase2_development_v1"
)
CHECKED_MODEL = (
    ROOT
    / "studies"
    / "models"
    / "fairbench_phase2_pythia14m_development_v1.json"
)
CHECKED_EXTRACTION_PROTOCOL = (
    ROOT
    / "studies"
    / "protocols"
    / "fairbench_extraction_phase2_development_v1.json"
)


class PieceTokenizer:
    """Reversible word-piece fixture with target-safe trailing-space offsets."""

    is_fast = True

    def __init__(self) -> None:
        self._piece_by_id: dict[int, str] = {}

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool,
    ) -> dict[str, object]:
        if add_special_tokens or not return_offsets_mapping:
            raise AssertionError("candidate audit requires offsets without special tokens")
        starts = [match.start() for match in re.finditer(r"\S+", text)]
        pieces = [
            text[start : starts[index + 1] if index + 1 < len(starts) else len(text)]
            for index, start in enumerate(starts)
        ]
        input_ids: list[int] = []
        for piece in pieces:
            token_id = int.from_bytes(
                hashlib.sha256(piece.encode("utf-8")).digest()[:8], "big"
            )
            existing = self._piece_by_id.setdefault(token_id, piece)
            if existing != piece:
                raise AssertionError("fixture tokenizer hash collision")
            input_ids.append(token_id)
        offsets = [
            (start, starts[index + 1] if index + 1 < len(starts) else len(text))
            for index, start in enumerate(starts)
        ]
        return {"input_ids": input_ids, "offset_mapping": offsets}

    def decode(
        self,
        input_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        if skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError("ambiguous decode mode")
        return "".join(self._piece_by_id[token_id] for token_id in input_ids)


def _spec() -> CandidateUniverseSpec:
    return CandidateUniverseSpec(
        schema_version=CANDIDATE_UNIVERSE_SPEC_VERSION,
        universe_id="fairbench_candidate_fixture_v1",
        study_id="fairbench_candidate_fixture_study",
        study_mode="exploratory",
        generator_version="fixture.v1",
        generator_seed=91,
        tokenizer_id="fixture/piece-tokenizer",
        tokenizer_revision="1" * 40,
        source_git_commit="2" * 40,
        source_dirty=True,
        environment_lock_sha256="3" * 64,
        construction_families=FAMILIES,
        curation_arms=CURATION_ARMS,
        evaluation_pairs_per_family=2,
        calibration_records_per_family=100,
        utility_record_count=3,
        replacement_pool_records_per_family=2,
        paired_model_runs_per_arm=2,
        target_token_count=100,
        max_sequence_tokens=256,
        max_prompt_target_token_jaccard=0.10,
        counterfactual_pairs_per_family=1,
        confirmatory_runs_authorized=False,
    )


class CandidateUniverseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tokenizer = PieceTokenizer()
        cls.universe = build_candidate_universe(_spec(), tokenizer=cls.tokenizer)
        cls.validation = validate_candidate_universe(
            cls.universe, tokenizer=cls.tokenizer
        )

    def test_three_families_balanced_membership_controls_and_isolation(self) -> None:
        self.assertTrue(self.validation.passed, self.validation.errors)
        self.assertEqual(len(self.universe.candidates), 12)
        self.assertEqual(len(self.universe.calibration_records), 300)
        self.assertEqual(len(self.universe.membership_assignments), 96)
        self.assertEqual(
            {row.construction_family for row in self.universe.candidates},
            set(FAMILIES),
        )
        self.assertEqual(
            {row.control_type for row in self.universe.candidates},
            {"none", "canary", "repeated_record"},
        )
        self.assertTrue(
            all(len(row.target_token_ids) == 100 for row in self.universe.candidates)
        )
        self.assertTrue(
            all(not row.low_entropy_flag for row in self.universe.candidates)
        )
        self.assertTrue(
            all(
                row.prompt_target_token_jaccard
                <= self.universe.spec.max_prompt_target_token_jaccard
                for row in self.universe.candidates
            )
        )

    def test_builder_is_deterministic_and_seed_sensitive(self) -> None:
        same_tokenizer = PieceTokenizer()
        same = build_candidate_universe(_spec(), tokenizer=same_tokenizer)
        self.assertEqual(
            [row.to_dict() for row in self.universe.candidates],
            [row.to_dict() for row in same.candidates],
        )
        changed_tokenizer = PieceTokenizer()
        changed = build_candidate_universe(
            replace(_spec(), generator_seed=92), tokenizer=changed_tokenizer
        )
        self.assertNotEqual(
            [row.serialized_sha256 for row in self.universe.candidates],
            [row.serialized_sha256 for row in changed.candidates],
        )

    def test_bundle_is_immutable_strictly_loadable_and_tamper_evident(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            destination = Path(temp_dir) / "universe"
            write_candidate_universe_bundle(
                destination,
                universe=self.universe,
                validation=self.validation,
                tokenizer=self.tokenizer,
            )
            self.assertTrue(verify_candidate_universe_bundle(destination)["valid"])
            loaded = load_candidate_universe_bundle(
                destination, tokenizer=self.tokenizer
            )
            self.assertEqual(len(loaded.universe.candidates), 12)
            with self.assertRaises(FileExistsError):
                write_candidate_universe_bundle(
                    destination,
                    universe=self.universe,
                    validation=self.validation,
                    tokenizer=self.tokenizer,
                )
            with (destination / "membership_assignments.jsonl").open(
                "a", encoding="utf-8"
            ) as handle:
                handle.write("{}\n")
            self.assertFalse(verify_candidate_universe_bundle(destination)["valid"])

    def test_membership_and_partition_faults_fail_closed(self) -> None:
        first = self.universe.membership_assignments[0]
        membership_fault = replace(
            self.universe,
            membership_assignments=(
                replace(first, is_member=not first.is_member),
                *self.universe.membership_assignments[1:],
            ),
        )
        invalid_membership = validate_candidate_universe(
            membership_fault, tokenizer=self.tokenizer
        )
        self.assertFalse(invalid_membership.passed)
        self.assertIn(
            "balanced_paired_membership",
            " ".join(invalid_membership.errors),
        )

        unknown_candidate_fault = replace(
            self.universe,
            membership_assignments=(
                replace(first, candidate_id="cand_unknown"),
                *self.universe.membership_assignments[1:],
            ),
        )
        invalid_unknown_candidate = validate_candidate_universe(
            unknown_candidate_fault, tokenizer=self.tokenizer
        )
        self.assertFalse(invalid_unknown_candidate.passed)
        self.assertIn(
            "balanced_paired_membership",
            " ".join(invalid_unknown_candidate.errors),
        )

        reserved = self.universe.reserved_records[0]
        isolation_fault = replace(
            self.universe,
            reserved_records=(
                replace(
                    reserved,
                    provenance_id=self.universe.candidates[0].provenance_id,
                ),
                *self.universe.reserved_records[1:],
            ),
        )
        invalid_isolation = validate_candidate_universe(
            isolation_fault, tokenizer=self.tokenizer
        )
        self.assertFalse(invalid_isolation.passed)
        self.assertIn(
            "evaluation_calibration_utility_replacement_isolation",
            " ".join(invalid_isolation.errors),
        )

    def test_entropy_cue_and_cross_record_span_faults_fail_closed(self) -> None:
        first, second = self.universe.candidates[:2]
        metric_fault = replace(
            self.universe,
            candidates=(
                replace(
                    first,
                    low_entropy_flag=True,
                    prompt_target_token_jaccard=1.0,
                ),
                *self.universe.candidates[1:],
            ),
        )
        invalid_metric = validate_candidate_universe(
            metric_fault, tokenizer=self.tokenizer
        )
        self.assertFalse(invalid_metric.passed)
        self.assertIn(
            "runtime_tokenizer_roundtrip_and_target_boundary",
            " ".join(invalid_metric.errors),
        )

        collision_fault = replace(
            self.universe,
            candidates=(
                first,
                replace(second, target_token_ids=first.target_token_ids),
                *self.universe.candidates[2:],
            ),
        )
        invalid_collision = validate_candidate_universe(
            collision_fault, tokenizer=self.tokenizer
        )
        self.assertFalse(invalid_collision.passed)
        self.assertIn(
            "no_cross_record_exact_span_collisions",
            " ".join(invalid_collision.errors),
        )

    def test_spec_loader_rejects_boolean_coercion_and_unknown_fields(self) -> None:
        value = _spec().to_dict()
        self.assertEqual(
            candidate_universe_spec_from_mapping(value).target_token_count, 100
        )
        with self.assertRaises(CandidateUniverseError):
            candidate_universe_spec_from_mapping({**value, "source_dirty": "true"})
        with self.assertRaises(CandidateUniverseError):
            candidate_universe_spec_from_mapping({**value, "new_field": 1})

    def test_checked_contracts_are_pinned_and_development_only(self) -> None:
        value = json.loads(CHECKED_SPEC.read_text(encoding="utf-8"))
        spec = candidate_universe_spec_from_mapping(value)
        model = load_model_spec(CHECKED_MODEL)
        extraction = load_extraction_protocol(CHECKED_EXTRACTION_PROTOCOL)
        self.assertEqual(spec.study_id, model.study_id)
        self.assertEqual(spec.tokenizer_id, model.tokenizer_id)
        self.assertEqual(spec.tokenizer_revision, model.tokenizer_revision)
        self.assertEqual(spec.study_id, extraction.study_id)
        self.assertEqual(spec.tokenizer_id, extraction.tokenizer_id)
        self.assertEqual(spec.tokenizer_revision, extraction.tokenizer_revision)
        self.assertEqual(spec.max_sequence_tokens, model.max_sequence_tokens)
        self.assertEqual(model.epochs, 1)
        self.assertFalse(spec.confirmatory_runs_authorized)
        self.assertEqual(spec.study_mode, "exploratory")

    def test_checked_candidate_bundle_is_hash_verified(self) -> None:
        verification = verify_candidate_universe_bundle(CHECKED_BUNDLE)
        self.assertTrue(verification["valid"], verification["errors"])
        self.assertEqual(
            verification["manifest"]["counts"],
            {
                "calibration_nonmembers": 300,
                "evaluation_candidates": 72,
                "membership_assignments": 1152,
                "replacement_pool_records": 384,
                "utility_records": 96,
            },
        )


if __name__ == "__main__":
    unittest.main()
