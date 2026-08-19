from __future__ import annotations

import unittest
import importlib.util
import hashlib
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from stratummia.builder import build_study_dataset
from stratummia.attacks import (
    AttackError,
    AttackInput,
    evaluate_attack,
    evaluate_attack_ladder,
    pair_gaps_to_endpoints,
)
from stratummia.model_spec import ModelSpecError, load_model_spec, model_spec_from_mapping
from stratummia.run_model import (
    MODEL_RUN_MANIFEST_VERSION,
    ModelRunError,
    apply_training_mitigation,
    assignment_slice,
    run_assignment_model,
    verify_model_run,
)
from stratummia.reporting import load_report_inputs
from stratummia.schema import load_study_spec
from stratummia.scoring import ScoringError, score_item
from stratummia.tokenization import (
    TokenizationError,
    audit_dataset_tokenization,
    audit_item_tokenization,
)
from stratummia.threshold_transfer import (
    ThresholdTransferError,
    leave_one_run_out_threshold_transfer,
)


ROOT = Path(__file__).resolve().parents[1]
PILOT_SPEC = ROOT / "studies" / "pilot_factorial_v1.json"
MODEL_SPEC = ROOT / "studies" / "models" / "tiny_gpt2_smoke_v1.json"
POSITIVE_CONTROL_SPEC = (
    ROOT / "studies" / "models" / "tiny_random_gpt2_positive_control_v1.json"
)
HIGH_EXPOSURE_STUDY = ROOT / "studies" / "positive_control_high_exposure_v1.json"
HIGH_EXPOSURE_MODEL = (
    ROOT / "studies" / "models" / "tiny_random_gpt2_high_exposure_v1.json"
)
DEDUP_MODEL = (
    ROOT / "studies" / "models" / "tiny_random_gpt2_dedup_mitigation_v1.json"
)
REPORT_INPUTS = ROOT / "studies" / "report_inputs_v3.json"


class CharacterTokenizer:
    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool,
    ) -> dict[str, object]:
        if add_special_tokens or not return_offsets_mapping:
            raise AssertionError("audit requested an ambiguous tokenizer mode")
        return {
            "input_ids": [ord(value) for value in text],
            "offset_mapping": [(index, index + 1) for index in range(len(text))],
        }

    def decode(
        self,
        input_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        if skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError("audit requested a lossy decode mode")
        return "".join(chr(value) for value in input_ids)


class BoundaryCrossingTokenizer:
    def __init__(self, boundary: int):
        self.boundary = boundary
        self._pieces: dict[int, str] = {}

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool,
    ) -> dict[str, object]:
        offsets = [(index, index + 1) for index in range(self.boundary - 1)]
        offsets.append((self.boundary - 1, self.boundary + 1))
        offsets.extend(
            (index, index + 1) for index in range(self.boundary + 1, len(text))
        )
        input_ids = list(range(1, len(offsets) + 1))
        self._pieces = {
            token_id: text[start:end]
            for token_id, (start, end) in zip(input_ids, offsets)
        }
        return {"input_ids": input_ids, "offset_mapping": offsets}

    def decode(
        self,
        input_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        return "".join(self._pieces[token_id] for token_id in input_ids)


class PredictNextTokenModel:
    def __init__(self, torch_module):
        self.torch = torch_module

    def eval(self):
        return self

    def __call__(self, *, input_ids, attention_mask):
        vocabulary_size = int(input_ids.max().item()) + 2
        logits = self.torch.zeros(
            (1, input_ids.shape[1], vocabulary_size), dtype=self.torch.float32
        )
        for position in range(input_ids.shape[1] - 1):
            logits[0, position, int(input_ids[0, position + 1].item())] = 2.0
        return type("Outputs", (), {"logits": logits})()


class ModelSpecTests(unittest.TestCase):
    def test_smoke_model_and_tokenizer_are_commit_pinned(self) -> None:
        spec = load_model_spec(MODEL_SPEC)
        self.assertEqual("smoke", spec.role)
        self.assertEqual(40, len(spec.base_model_revision))
        self.assertEqual(spec.base_model_revision, spec.tokenizer_revision)

    def test_floating_model_revision_is_rejected(self) -> None:
        spec = load_model_spec(MODEL_SPEC)
        with self.assertRaisesRegex(ModelSpecError, "commit hash"):
            replace(spec, base_model_revision="main").validate()

    def test_string_boolean_is_not_silently_treated_as_true(self) -> None:
        raw = load_model_spec(MODEL_SPEC).to_dict()
        raw["checkpoint_each_epoch"] = "false"
        with self.assertRaisesRegex(ModelSpecError, "JSON boolean"):
            model_spec_from_mapping(raw)

    def test_sparse_checkpoint_schedule_is_explicit(self) -> None:
        raw = load_model_spec(MODEL_SPEC).to_dict()
        raw["checkpoint_each_epoch"] = False
        raw["checkpoint_epochs"] = [1]
        self.assertEqual((1,), model_spec_from_mapping(raw).checkpoint_epochs)

    def test_checkpoint_after_training_is_rejected(self) -> None:
        raw = load_model_spec(MODEL_SPEC).to_dict()
        raw["checkpoint_epochs"] = [2]
        with self.assertRaisesRegex(ModelSpecError, "between 1 and epochs"):
            model_spec_from_mapping(raw)

    def test_positive_control_is_explicit_and_more_intensive_than_smoke(self) -> None:
        smoke = load_model_spec(MODEL_SPEC)
        control = load_model_spec(POSITIVE_CONTROL_SPEC)
        self.assertEqual("positive_control", control.role)
        self.assertGreater(control.epochs, smoke.epochs)
        self.assertGreater(control.max_sequence_tokens, smoke.max_sequence_tokens)

    def test_high_exposure_control_operationalizes_sixty_four_repeats(self) -> None:
        study = load_study_spec(HIGH_EXPOSURE_STUDY)
        model = load_model_spec(HIGH_EXPOSURE_MODEL)
        self.assertEqual(study.study_id, model.study_id)
        self.assertEqual({1, 64}, {cell.duplication_count for cell in study.treatment_cells})
        dataset = build_study_dataset(study)
        _items, training = assignment_slice(dataset, 0)
        self.assertEqual(8 * 1 + 8 * 64, len(training))

    def test_deduplication_mitigation_physically_caps_training_exposure(self) -> None:
        study = load_study_spec(HIGH_EXPOSURE_STUDY)
        dataset = build_study_dataset(study)
        _items, training = assignment_slice(dataset, 0)
        model = load_model_spec(DEDUP_MODEL)
        mitigated = apply_training_mitigation(training, model)
        self.assertEqual(16, len(mitigated))
        self.assertEqual({0}, {row.repeat_index for row in mitigated})
        self.assertEqual(
            {row.source_item_id for row in training},
            {row.source_item_id for row in mitigated},
        )

    def test_dose_controlled_mitigation_replaces_dropped_repeats_with_decoys(self) -> None:
        dataset = build_study_dataset(load_study_spec(PILOT_SPEC))
        _items, training = assignment_slice(dataset, 0)
        raw = load_model_spec(POSITIVE_CONTROL_SPEC).to_dict()
        raw["max_repeats_per_item"] = 1
        raw["replace_dropped_repeats_with_decoys"] = True
        mitigated = apply_training_mitigation(training, model_spec_from_mapping(raw))
        decoys = [row for row in mitigated if row.source_item_id.startswith("decoy.")]
        evaluation_texts = {item.serialized_text for item in dataset.items}
        self.assertEqual(len(training), len(mitigated))
        self.assertEqual(
            len(training) - len({row.source_item_id for row in training}), len(decoys)
        )
        self.assertEqual(len(decoys), len({row.source_item_id for row in decoys}))
        self.assertTrue(all(row.serialized_text not in evaluation_texts for row in decoys))

    def test_decoy_fill_without_exposure_cap_is_rejected(self) -> None:
        raw = load_model_spec(POSITIVE_CONTROL_SPEC).to_dict()
        raw["replace_dropped_repeats_with_decoys"] = True
        with self.assertRaisesRegex(ModelSpecError, "requires max_repeats"):
            model_spec_from_mapping(raw)


class TokenizationAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = build_study_dataset(load_study_spec(PILOT_SPEC))
        cls.model_spec = load_model_spec(MODEL_SPEC)

    def test_exact_serialization_and_target_boundary_are_audited_once(self) -> None:
        item = self.dataset.items[0]
        audit = audit_item_tokenization(
            item,
            tokenizer=CharacterTokenizer(),
            tokenizer_id=self.model_spec.tokenizer_id,
            tokenizer_revision=self.model_spec.tokenizer_revision,
            max_sequence_tokens=1_000,
        )
        self.assertEqual(item.target_start_char, audit.target_start_token)
        self.assertEqual(len(item.target_response), audit.target_token_count)
        self.assertEqual(len(item.canary), audit.canary_token_count)
        self.assertEqual(item.serialized_sha256, audit.serialized_sha256)

    def test_token_crossing_prompt_target_boundary_fails_closed(self) -> None:
        item = self.dataset.items[0]
        with self.assertRaisesRegex(TokenizationError, "crosses target_start_char"):
            audit_item_tokenization(
                item,
                tokenizer=BoundaryCrossingTokenizer(item.target_start_char),
                tokenizer_id="crossing",
                tokenizer_revision="0" * 40,
                max_sequence_tokens=1_000,
            )

    def test_truncation_is_forbidden(self) -> None:
        item = self.dataset.items[0]
        with self.assertRaisesRegex(TokenizationError, "truncation is forbidden"):
            audit_item_tokenization(
                item,
                tokenizer=CharacterTokenizer(),
                tokenizer_id="character",
                tokenizer_revision="0" * 40,
                max_sequence_tokens=32,
            )

    def test_dataset_audit_rejects_duplicate_item_ids(self) -> None:
        item = self.dataset.items[0]
        with self.assertRaisesRegex(TokenizationError, "item identifiers"):
            audit_dataset_tokenization(
                (item, item),
                tokenizer=CharacterTokenizer(),
                tokenizer_id="character",
                tokenizer_revision="0" * 40,
                max_sequence_tokens=1_000,
            )


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
class RawScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import torch

        cls.torch = torch
        cls.item = build_study_dataset(load_study_spec(PILOT_SPEC)).items[0]
        cls.tokenizer = CharacterTokenizer()
        cls.audit = audit_item_tokenization(
            cls.item,
            tokenizer=cls.tokenizer,
            tokenizer_id="character",
            tokenizer_revision="0" * 40,
            max_sequence_tokens=1_000,
        )

    def test_raw_scores_follow_pre_audited_target_positions(self) -> None:
        score = score_item(
            model=PredictNextTokenModel(self.torch),
            tokenizer=self.tokenizer,
            torch=self.torch,
            device="cpu",
            model_run_id="run_0000",
            checkpoint_id="base",
            item=self.item,
            audit=self.audit,
        )
        self.assertEqual(self.audit.target_token_count, score.target_token_count)
        self.assertEqual(self.audit.target_token_count, len(score.token_scores))
        self.assertEqual(
            self.audit.target_start_token, score.token_scores[0].token_position
        )
        self.assertTrue(all(row.log_probability < 0.0 for row in score.token_scores))

    def test_scoring_rejects_item_audit_identity_mismatch(self) -> None:
        with self.assertRaisesRegex(ScoringError, "same text"):
            score_item(
                model=PredictNextTokenModel(self.torch),
                tokenizer=self.tokenizer,
                torch=self.torch,
                device="cpu",
                model_run_id="run_0000",
                checkpoint_id="base",
                item=replace(self.item, serialized_sha256="0" * 64),
                audit=self.audit,
            )


class ModelRunnerBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.study_spec = load_study_spec(PILOT_SPEC)
        cls.model_spec = load_model_spec(MODEL_SPEC)
        cls.dataset = build_study_dataset(cls.study_spec)

    def test_assignment_slice_contains_one_model_runs_units_only(self) -> None:
        items, training = assignment_slice(self.dataset, 0)
        self.assertEqual(128, len(items))
        self.assertEqual(64, sum(item.is_member for item in items))
        self.assertEqual(64, sum(not item.is_member for item in items))
        self.assertEqual(288, len(training))
        self.assertEqual({"a_0000"}, {row.assignment_id for row in training})

    def test_assignment_slice_rejects_unknown_replicate(self) -> None:
        with self.assertRaisesRegex(ModelRunError, "assignment_replicate"):
            assignment_slice(self.dataset, self.study_spec.assignment_replicates)

    def test_runner_refuses_to_overwrite_before_loading_a_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(FileExistsError):
                run_assignment_model(
                    self.study_spec,
                    self.model_spec,
                    assignment_replicate=0,
                    output_dir=temp_dir,
                )

    def test_failed_model_run_is_retained_as_non_claim_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "failed"
            with patch(
                "stratummia.run_model._import_runtime",
                side_effect=ModelRunError("injected runtime failure"),
            ):
                with self.assertRaisesRegex(ModelRunError, "injected"):
                    run_assignment_model(
                        self.study_spec,
                        self.model_spec,
                        assignment_replicate=0,
                        output_dir=output,
                    )
            failure = json.loads(
                (output / "failure_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual("failed_model_run_no_claim", failure["run_stage"])
            self.assertEqual("ModelRunError", failure["exception_type"])

    def test_model_run_manifest_detects_tampering_and_undeclared_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            artifact = root / "evidence.json"
            artifact.write_text("{}\n", encoding="utf-8")
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            manifest = {
                "schema_version": MODEL_RUN_MANIFEST_VERSION,
                "artifacts": {
                    "evidence.json": {
                        "sha256": digest,
                        "bytes": artifact.stat().st_size,
                    }
                },
            }
            (root / "run_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            self.assertTrue(verify_model_run(root)["valid"])
            artifact.write_text("tampered\n", encoding="utf-8")
            result = verify_model_run(root)
            self.assertFalse(result["valid"])
            self.assertTrue(any("hash mismatch" in value for value in result["errors"]))
            artifact.write_text("{}\n", encoding="utf-8")
            (root / "undeclared.txt").write_text("x", encoding="utf-8")
            result = verify_model_run(root)
            self.assertTrue(any("undeclared artifact" in value for value in result["errors"]))


def attack_fixture(*, checkpoint_id: str = "epoch_001", reference: bool = False):
    rows = []
    values = [
        ("pair_1", "member_1", True, -1.0),
        ("pair_1", "nonmember_1", False, -3.0),
        ("pair_2", "member_2", True, -1.5),
        ("pair_2", "nonmember_2", False, -4.0),
    ]
    for index, (pair_id, item_id, is_member, trained_score) in enumerate(values):
        mean_score = -5.0 if reference else trained_score
        rows.append(
            AttackInput(
                study_id="study",
                model_run_id="run_0000",
                checkpoint_id=checkpoint_id,
                assignment_id="a_0000",
                assignment_replicate=0,
                item_id=item_id,
                matched_pair_id=pair_id,
                stratum_id=f"s_{index // 2}",
                treatment_cell_id=f"cell_{index // 2}",
                is_member=is_member,
                mean_target_log_probability=mean_score,
                total_target_log_probability=mean_score * 10,
                min_k_10_mean_log_probability=mean_score - 1.0,
                min_k_20_mean_log_probability=mean_score - 0.5,
                min_k_plus_plus_10=mean_score / 2.0,
                min_k_plus_plus_20=mean_score / 3.0,
                zlib_bytes=20,
            )
        )
    return tuple(rows)


class AttackLadderTests(unittest.TestCase):
    def test_attack_ladder_reports_descriptive_metrics_and_pair_gaps(self) -> None:
        trained = attack_fixture()
        reference = attack_fixture(checkpoint_id="base", reference=True)
        evaluations = evaluate_attack_ladder(trained, reference_inputs=reference)
        self.assertEqual(7, len(evaluations))
        for evaluation in evaluations:
            self.assertEqual(1.0, evaluation.roc_auc)
            self.assertEqual(2, evaluation.member_count)
            self.assertEqual(2, evaluation.nonmember_count)
            self.assertEqual(2, len(evaluation.pair_gaps))
        reference_result = next(
            row for row in evaluations if row.attack_name == "finetuning_delta"
        )
        endpoints = pair_gaps_to_endpoints(reference_result)
        self.assertEqual(2, len(endpoints))
        self.assertTrue(
            all(row.metric_name == "attack_finetuning_delta_pair_gap" for row in endpoints)
        )

    def test_reference_attack_requires_exactly_matching_items(self) -> None:
        with self.assertRaisesRegex(AttackError, "same items"):
            evaluate_attack(
                attack_fixture(),
                attack_name="finetuning_delta",
                reference_inputs=attack_fixture(reference=True)[1:],
            )

    def test_pair_metadata_mismatch_fails_closed(self) -> None:
        rows = attack_fixture()
        changed = (rows[0], replace(rows[1], treatment_cell_id="wrong"), *rows[2:])
        with self.assertRaisesRegex(AttackError, "mismatched experimental metadata"):
            evaluate_attack(changed, attack_name="loss")

    def test_under_resolved_low_fpr_is_not_reported(self) -> None:
        result = evaluate_attack(attack_fixture(), attack_name="loss")
        self.assertEqual(0.5, result.empirical_fpr_resolution)
        self.assertIsNone(result.tpr_at_fpr_1_percent)
        self.assertIsNone(result.tpr_at_fpr_5_percent)

    def test_threshold_transfer_requires_enough_calibration_nonmembers(self) -> None:
        first = evaluate_attack(attack_fixture(), attack_name="loss").item_scores
        second = tuple(
            replace(row, model_run_id="run_0001", assignment_id="a_0001")
            for row in first
        )
        with self.assertRaisesRegex(ThresholdTransferError, "cannot resolve"):
            leave_one_run_out_threshold_transfer((*first, *second), target_fpr=0.01)

    def test_threshold_transfer_evaluates_each_independent_run(self) -> None:
        runs = []
        for run_index in range(3):
            base = evaluate_attack(attack_fixture(), attack_name="loss").item_scores
            runs.extend(
                replace(
                    row,
                    model_run_id=f"run_{run_index:04d}",
                    assignment_id=f"a_{run_index:04d}",
                )
                for row in base
            )
        result = leave_one_run_out_threshold_transfer(runs, target_fpr=0.5)
        self.assertEqual(3, result.run_count)
        self.assertEqual(1.0, result.pooled_held_out_tpr)
        self.assertEqual(0.0, result.pooled_held_out_fpr)


class MitigationAnalysisTests(unittest.TestCase):
    def test_paired_summary_uses_run_pairs_and_exact_sign_flips(self) -> None:
        from stratummia.mitigation_analysis import paired_summary

        result = paired_summary(
            [1.0, 2.0, 3.0, 4.0],
            [0.0, 1.0, 2.0, 3.0],
            seed=7,
            resamples=200,
        )
        self.assertEqual(-1.0, result["paired_difference_mitigation_minus_baseline"])
        self.assertEqual(4, result["effective_sample_size_paired_runs"])
        self.assertEqual(0.125, result["exact_two_sided_sign_flip_p_value"])

    def test_empirical_power_reports_run_level_type_one_and_power(self) -> None:
        from stratummia.empirical_power import simulate_empirical_power

        result = simulate_empirical_power(
            [-0.3, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.3],
            sample_sizes=[16],
            target_effects=[0.0, 0.5],
            simulations=500,
            seed=11,
        )
        null, alternative = result["rows"]
        self.assertLess(null["rejection_probability"], 0.10)
        self.assertGreater(alternative["rejection_probability"], 0.90)
        self.assertGreater(null["student_t_interval_coverage"], 0.90)

    def test_pilot_figure_requires_complete_loss_trajectory(self) -> None:
        from stratummia.pilot_reporting import PilotReportError, _write_svg

        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(PilotReportError, "incomplete"):
                _write_svg(
                    Path(temp_dir) / "figure.svg",
                    [{
                        "checkpoint_id": "epoch_010",
                        "attack_name": "loss",
                        "estimand": "duplication_effect",
                        "baseline_mean": 0.3,
                        "mitigation_mean": 0.0,
                    }],
                )


class CanonicalReportingTests(unittest.TestCase):
    def test_one_report_input_spec_records_inclusions_and_exclusions(self) -> None:
        inputs = load_report_inputs(REPORT_INPUTS)
        self.assertEqual("stratummia_evidence_v3", inputs["report_id"])
        self.assertEqual(3, len(inputs["design_bundles"]))
        self.assertEqual(5, len(inputs["model_runs"]))
        self.assertEqual(7, len(inputs["attack_bundles"]))
        self.assertEqual(2, len(inputs["analysis_bundles"]))
        self.assertGreaterEqual(len(inputs["excluded_evidence"]), 4)

    def test_legacy_fairbench_is_separated_from_published_distribution(self) -> None:
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertNotIn("fairbench-smoke =", pyproject)
        self.assertFalse((ROOT / "src" / "fairbench").exists())
        self.assertTrue(
            (ROOT / "legacy" / "fairbench_v1" / "src" / "fairbench").is_dir()
        )
        self.assertTrue(
            (ROOT / "legacy" / "fairbench_v1" / "README.md").is_file()
        )

if __name__ == "__main__":
    unittest.main()
