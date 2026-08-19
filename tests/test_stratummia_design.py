from __future__ import annotations

import json
import io
import random
import tempfile
import unittest
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from contextlib import redirect_stdout

from stratummia.build_study import main as build_study_main
from stratummia.analysis import (
    ENDPOINT_SCHEMA_VERSION,
    AnalysisError,
    EndpointRecord,
    estimate_factor_effect,
    restricted_randomization_test,
    student_t_cdf,
    student_t_interval,
    student_t_quantile,
)
from stratummia.analysis_plan import load_analysis_plan, validate_plan_for_study
from stratummia.builder import StudyDataset, build_assignments, build_study_dataset
from stratummia.bundle import verify_design_bundle, write_design_bundle
from stratummia.schema import (
    STUDY_SCHEMA_VERSION,
    StudySpec,
    StudySpecError,
    TreatmentCell,
    load_study_spec,
)
from stratummia.validation import validate_study_dataset
from stratummia.power import minimum_blocked_assignment_count, normal_approximate_power
from stratummia.run_analysis import AnalysisBundleError, run_analysis_bundle
from stratummia.calibration import run_statistical_calibration


ROOT = Path(__file__).resolve().parents[1]
PILOT_SPEC = ROOT / "studies" / "pilot_factorial_v1.json"
CONFIRMATORY_DRAFT = ROOT / "studies" / "factorial_confirmatory_draft_v1.json"
ANALYSIS_PLAN = (
    ROOT / "studies" / "analysis_plans" / "factorial_confirmatory_draft_v1.json"
)


class StudySpecTests(unittest.TestCase):
    def test_pilot_spec_is_versioned_and_explicitly_exploratory(self) -> None:
        spec = load_study_spec(PILOT_SPEC)
        self.assertEqual(STUDY_SCHEMA_VERSION, spec.schema_version)
        self.assertEqual("exploratory", spec.study_mode)
        self.assertEqual(16, spec.stratum_count)
        self.assertEqual(16, spec.assignment_replicates)

    def test_incomplete_rotation_is_rejected(self) -> None:
        cells = (
            TreatmentCell("baseline", 1, 32, 0.0, 24),
            TreatmentCell("duplicated", 8, 32, 0.0, 24),
            TreatmentCell("long", 1, 32, 0.0, 40),
        )
        spec = StudySpec(
            schema_version=STUDY_SCHEMA_VERSION,
            study_id="bad_rotation",
            study_mode="exploratory",
            assignment_seed=1,
            data_seed=2,
            assignment_replicates=4,
            items_per_stratum=2,
            scenario_types=("scenario",),
            treatment_cells=cells,
        )
        with self.assertRaisesRegex(StudySpecError, "multiple"):
            spec.validate()


class FactorialBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = load_study_spec(PILOT_SPEC)
        self.dataset = build_study_dataset(self.spec)

    def test_every_persistent_stratum_receives_every_treatment_once(self) -> None:
        counts: dict[str, Counter[str]] = defaultdict(Counter)
        for row in self.dataset.assignments:
            counts[row.stratum_id][row.treatment_cell_id] += 1
        expected = {cell.cell_id for cell in self.spec.treatment_cells}
        self.assertEqual(self.spec.stratum_count, len(counts))
        for observed in counts.values():
            self.assertEqual(expected, set(observed))
            self.assertEqual({1}, set(observed.values()))

    def test_treatment_follows_assignment_not_persistent_stratum(self) -> None:
        by_assignment = defaultdict(dict)
        for row in self.dataset.assignments:
            by_assignment[row.assignment_id][row.treatment_cell_id] = row.stratum_id
        baseline_strata = {
            mapping["dup1_entropy32_noise0p0_words24"]
            for mapping in by_assignment.values()
        }
        duplicated_strata = {
            mapping["dup8_entropy32_noise0p0_words24"]
            for mapping in by_assignment.values()
        }
        self.assertEqual(self.spec.stratum_count, len(baseline_strata))
        self.assertEqual(self.spec.stratum_count, len(duplicated_strata))

    def test_all_declared_treatments_are_realized_in_serialized_data(self) -> None:
        member_by_cell = defaultdict(list)
        for item in self.dataset.items:
            if item.is_member:
                member_by_cell[item.treatment_cell_id].append(item)
        signatures = {}
        for cell_id, items in member_by_cell.items():
            signatures[cell_id] = {
                (
                    item.duplication_count,
                    len(item.canary.removeprefix("SMC-")) * 4,
                    item.applied_noise_token_count,
                    len(item.target_response.split()),
                )
                for item in items
            }
        self.assertTrue(all(len(value) == 1 for value in signatures.values()))
        self.assertEqual(len(signatures), len({next(iter(v)) for v in signatures.values()}))
        baseline = "dup1_entropy32_noise0p0_words24"
        self.assertNotEqual(signatures[baseline], signatures["dup8_entropy32_noise0p0_words24"])
        self.assertNotEqual(signatures[baseline], signatures["dup1_entropy64_noise0p0_words24"])
        self.assertNotEqual(signatures[baseline], signatures["dup1_entropy32_noise0p25_words24"])
        self.assertNotEqual(signatures[baseline], signatures["dup1_entropy32_noise0p0_words40"])

    def test_target_boundary_is_identical_for_training_and_scoring(self) -> None:
        for item in self.dataset.items:
            self.assertEqual("\n", item.serialized_text[len(item.prompt) : item.target_start_char])
            self.assertEqual(item.target_response, item.serialized_text[item.target_start_char :])

    def test_nonmembers_are_never_materialized_as_training_records(self) -> None:
        nonmember_ids = {item.item_id for item in self.dataset.items if not item.is_member}
        training_ids = {row.source_item_id for row in self.dataset.training_records}
        self.assertFalse(training_ids & nonmember_ids)
        expected_counts = {
            item.item_id: item.duplication_count
            for item in self.dataset.items
            if item.is_member
        }
        self.assertEqual(expected_counts, Counter(row.source_item_id for row in self.dataset.training_records))

    def test_builder_is_deterministic_and_seed_sensitive(self) -> None:
        repeated = build_study_dataset(self.spec)
        self.assertEqual(self.dataset.assignments, repeated.assignments)
        self.assertEqual(self.dataset.items, repeated.items)
        changed = build_study_dataset(replace(self.spec, assignment_seed=self.spec.assignment_seed + 1))
        self.assertEqual(
            {row.stratum_id for row in self.dataset.assignments},
            {row.stratum_id for row in changed.assignments},
        )
        self.assertNotEqual(
            {
                (row.assignment_replicate, row.stratum_id): row.treatment_cell_id
                for row in self.dataset.assignments
            },
            {
                (row.assignment_replicate, row.stratum_id): row.treatment_cell_id
                for row in changed.assignments
            },
        )
        validation = validate_study_dataset(changed)
        self.assertTrue(validation.passed, validation.errors)

    def test_each_randomized_assignment_contains_every_treatment(self) -> None:
        by_assignment: dict[int, set[str]] = defaultdict(set)
        for row in self.dataset.assignments:
            by_assignment[row.assignment_replicate].add(row.treatment_cell_id)
            self.assertEqual(
                "seeded_randomized_balanced_latin_square", row.assignment_method
            )
        expected = {cell.cell_id for cell in self.spec.treatment_cells}
        self.assertEqual(
            {replicate: expected for replicate in range(self.spec.assignment_replicates)},
            by_assignment,
        )


class DesignValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = build_study_dataset(load_study_spec(PILOT_SPEC))

    def test_valid_pilot_passes_all_design_checks(self) -> None:
        result = validate_study_dataset(self.dataset)
        self.assertTrue(result.passed, result.errors)
        self.assertGreaterEqual(len(result.checks), 12)
        self.assertEqual(1, len(result.warnings))
        self.assertIn("exploratory", result.warnings[0])

    def test_training_contamination_fails_closed(self) -> None:
        nonmember = next(item for item in self.dataset.items if not item.is_member)
        contaminated = replace(
            self.dataset,
            training_records=(
                *self.dataset.training_records,
                replace(
                    self.dataset.training_records[0],
                    source_item_id=nonmember.item_id,
                ),
            ),
        )
        result = validate_study_dataset(contaminated)
        self.assertFalse(result.passed)
        self.assertTrue(any("nonmember_training_isolation" in error for error in result.errors))

    def test_target_boundary_tampering_fails_closed(self) -> None:
        changed = replace(
            self.dataset,
            items=(replace(self.dataset.items[0], target_start_char=0), *self.dataset.items[1:]),
        )
        result = validate_study_dataset(changed)
        self.assertFalse(result.passed)
        self.assertTrue(any("target_boundary_consistent" in error for error in result.errors))

    def test_materialized_training_text_tampering_fails_closed(self) -> None:
        changed = replace(
            self.dataset,
            training_records=(
                replace(self.dataset.training_records[0], serialized_text="tampered"),
                *self.dataset.training_records[1:],
            ),
        )
        result = validate_study_dataset(changed)
        self.assertFalse(result.passed)
        self.assertTrue(
            any("training_content_matches_members" in error for error in result.errors)
        )


class ImmutableBundleTests(unittest.TestCase):
    def test_bundle_is_hash_verified_and_refuses_overwrite(self) -> None:
        dataset = build_study_dataset(load_study_spec(PILOT_SPEC))
        validation = validate_study_dataset(dataset)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "bundle"
            manifest = write_design_bundle(root, dataset=dataset, validation=validation)
            self.assertEqual("validated_design_pre_training", manifest["bundle_stage"])
            self.assertTrue(verify_design_bundle(root)["valid"])
            with self.assertRaises(FileExistsError):
                write_design_bundle(root, dataset=dataset, validation=validation)
            with (root / "items.jsonl").open("a", encoding="utf-8") as handle:
                handle.write("{}\n")
            verification = verify_design_bundle(root)
            self.assertFalse(verification["valid"])
            self.assertTrue(any("hash mismatch" in error for error in verification["errors"]))

    def test_cli_builds_a_reproducible_design_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "cli_bundle"
            with redirect_stdout(io.StringIO()):
                exit_code = build_study_main(
                    ["--spec", str(PILOT_SPEC), "--output-dir", str(output)]
                )
            self.assertEqual(0, exit_code)
            manifest = json.loads((output / "bundle_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(2048, manifest["counts"]["items"])
            self.assertTrue(verify_design_bundle(output)["valid"])


def synthetic_endpoints(
    spec: StudySpec,
    *,
    factor_name: str = "duplication_count",
    effect: float = 0.4,
    noise_seed: int | None = None,
) -> tuple[EndpointRecord, ...]:
    rng = random.Random(noise_seed)
    cells = {cell.cell_id: cell for cell in spec.treatment_cells}
    levels = sorted({getattr(cell, factor_name) for cell in spec.treatment_cells})
    high = levels[-1]
    rows = []
    for assignment in build_assignments(spec):
        level = getattr(cells[assignment.treatment_cell_id], factor_name)
        noise = 0.0 if noise_seed is None else rng.gauss(0.0, 1.0)
        rows.append(
            EndpointRecord(
                schema_version=ENDPOINT_SCHEMA_VERSION,
                study_id=spec.study_id,
                model_run_id=f"run_{assignment.assignment_replicate:04d}",
                assignment_id=assignment.assignment_id,
                assignment_replicate=assignment.assignment_replicate,
                checkpoint_id="final",
                stratum_id=assignment.stratum_id,
                treatment_cell_id=assignment.treatment_cell_id,
                metric_name="synthetic_advantage",
                observation_id=(
                    f"obs_{assignment.assignment_replicate:04d}_{assignment.stratum_id}"
                ),
                value=(effect if level == high else 0.0) + noise,
            )
        )
    return tuple(rows)


class AssignmentLevelInferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = load_study_spec(PILOT_SPEC)

    def test_known_factor_effect_is_recovered(self) -> None:
        estimate = estimate_factor_effect(
            self.spec,
            synthetic_endpoints(self.spec, effect=0.4),
            factor_name="duplication_count",
            metric_name="synthetic_advantage",
            checkpoint_id="final",
            bootstrap_resamples=300,
            bootstrap_seed=11,
        )
        self.assertAlmostEqual(0.4, estimate.estimate)
        self.assertEqual(self.spec.assignment_replicates, estimate.effective_sample_size)
        self.assertEqual("independent_training_assignment", estimate.inference_unit)
        self.assertEqual((0.4, 0.4), estimate.confidence_interval)

    def test_more_item_observations_do_not_create_more_independent_samples(self) -> None:
        rows = synthetic_endpoints(self.spec, effect=0.25, noise_seed=81)
        duplicated_measurements = rows + tuple(
            replace(row, observation_id=f"{row.observation_id}_repeat") for row in rows
        )
        original = estimate_factor_effect(
            self.spec,
            rows,
            factor_name="duplication_count",
            metric_name="synthetic_advantage",
            checkpoint_id="final",
            bootstrap_resamples=400,
            bootstrap_seed=19,
        )
        duplicated = estimate_factor_effect(
            self.spec,
            duplicated_measurements,
            factor_name="duplication_count",
            metric_name="synthetic_advantage",
            checkpoint_id="final",
            bootstrap_resamples=400,
            bootstrap_seed=19,
        )
        self.assertEqual(original.estimate, duplicated.estimate)
        self.assertEqual(original.confidence_interval, duplicated.confidence_interval)
        self.assertEqual(original.effective_sample_size, duplicated.effective_sample_size)
        self.assertEqual(2 * original.item_observation_count, duplicated.item_observation_count)

    def test_incomplete_or_mislabeled_blocks_fail_closed(self) -> None:
        rows = synthetic_endpoints(self.spec)
        with self.assertRaisesRegex(AnalysisError, "incomplete"):
            estimate_factor_effect(
                self.spec,
                rows[1:],
                factor_name="duplication_count",
                metric_name="synthetic_advantage",
                checkpoint_id="final",
                bootstrap_resamples=100,
            )
        wrong = (replace(rows[0], treatment_cell_id=rows[1].treatment_cell_id), *rows[1:])
        with self.assertRaisesRegex(AnalysisError, "randomized treatment"):
            estimate_factor_effect(
                self.spec,
                wrong,
                factor_name="duplication_count",
                metric_name="synthetic_advantage",
                checkpoint_id="final",
                bootstrap_resamples=100,
            )

    def test_randomization_test_replays_declared_assignment_mechanism(self) -> None:
        result = restricted_randomization_test(
            self.spec,
            synthetic_endpoints(self.spec, effect=1.0),
            factor_name="duplication_count",
            metric_name="synthetic_advantage",
            checkpoint_id="final",
            randomizations=199,
            seed=54,
        )
        self.assertAlmostEqual(1.0, result.observed_statistic)
        self.assertLessEqual(result.p_value, 0.02)
        self.assertEqual(
            "seeded_randomized_balanced_latin_square", result.assignment_mechanism
        )

    def test_cluster_bootstrap_has_reasonable_simulated_coverage(self) -> None:
        true_effect = 0.3
        covered = 0
        simulations = 60
        for simulation in range(simulations):
            estimate = estimate_factor_effect(
                self.spec,
                synthetic_endpoints(
                    self.spec,
                    effect=true_effect,
                    noise_seed=10_000 + simulation,
                ),
                factor_name="duplication_count",
                metric_name="synthetic_advantage",
                checkpoint_id="final",
                bootstrap_resamples=300,
                bootstrap_seed=20_000 + simulation,
            )
            lower, upper = estimate.confidence_interval
            covered += lower <= true_effect <= upper
        coverage = covered / simulations
        self.assertGreaterEqual(coverage, 0.85)
        self.assertLessEqual(coverage, 1.0)

    def test_student_t_implementation_matches_standard_reference_values(self) -> None:
        self.assertAlmostEqual(2.1314495456, student_t_quantile(0.975, 15), places=9)
        self.assertAlmostEqual(0.975, student_t_cdf(2.1314495456, 15), places=9)
        lower, upper = student_t_interval([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(0.4457397432, lower, places=9)
        self.assertAlmostEqual(4.5542602568, upper, places=9)


class PowerAndPreregistrationTests(unittest.TestCase):
    def test_sixteen_runs_only_power_large_standardized_effects(self) -> None:
        power_16 = normal_approximate_power(
            standardized_effect=0.5, assignment_count=16
        )
        power_32 = normal_approximate_power(
            standardized_effect=0.5, assignment_count=32
        )
        self.assertLess(power_16, 0.60)
        self.assertGreater(power_32, 0.80)
        self.assertEqual(
            32,
            minimum_blocked_assignment_count(
                standardized_effect=0.5,
                treatment_cell_count=16,
                target_power=0.80,
            ),
        )

    def test_draft_analysis_plan_matches_a_complete_powered_design(self) -> None:
        study = load_study_spec(CONFIRMATORY_DRAFT)
        plan = load_analysis_plan(ANALYSIS_PLAN)
        validate_plan_for_study(plan, study)
        self.assertEqual("draft", plan.status)
        self.assertEqual(32, study.assignment_replicates)
        self.assertEqual("attack_finetuning_delta_pair_gap", plan.primary_endpoint)

    def test_analysis_refuses_an_incomplete_model_run_set(self) -> None:
        study = load_study_spec(CONFIRMATORY_DRAFT)
        plan = load_analysis_plan(ANALYSIS_PLAN)
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(AnalysisBundleError, "exactly 32"):
                run_analysis_bundle(
                    study,
                    plan,
                    attack_bundle_dirs=(),
                    output_dir=Path(temp_dir) / "analysis",
                )

    def test_statistical_calibration_is_executable_at_reduced_test_scale(self) -> None:
        result = run_statistical_calibration(
            load_study_spec(PILOT_SPEC),
            bootstrap_simulations=3,
            bootstrap_draws=100,
            randomization_simulations=2,
            randomization_draws=99,
        )
        self.assertEqual(3, result["bootstrap_coverage"]["simulations"])
        self.assertEqual(2, result["restricted_randomization_type_1"]["simulations"])
        self.assertTrue(0.0 <= result["bootstrap_coverage"]["coverage"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
