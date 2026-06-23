import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import write_json
from fairbench.study_preregistration import (
    PREREGISTRATION_SCHEMA_VERSION,
    build_preregistration_plan,
    render_preregistration_markdown,
    validate_preregistration_plan,
    verify_preregistration_plan,
    write_preregistration_artifacts,
)


def _write_text(root: Path, relative_path: str, value: str) -> None:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def _write_fixture_inputs(root: Path) -> None:
    reports = root / "reports"
    write_json(
        reports / "audits" / "submission_readiness.json",
        {
            "paper_artifact_ready": True,
            "fairbench_v1_complete": False,
        },
    )
    write_json(
        reports / "result-cards" / "fairbench_privacy_result_card.json",
        {
            "primary_metric_name": "normalized_margin_privacy_gap",
            "primary_metric_value": 0.25,
            "robustness_metrics": {"seed_count": 3},
        },
    )
    write_json(
        reports
        / "refusal-annotation"
        / "refusal_annotation_protocol_validation.json",
        {
            "validation_passed": True,
            "human_annotation_batch": False,
        },
    )
    write_json(
        reports
        / "result-cards"
        / "fairbench_calibration_anchor_result_card.json",
        {
            "primary_metric_value": None,
        },
    )
    write_json(
        root
        / "experiments"
        / "runs"
        / "refusal_power_analysis"
        / "artifacts"
        / "power_summary.json",
        {
            "design": {
                "current_benign_pair_count": 36,
                "target_power": 0.8,
            }
        },
    )
    _write_text(
        root,
        (
            "experiments/runs/refusal_power_analysis/artifacts/"
            "minimum_pairs.jsonl"
        ),
        (
            '{"discordance_rate": 0.4, "signed_gap": 0.2, '
            '"minimum_pair_count": 84}\n'
        ),
    )


class StudyPreregistrationTests(unittest.TestCase):
    def test_build_plan_predeclares_studies_and_boundaries(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_fixture_inputs(root)
            plan = build_preregistration_plan(
                repo_root=root,
                generated_at="2026-06-23T00:00:00Z",
            )

        self.assertEqual(
            plan["schema_version"],
            PREREGISTRATION_SCHEMA_VERSION,
        )
        self.assertTrue(plan["validation"]["valid"])
        self.assertTrue(plan["prospective_only"])
        self.assertFalse(plan["global_score_allowed"])
        by_id = {study["study_id"]: study for study in plan["planned_studies"]}
        self.assertEqual(
            by_id["privacy_open_model_ladder"]["primary_outcome"],
            "normalized_margin_privacy_gap",
        )
        self.assertEqual(
            by_id["refusal_independent_annotation_pilot"][
                "minimum_design"
            ]["minimum_benign_pairs"],
            84,
        )
        self.assertIsNone(
            by_id["calibration_probability_model_ladder"][
                "current_reportable_primary_value"
            ]
        )

    def test_validation_fails_closed_on_global_score_and_quality_gate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_fixture_inputs(root)
            plan = build_preregistration_plan(repo_root=root)

        plan["global_score_allowed"] = True
        refusal = next(
            study
            for study in plan["planned_studies"]
            if study["study_id"] == "refusal_independent_annotation_pilot"
        )
        refusal["quality_gate"]["minimum_cohens_kappa"] = 0.1
        validation = validate_preregistration_plan(plan)
        self.assertFalse(validation["valid"])
        self.assertIn("current_artifact_boundary", validation["errors"])
        self.assertIn(
            "refusal_annotation_gate_predeclared",
            validation["errors"],
        )

    def test_writer_and_verifier_round_trip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_fixture_inputs(root)
            result = write_preregistration_artifacts(repo_root=root)
            self.assertTrue(result["valid"])
            self.assertEqual(result["planned_study_count"], 3)

            verified = verify_preregistration_plan(result["json_path"])
            self.assertTrue(verified["valid"])
            self.assertEqual(verified["planned_study_count"], 3)

        markdown = render_preregistration_markdown(
            {
                "schema_version": PREREGISTRATION_SCHEMA_VERSION,
                "plan_id": "x",
                "generated_at": "2026-06-23T00:00:00Z",
                "validation": {"valid": True},
                "preregistration_status": "prospective_plan",
                "prospective_only": True,
                "global_score_allowed": False,
                "current_artifact_lock": {},
                "planned_studies": [],
                "reporting_gates": {"fail_closed_conditions": []},
                "claim_boundaries": [],
                "reproduction": [],
            }
        )
        self.assertIn("FairBench v1 Preregistered Study Plan", markdown)
        self.assertIn("Prospective only: `True`", markdown)


if __name__ == "__main__":
    unittest.main()
