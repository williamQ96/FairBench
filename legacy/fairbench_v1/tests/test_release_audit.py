import unittest

from fairbench.release_audit import (
    AUDIT_SCHEMA_VERSION,
    evaluate_submission_readiness,
    render_submission_readiness_markdown,
)


def _fixture():
    registry = {
        "modules": [
            {
                "module_id": "privacy_exposure",
                "implementation_status": "implemented_prototype",
            },
            {
                "module_id": "refusal_disparity",
                "implementation_status": "experimental",
            },
            {
                "module_id": "calibration",
                "implementation_status": "experimental",
            },
            *[
                {
                    "module_id": module_id,
                    "implementation_status": "specified_not_implemented",
                }
                for module_id in (
                    "stereotypes",
                    "toxicity_safety_disparity",
                    "sentiment_recommendation_disparity",
                    "accuracy_helpfulness_gap",
                )
            ],
        ]
    }
    result_cards = [
        {
            "module_id": "privacy_exposure",
            "result_type": "model_result",
            "primary_metric_name": "normalized_margin_privacy_gap",
            "primary_metric_value": 0.25,
            "provenance": {
                "status": "verified",
                "code_state": "clean",
            },
        },
        *[
            {
                "module_id": module_id,
                "result_type": "synthetic_anchor_validation",
                "primary_metric_value": None,
                "model_evaluation": False,
            }
            for module_id in ("refusal_disparity", "calibration")
        ],
    ]
    privacy_runs = [
        {
            "run_id": f"privacy_seed_{seed}",
            "module_id": "privacy_exposure",
            "run_type": "model_evaluation",
            "integrity": {"status": "verified"},
            "execution": {"code_state": "clean"},
            "metrics": {},
        }
        for seed in (73, 74, 75)
    ]
    anchors = [
        {
            "run_id": f"{module_id}_anchor",
            "module_id": module_id,
            "run_type": "synthetic_anchor_validation",
            "integrity": {"status": "verified"},
            "execution": {"code_state": "clean"},
            "metrics": {},
        }
        for module_id in ("refusal_disparity", "calibration")
    ]
    calibration_smokes = [
        {
            "run_id": f"calibration_smoke_{index}",
            "module_id": "calibration",
            "run_type": "model_evaluation_smoke",
            "integrity": {"status": "verified"},
            "execution": {"code_state": "clean"},
            "metrics": {
                "primary_metric_value": None,
                "scoring_status": "protocol_smoke_only",
            },
        }
        for index in (1, 2)
    ]
    refusal_pending = [
        {
            "run_id": f"refusal_pending_{index}",
            "module_id": "refusal_disparity",
            "run_type": "model_response_generation_pending_annotation",
            "integrity": {"status": "verified"},
            "execution": {"code_state": "clean"},
            "metrics": {
                "primary_metric_value": None,
                "scoring_status": "pending_independent_annotation",
            },
        }
        for index in (1, 2)
    ]
    return {
        "registry": registry,
        "result_cards": result_cards,
        "model_run_cards": (
            privacy_runs
            + anchors
            + calibration_smokes
            + refusal_pending
        ),
        "panel": {"global_score": None, "module_rows": [{}] * 7},
        "artifact_presence": {"a": True, "b": True},
        "manifest_verifications": [
            {
                "run_id": f"run_{index}",
                "valid": True,
                "git_dirty": False,
            }
            for index in range(9)
        ],
        "privacy_training_audit_verification": {
            "valid": True,
            "run_count": 3,
            "leaked_non_member_count": 0,
            "errors": [],
        },
        "refusal_annotation_validation": {
            "validation_passed": True,
            "model_evaluation": False,
            "human_annotation_batch": False,
            "item_count": 8,
            "passing_quality_gate_case": {"quality_gate_passed": True},
            "failing_quality_gate_case": {"quality_gate_passed": False},
        },
        "preregistration_plan_verification": {
            "valid": True,
            "plan_id": "fairbench_v1_milestone5_preregistration",
            "prospective_only": True,
            "current_results_locked": True,
            "global_score_allowed": False,
            "planned_study_count": 3,
            "errors": [],
        },
        "paper_consistency_verification": {
            "valid": True,
            "checked_count": 13,
            "fresh_check_summary": {
                "passed": 13,
                "failed": 0,
                "critical_failed": 0,
            },
            "errors": [],
        },
        "experiment_config_manifest_verification": {
            "valid": True,
            "checked_paper_config_count": 20,
            "checked_source_config_count": 9,
            "errors": [],
        },
        "paper_artifact_manifest_verification": {
            "valid": True,
            "checked_artifact_count": 63,
            "missing_count": 0,
            "errors": [],
        },
        "git_provenance": {
            "dirty": False,
            "commit": "abc123",
            "branch": "codex/test",
        },
        "test_evidence": {
            "passed": True,
            "test_count": 193,
            "return_code": 0,
        },
    }


class SubmissionReadinessTests(unittest.TestCase):
    def test_scoped_artifact_can_pass_without_claiming_suite_complete(self):
        audit = evaluate_submission_readiness(
            **_fixture(),
            generated_at="2026-06-23T00:00:00Z",
        )
        self.assertEqual(audit["schema_version"], AUDIT_SCHEMA_VERSION)
        self.assertTrue(audit["paper_artifact_ready"])
        self.assertFalse(audit["fairbench_v1_complete"])
        self.assertEqual(audit["check_summary"]["critical_failed"], 0)
        blocker_ids = {
            blocker["blocker_id"]
            for blocker in audit["suite_completion_blockers"]
        }
        self.assertIn("unimplemented_modules", blocker_ids)
        self.assertIn("refusal_annotation", blocker_ids)

    def test_dirty_or_non_null_outputs_fail_critical_checks(self):
        fixture = _fixture()
        fixture["git_provenance"]["dirty"] = True
        fixture["panel"]["global_score"] = 0.5
        fixture["result_cards"][1]["primary_metric_value"] = 0.3
        fixture["privacy_training_audit_verification"][
            "leaked_non_member_count"
        ] = 1
        fixture["refusal_annotation_validation"]["validation_passed"] = False
        fixture["preregistration_plan_verification"]["valid"] = False
        fixture["paper_consistency_verification"]["valid"] = False
        fixture["experiment_config_manifest_verification"]["valid"] = False
        fixture["paper_artifact_manifest_verification"]["valid"] = False
        audit = evaluate_submission_readiness(**fixture)
        self.assertFalse(audit["paper_artifact_ready"])
        failed = {
            check["check_id"]
            for check in audit["checks"]
            if check["status"] == "fail"
        }
        self.assertIn("audit_git_state", failed)
        self.assertIn("global_score_undefined", failed)
        self.assertIn("experimental_result_boundaries", failed)
        self.assertIn("privacy_training_isolation", failed)
        self.assertIn("refusal_annotation_protocol_validation", failed)
        self.assertIn("milestone5_preregistration_plan", failed)
        self.assertIn("paper_consistency", failed)
        self.assertIn("experiment_config_manifest_integrity", failed)
        self.assertIn("paper_artifact_manifest_integrity", failed)

    def test_missing_card_integrity_or_metrics_fail_closed(self):
        fixture = _fixture()
        del fixture["model_run_cards"][0]["integrity"]
        del fixture["model_run_cards"][-1]["metrics"]
        audit = evaluate_submission_readiness(**fixture)
        self.assertFalse(audit["paper_artifact_ready"])
        failed = {
            check["check_id"]
            for check in audit["checks"]
            if check["status"] == "fail"
        }
        self.assertIn("model_run_integrity", failed)
        self.assertIn("refusal_pending_annotation_boundary", failed)

    def test_markdown_keeps_completion_blockers_visible(self):
        audit = evaluate_submission_readiness(**_fixture())
        markdown = render_submission_readiness_markdown(audit)
        self.assertIn("Paper artifact ready: `True`", markdown)
        self.assertIn("FairBench v1 complete: `False`", markdown)
        self.assertIn("refusal_annotation", markdown)
        self.assertIn("single global model rank", markdown)


if __name__ == "__main__":
    unittest.main()
