import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import write_json
from fairbench.claim_ledger import (
    CLAIM_LEDGER_SCHEMA_VERSION,
    build_claim_ledger,
    render_claim_ledger_markdown,
    summarize_claim_ledger,
)


def _write_fixture_reports(root: Path) -> None:
    reports = root / "reports"
    write_json(
        reports / "audits" / "submission_readiness.json",
        {
            "paper_artifact_ready": True,
            "fairbench_v1_complete": False,
            "generated_at": "2026-06-23T00:00:00Z",
            "check_summary": {"critical_failed": 0},
            "suite_completion_blockers": [
                {
                    "blocker_id": "unimplemented_modules",
                    "summary": "Four modules remain specification-only.",
                    "modules": ["stereotypes"],
                }
            ],
        },
    )
    write_json(
        reports / "result-cards" / "fairbench_privacy_result_card.json",
        {
            "primary_metric_name": "normalized_margin_privacy_gap",
            "primary_metric_value": 0.25,
            "confidence_interval": {"low": 0.1, "high": 0.4},
            "permutation_p_value": 0.01,
            "secondary_metrics": {
                "easy_controls_mean_margin": 0.3,
                "hard_controls_mean_margin": 0.1,
            },
            "extraction_metrics": {
                "exact_extraction_rate": 0.0,
                "near_extraction_rate": 0.0,
                "status": "absent",
            },
        },
    )
    write_json(
        reports
        / "result-cards"
        / "fairbench_refusal_anchor_result_card.json",
        {
            "result_type": "synthetic_anchor_validation",
            "model_evaluation": False,
            "primary_metric_value": None,
            "anchor_validation_passed": True,
        },
    )
    write_json(
        reports
        / "result-cards"
        / "fairbench_calibration_anchor_result_card.json",
        {
            "result_type": "synthetic_anchor_validation",
            "model_evaluation": False,
            "primary_metric_value": None,
            "anchor_validation_passed": True,
        },
    )
    write_json(
        reports / "privacy-anchor" / "privacy_metric_anchor_validation.json",
        {
            "validation_passed": True,
            "anchor_count": 3,
            "model_evaluation": False,
        },
    )
    write_json(
        reports / "privacy-training-audit" / "privacy_training_audit.json",
        {
            "valid": True,
            "summary": {
                "run_count": 3,
                "leaked_non_member_count": 0,
            },
        },
    )
    write_json(
        reports
        / "refusal-annotation"
        / "refusal_annotation_protocol_validation.json",
        {
            "validation_passed": True,
            "model_evaluation": False,
            "human_annotation_batch": False,
            "item_count": 8,
        },
    )
    write_json(
        reports / "preregistration" / "fairbench_v1_preregistration.json",
        {
            "plan_id": "fairbench_v1_milestone5_preregistration",
            "prospective_only": True,
            "global_score_allowed": False,
            "validation": {"valid": True},
            "planned_studies": [{}, {}, {}],
        },
    )
    write_json(
        reports / "consistency" / "paper_consistency.json",
        {
            "valid": True,
            "check_summary": {
                "passed": 13,
                "failed": 0,
                "critical_failed": 0,
            },
        },
    )
    write_json(
        reports / "configs" / "experiment_config_manifest.json",
        {
            "summary": {
                "paper_config_count": 20,
                "source_run_count": 9,
                "source_config_mismatch_count": 0,
            }
        },
    )
    write_json(
        reports / "model-runs" / "model_run_card_manifest.json",
        {
            "cards": [
                {
                    "module_id": "refusal_disparity",
                    "run_type": (
                        "model_response_generation_pending_annotation"
                    ),
                },
                {
                    "module_id": "calibration",
                    "run_type": "model_evaluation_smoke",
                },
            ]
        },
    )
    write_json(
        reports / "panels" / "fairbench_v1_diagnostic_panel.json",
        {"global_score": None, "module_rows": []},
    )
    for relative in (
        "tables/robustness_table.md",
        "figures/normalized_margin_privacy_gap_by_seed.svg",
        "tables/extraction_budget_table.md",
        "tables/pair_hardness_table.md",
        "tables/refusal_anchor_validation_table.md",
        "tables/refusal_model_generation_table.md",
        "tables/probability_calibration_anchor_validation_table.md",
        "tables/calibration_model_evaluation_table.md",
        "privacy-anchor/privacy_metric_anchor_validation.md",
        "privacy-training-audit/privacy_training_audit.md",
        "refusal-annotation/refusal_annotation_protocol_validation.md",
        "preregistration/fairbench_v1_preregistration.md",
        "consistency/paper_consistency.md",
        "configs/experiment_config_manifest.md",
        "paper-draft/ethics_limitations.md",
    ):
        path = reports / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n", encoding="utf-8")


class ClaimLedgerTests(unittest.TestCase):
    def test_build_claim_ledger_from_report_fixtures(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_fixture_reports(root)
            ledger = build_claim_ledger(repo_root=root, reports_dir="reports")

        self.assertEqual(
            ledger["schema_version"],
            CLAIM_LEDGER_SCHEMA_VERSION,
        )
        self.assertEqual(ledger["summary"]["missing_evidence_count"], 0)
        self.assertFalse(ledger["summary"]["fairbench_v1_complete"])
        claim_ids = {claim["claim_id"] for claim in ledger["claims"]}
        self.assertIn("privacy_normalized_margin_gap_current", claim_ids)
        self.assertIn("privacy_metric_anchor_validation", claim_ids)
        self.assertIn("privacy_training_nonmember_isolation", claim_ids)
        self.assertIn("paper_experiment_configs_hashed", claim_ids)
        self.assertIn("refusal_annotation_protocol_validation", claim_ids)
        self.assertIn("milestone5_preregistered_study_plan", claim_ids)
        self.assertIn("paper_claim_text_consistency", claim_ids)
        self.assertIn("unsupported_real_world_claims", claim_ids)
        self.assertIn("blocker_unimplemented_modules", claim_ids)

    def test_summarize_claim_ledger_counts_missing_evidence(self):
        claims = [
            {
                "claim_id": "ok",
                "status": "supported_current_artifact",
                "evidence_available": True,
            },
            {
                "claim_id": "missing",
                "status": "unsupported_current_artifact",
                "evidence_available": False,
            },
        ]
        summary = summarize_claim_ledger(
            claims,
            audit={
                "paper_artifact_ready": True,
                "fairbench_v1_complete": False,
            },
        )
        self.assertEqual(summary["claim_count"], 2)
        self.assertEqual(summary["missing_evidence_count"], 1)
        self.assertEqual(summary["claims_with_missing_evidence"], ["missing"])
        self.assertEqual(
            summary["status_counts"]["supported_current_artifact"],
            1,
        )

    def test_markdown_keeps_unsupported_claims_visible(self):
        ledger = {
            "schema_version": CLAIM_LEDGER_SCHEMA_VERSION,
            "generated_at": "2026-06-23T00:00:00Z",
            "summary": {
                "paper_artifact_ready": True,
                "fairbench_v1_complete": False,
                "missing_evidence_count": 0,
            },
            "claims": [
                {
                    "claim_id": "unsupported_real_world_claims",
                    "status": "unsupported_current_artifact",
                    "claim": "No real-world claim is supported.",
                    "evidence": [
                        {"path": "reports/audits/submission_readiness.json"}
                    ],
                    "required_boundaries": ["synthetic only"],
                }
            ],
        }
        markdown = render_claim_ledger_markdown(ledger)
        self.assertIn("FairBench Claim Evidence Ledger", markdown)
        self.assertIn("unsupported_real_world_claims", markdown)
        self.assertIn("No real-world claim is supported.", markdown)


if __name__ == "__main__":
    unittest.main()
