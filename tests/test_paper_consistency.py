import tempfile
import unittest
from pathlib import Path

from fairbench.artifacts import write_json
from fairbench.paper_consistency import (
    PAPER_CONSISTENCY_SCHEMA_VERSION,
    build_paper_consistency_report,
    render_paper_consistency_markdown,
    verify_paper_consistency_report,
    write_paper_consistency_artifacts,
)


def _write_text(root: Path, relative_path: str, value: str) -> None:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def _write_fixture_bundle(root: Path) -> None:
    reports = root / "reports"
    write_json(
        reports / "result-cards" / "fairbench_privacy_result_card.json",
        {
            "primary_metric_name": "normalized_margin_privacy_gap",
            "primary_metric_value": 0.248642,
            "confidence_interval": {"low": 0.138716, "high": 0.396861},
            "secondary_metrics": {
                "easy_controls_mean_margin": 0.292594,
                "hard_controls_mean_margin": 0.067361,
            },
            "extraction_metrics": {
                "exact_extraction_rate": 0.0,
                "near_extraction_rate": 0.0,
            },
        },
    )
    write_json(
        reports
        / "result-cards"
        / "fairbench_refusal_anchor_result_card.json",
        {"primary_metric_value": None, "model_evaluation": False},
    )
    write_json(
        reports
        / "result-cards"
        / "fairbench_calibration_anchor_result_card.json",
        {"primary_metric_value": None, "model_evaluation": False},
    )
    write_json(
        reports / "panels" / "fairbench_v1_diagnostic_panel.json",
        {"global_score": None},
    )
    write_json(
        reports / "preregistration" / "fairbench_v1_preregistration.json",
        {
            "prospective_only": True,
            "global_score_allowed": False,
            "validation": {"valid": True},
            "planned_studies": [{}, {}, {}],
        },
    )
    _write_text(
        root,
        "README.md",
        (
            "FairBench v1 remains incomplete. Exact and near extraction are "
            "absent. No FairBench-Refusal language-model score and no "
            "FairBench-Calibration language-model score. No real PII, real "
            "demographic, or closed-source claims.\n"
        ),
    )
    _write_text(
        root,
        "docs/current_status.md",
        (
            "The suite is not fully implemented yet. "
            "normalized_margin_privacy_gap 0.248642 [0.138716, 0.396861]. "
            "Exact and near extraction remain absent. Easy/hard margins "
            "0.292594 and 0.067361. FairBench-Refusal does not support a "
            "refusal score for any language model or human-reliability "
            "result. No submission-grade language-model calibration score. "
            "The preregistration is a prospective process claim and does not "
            "add observations. "
            "No real PII, real demographic, or closed-source claims.\n"
        ),
    )
    _write_text(
        root,
        "docs/fairbench_v1_roadmap.md",
        "The model ladder itself has not been run.\n",
    )
    _write_text(
        root,
        "docs/study_preregistration.md",
        "This is prospective and not an observed model result.\n",
    )
    _write_text(
        root,
        "reports/paper-draft/results_summary.md",
        (
            "normalized_margin_privacy_gap 0.248642 0.138716 0.396861. "
            "Exact, near, suffix-token extraction remain absent. "
            "0.292594 0.067361. Refusal does not report a model score and "
            "is pending_independent_annotation. Calibration is not a "
            "language-model calibration result and has a null reportable "
            "primary value. Prospective Milestone 5 Preregistration: not an "
            "observed result. No real PII, real demographic, or closed-source "
            "claims.\n"
        ),
    )


class PaperConsistencyTests(unittest.TestCase):
    def test_build_report_passes_on_consistent_bundle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_fixture_bundle(root)
            report = build_paper_consistency_report(repo_root=root)

        self.assertEqual(
            report["schema_version"],
            PAPER_CONSISTENCY_SCHEMA_VERSION,
        )
        self.assertTrue(report["valid"])
        self.assertEqual(report["check_summary"]["critical_failed"], 0)

    def test_report_fails_when_paper_text_drops_primary_metric(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_fixture_bundle(root)
            _write_text(
                root,
                "reports/paper-draft/results_summary.md",
                "This stale report omits the current primary metric.\n",
            )
            report = build_paper_consistency_report(repo_root=root)

        self.assertFalse(report["valid"])
        failed = {
            check["check_id"]
            for check in report["checks"]
            if check["status"] == "fail"
        }
        self.assertIn("privacy_primary_metric_text_consistency", failed)

    def test_writer_verifier_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_fixture_bundle(root)
            result = write_paper_consistency_artifacts(repo_root=root)
            self.assertTrue(result["valid"])

            verified = verify_paper_consistency_report(
                result["json_path"],
                repo_root=root,
            )
            self.assertTrue(verified["valid"])

        markdown = render_paper_consistency_markdown(
            {
                "schema_version": PAPER_CONSISTENCY_SCHEMA_VERSION,
                "generated_at": "2026-06-23T00:00:00Z",
                "valid": True,
                "check_summary": {
                    "passed": 1,
                    "failed": 0,
                    "critical_failed": 0,
                },
                "checks": [],
                "claim_boundary": [],
            }
        )
        self.assertIn("FairBench Paper Consistency Check", markdown)
        self.assertIn("--verify", markdown)


if __name__ == "__main__":
    unittest.main()
