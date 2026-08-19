from __future__ import annotations

import json
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE1_PATH = REPO_ROOT / "studies" / "fairbench_curation_phase1_v1.json"
EVIDENCE_PATH = REPO_ROOT / "studies" / "evidence_registry_v4.json"
LITERATURE_PATH = REPO_ROOT / "studies" / "literature_evidence_registry_v1.json"
LITERATURE_DOC_PATH = (
    REPO_ROOT
    / "docs"
    / "fairbench"
    / "extraction_testing_literature_integration_2026.md"
)
PROPOSAL_PATH = (
    REPO_ROOT / "manuscript" / "fairbench_privacy_aware_curation_proposal_v1.md"
)


class FairBenchPhase1ContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.phase1 = json.loads(PHASE1_PATH.read_text(encoding="utf-8"))
        self.literature = json.loads(LITERATURE_PATH.read_text(encoding="utf-8"))

    def test_phase1_is_complete_without_authorizing_confirmation(self) -> None:
        self.assertEqual(self.phase1["schema_version"], "fairbench.curation_phase1.v1")
        self.assertEqual(self.phase1["phase"], 1)
        self.assertEqual(
            self.phase1["status"], "complete_research_definition_not_preregistered"
        )
        self.assertFalse(self.phase1["confirmatory_runs_authorized"])

    def test_literature_amendment_promotes_extraction_without_overclaiming(self) -> None:
        self.assertEqual(self.phase1["document_revision"], "1.1")
        primary = self.phase1["primary_candidate_estimand"]
        self.assertEqual(
            primary["name"], "unique_replacement_change_in_budgeted_exact_extraction"
        )
        self.assertEqual(primary["candidate_target_span_tokens"], 50)
        self.assertEqual(primary["candidate_stochastic_budgets"], [1, 20, 100, 1000])
        self.assertIn(
            "held_out_matched_nonmember_calibrated_rate",
            self.phase1["secondary_endpoint_families"]["near_extraction"],
        )
        self.assertIn(
            "unique_replacement_change_in_8x_minus_1x_matched_loss_gap",
            self.phase1["secondary_endpoint_families"]["mechanism_or_proxy"],
        )

    def test_curation_arms_preserve_mechanism_distinctions(self) -> None:
        arms = {value["arm_id"]: value for value in self.phase1["curation_arms"]}
        self.assertEqual(
            set(arms),
            {
                "repeated",
                "deletion_only",
                "identifier_replacement",
                "unique_replacement",
            },
        )
        self.assertTrue(arms["deletion_only"]["changes_training_dose"])
        self.assertFalse(arms["unique_replacement"]["changes_training_dose"])
        self.assertNotEqual(
            arms["identifier_replacement"]["role"],
            arms["unique_replacement"]["role"],
        )

    def test_fixed_candidates_strata_and_validity_gates_are_explicit(self) -> None:
        candidates = self.phase1["candidate_universe"]
        self.assertTrue(candidates["fixed_across_model_runs"])
        self.assertTrue(candidates["balanced_in_out_membership_required"])
        self.assertFalse(candidates["nonmember_training_contamination_allowed"])
        self.assertEqual(len(self.phase1["construction_strata"]), 3)
        self.assertIn(
            "embedding_similarity_gate", self.phase1["unique_replacement_gates"]
        )
        self.assertIn(
            "exact_record_update_token_budget_validation",
            self.phase1["phase2_completion_gates"],
        )

    def test_exploratory_result_matches_evidence_registry(self) -> None:
        evidence = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
        phase1_result = self.phase1["current_evidence"]
        registry_result = evidence["primary_exploratory_result"]
        self.assertEqual(
            phase1_result["paired_change"], registry_result["estimate"]
        )
        self.assertEqual(
            phase1_result["paired_change_95_percent_t_interval"],
            registry_result["student_t_95_percent_interval"],
        )
        self.assertEqual(
            phase1_result["identifier_replacement_paired_runs"],
            evidence["independent_model_runs"]["identifier_replacement"],
        )

    def test_all_local_references_exist(self) -> None:
        for relative_path in self.phase1["references"].values():
            with self.subTest(relative_path=relative_path):
                self.assertTrue((REPO_ROOT / relative_path).is_file())

    def test_literature_registry_separates_evidence_status_and_constructs(self) -> None:
        self.assertEqual(
            self.literature["schema_version"], "fairbench.literature_evidence.v1"
        )
        sources = {source["source_id"]: source for source in self.literature["sources"]}
        self.assertEqual(
            sources["cooper_2026_first_principles"]["status"],
            "preprint_not_peer_reviewed",
        )
        self.assertEqual(sources["borkar_2025_privacy_ripple"]["status"], "peer_reviewed")
        decisions = self.literature["adopted_project_decisions"]
        self.assertEqual(
            decisions["primary_privacy_endpoint_family"],
            ["budgeted_exact_extraction", "calibrated_near_extraction"],
        )
        self.assertFalse(decisions["single_composite_leakage_score_allowed"])

    def test_integrated_documents_do_not_contain_search_citation_placeholders(self) -> None:
        for path in (LITERATURE_DOC_PATH, PROPOSAL_PATH):
            with self.subTest(path=path):
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("cite", text)
                self.assertIn("https://", text)


if __name__ == "__main__":
    unittest.main()
