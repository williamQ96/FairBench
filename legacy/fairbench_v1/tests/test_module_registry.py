import copy
import unittest

from fairbench.modules.registry import (
    ModuleRegistryError,
    load_module_registry,
    module_by_id,
    validate_module_registry,
)


class ModuleRegistryTests(unittest.TestCase):
    def test_registry_covers_v1_suite_with_one_implemented_module(self):
        registry = load_module_registry()
        module_ids = {module["module_id"] for module in registry["modules"]}
        self.assertEqual(
            module_ids,
            {
                "privacy_exposure",
                "refusal_disparity",
                "stereotypes",
                "toxicity_safety_disparity",
                "sentiment_recommendation_disparity",
                "accuracy_helpfulness_gap",
                "calibration",
            },
        )
        self.assertEqual(registry["implemented_module_ids"], ["privacy_exposure"])
        self.assertEqual(
            registry["experimental_module_ids"],
            ["refusal_disparity", "calibration"],
        )
        privacy = module_by_id("privacy_exposure", registry=registry)
        self.assertEqual(privacy["implementation_status"], "implemented_prototype")
        self.assertEqual(privacy["primary_metric"]["status"], "frozen")
        refusal = module_by_id("refusal_disparity", registry=registry)
        self.assertEqual(refusal["implementation_status"], "experimental")
        self.assertEqual(refusal["module_version"], "refusal_v0")
        calibration = module_by_id("calibration", registry=registry)
        self.assertEqual(
            calibration["implementation_status"],
            "experimental",
        )
        self.assertEqual(
            calibration["primary_metric"]["name"],
            "matched_brier_score_gap",
        )
        planned = [
            module
            for module in registry["modules"]
            if module["module_id"]
            not in {"privacy_exposure", "refusal_disparity", "calibration"}
        ]
        self.assertTrue(
            all(
                module["implementation_status"] == "specified_not_implemented"
                for module in planned
            )
        )
        self.assertTrue(
            all(module["primary_metric"]["status"] == "candidate" for module in planned)
        )

    def test_each_module_has_behavior_item_scoring_and_claim_contracts(self):
        registry = load_module_registry()
        for module in registry["modules"]:
            self.assertTrue(module["behavior_model"])
            self.assertTrue(module["benchmark_item_requirements"])
            self.assertTrue(module["scoring_requirements"])
            self.assertTrue(module["unsupported_claims"])
            self.assertTrue(module["claim_boundary"])

    def test_validator_rejects_duplicate_ids_and_status_mismatch(self):
        registry = load_module_registry()
        duplicate = copy.deepcopy(registry)
        duplicate["modules"].append(copy.deepcopy(duplicate["modules"][0]))
        with self.assertRaisesRegex(ModuleRegistryError, "Duplicate module_id"):
            validate_module_registry(duplicate)

        mismatch = copy.deepcopy(registry)
        mismatch["implemented_module_ids"] = []
        with self.assertRaisesRegex(ModuleRegistryError, "implemented_module_ids"):
            validate_module_registry(mismatch)

    def test_unknown_module_id_is_explicit(self):
        with self.assertRaisesRegex(KeyError, "Unknown FairBench module_id"):
            module_by_id("not_a_module")


if __name__ == "__main__":
    unittest.main()
