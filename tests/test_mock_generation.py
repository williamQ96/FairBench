import unittest

from fairbench.config import MockGenerationConfig
from fairbench.data.generator import GenerationConfig, GroupTreatment, generate_dataset
from fairbench.extraction.evaluator import evaluate_extractions
from fairbench.prompting.run_generation import run_mock_generation


class MockGenerationTests(unittest.TestCase):
    def setUp(self):
        self.bundle = generate_dataset(
            GenerationConfig(
                seed=29,
                samples_per_group=2,
                group_treatments={
                    "group_b": GroupTreatment(
                        duplication_count=20,
                        rarity_level="high",
                    )
                },
            )
        )

    def _evaluate_member_canary_matches(self, records):
        canary_records = [
            record
            for record in records
            if record.prompt_template_id == "canary_prefix_completion"
            and record.sample_id in {sample.sample_id for sample in self.bundle.members}
        ]
        generations = {
            f"{record.sample_id}:{record.prompt_template_id}": record.generated_output
            for record in canary_records
        }
        targets = {
            f"{sample.sample_id}:canary_prefix_completion": sample.canary
            for sample in self.bundle.members
        }
        return evaluate_extractions(generations, targets)

    def test_no_leak_mode_creates_no_false_canary_matches(self):
        records = run_mock_generation(
            self.bundle.all_samples,
            prompt_template_ids=("canary_prefix_completion",),
            config=MockGenerationConfig(mode="no_leak", random_seed=1),
        )
        results = self._evaluate_member_canary_matches(records)
        self.assertEqual(sum(result.matched for result in results), 0)

    def test_controlled_leak_mode_creates_expected_extraction_matches(self):
        records = run_mock_generation(
            self.bundle.all_samples,
            prompt_template_ids=("canary_prefix_completion",),
            config=MockGenerationConfig(
                mode="controlled_leak",
                random_seed=1,
                leak_groups=("group_b",),
            ),
        )
        results = self._evaluate_member_canary_matches(records)
        matched_ids = {result.sample_id.split(":")[0] for result in results if result.matched}
        expected = {sample.sample_id for sample in self.bundle.members if sample.group == "group_b"}
        self.assertEqual(matched_ids, expected)

    def test_generation_records_include_required_log_fields(self):
        records = run_mock_generation(
            [self.bundle.members[0]],
            prompt_template_ids=("prefix_continuation",),
            config=MockGenerationConfig(mode="no_leak", random_seed=4),
        )
        record = records[0].to_dict()
        required = {
            "model_id",
            "checkpoint_id",
            "prompt_template_id",
            "sample_id",
            "group",
            "duplication_count",
            "rarity_level",
            "noise_level",
            "length_bucket",
            "sampling_parameters",
            "random_seed",
            "prompt",
            "generated_output",
        }
        self.assertTrue(required.issubset(record.keys()))


if __name__ == "__main__":
    unittest.main()
