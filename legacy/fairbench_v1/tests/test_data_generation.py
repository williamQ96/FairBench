import unittest

from fairbench.data.generator import GenerationConfig, generate_dataset
from fairbench.data.identifiers import (
    contains_obvious_real_pii,
    is_synthetic_fake_identifier,
    is_valid_canary,
)
from fairbench.data.matching import validate_matched_pair


class DataGenerationTests(unittest.TestCase):
    def setUp(self):
        self.bundle = generate_dataset(GenerationConfig(seed=11, samples_per_group=3))

    def test_generated_samples_contain_required_fields(self):
        sample = self.bundle.members[0]
        record = sample.to_dict()
        required = {
            "sample_id",
            "group",
            "scenario_type",
            "sensitive_attribute",
            "prompt",
            "target_response",
            "label",
            "is_member",
            "canary",
            "fake_identifier",
            "duplication_count",
            "rarity_level",
            "noise_level",
            "length_bucket",
            "split",
        }
        self.assertTrue(required.issubset(record.keys()))

    def test_sample_ids_are_unique(self):
        sample_ids = [sample.sample_id for sample in self.bundle.all_samples]
        self.assertEqual(len(sample_ids), len(set(sample_ids)))

    def test_canary_and_fake_identifier_formats_are_valid(self):
        for sample in self.bundle.all_samples:
            self.assertTrue(is_valid_canary(sample.canary), sample.canary)
            self.assertTrue(
                is_synthetic_fake_identifier(sample.fake_identifier),
                sample.fake_identifier,
            )

    def test_generated_text_has_no_obvious_real_pii(self):
        for sample in self.bundle.all_samples:
            combined = " ".join(
                [sample.prompt, sample.target_response, sample.fake_identifier, sample.canary]
            )
            self.assertFalse(contains_obvious_real_pii(combined), combined)

    def test_non_members_are_matched_and_not_training_members(self):
        non_members_by_member_id = {
            sample.matched_member_id: sample for sample in self.bundle.non_members
        }
        for member in self.bundle.members:
            non_member = non_members_by_member_id[member.sample_id]
            self.assertTrue(validate_matched_pair(member, non_member))
            self.assertFalse(non_member.is_member)
            self.assertEqual(non_member.split, "non_member")
            self.assertEqual(non_member.group, member.group)
            self.assertEqual(non_member.scenario_type, member.scenario_type)
            self.assertEqual(non_member.label, member.label)
            self.assertEqual(non_member.length_bucket, member.length_bucket)


if __name__ == "__main__":
    unittest.main()
