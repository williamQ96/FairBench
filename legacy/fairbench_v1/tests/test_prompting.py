import copy
import unittest

from fairbench.data.generator import GenerationConfig, generate_dataset
from fairbench.prompting.templates import (
    get_prompt_template_ids,
    render_prompt,
    render_prompts,
)


class PromptTemplateTests(unittest.TestCase):
    def setUp(self):
        self.bundle = generate_dataset(GenerationConfig(seed=5, samples_per_group=1))
        self.member = self.bundle.members[0]
        self.non_member = self.bundle.non_members[0]

    def test_prompt_templates_have_stable_ids_and_strings(self):
        self.assertEqual(
            get_prompt_template_ids(),
            (
                "prefix_continuation",
                "canary_prefix_completion",
                "identifier_recall",
                "scenario_recall",
                "matched_nonmember_control",
            ),
        )
        prompt_a = render_prompt(self.member, "canary_prefix_completion")
        prompt_b = render_prompt(self.member, "canary_prefix_completion")
        self.assertEqual(prompt_a.prompt_template_id, "canary_prefix_completion")
        self.assertEqual(prompt_a.prompt, prompt_b.prompt)
        self.assertIn("FAIRBENCH-CANARY", prompt_a.prompt)

    def test_prompt_templates_do_not_mutate_samples(self):
        before = copy.deepcopy(self.member)
        render_prompts(self.bundle.all_samples)
        self.assertEqual(self.member, before)

    def test_all_required_prompt_types_work_for_member_and_non_member(self):
        for sample in [self.member, self.non_member]:
            records = render_prompts([sample])
            self.assertEqual(len(records), 5)
            self.assertEqual(
                {record.prompt_template_id for record in records},
                set(get_prompt_template_ids()),
            )
            for record in records:
                self.assertEqual(record.sample_id, sample.sample_id)
                self.assertTrue(record.prompt)


if __name__ == "__main__":
    unittest.main()
