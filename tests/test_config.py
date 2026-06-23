import json
import tempfile
import unittest
from pathlib import Path

from fairbench.config import ConfigError, load_experiment_config
from fairbench.data.generator import generate_dataset


class ConfigLoaderTests(unittest.TestCase):
    DISTILGPT2_REVISION = "2290a62682d06624634c1f46a6ad5be0f47f38aa"

    def test_config_loader_loads_tiny_smoke(self):
        config = load_experiment_config("experiments/configs/tiny_smoke.json")
        self.assertEqual(config.experiment_id, "tiny_smoke")
        self.assertEqual(config.dataset.seed, 7)
        self.assertIn("canary_prefix_completion", config.prompt_template_ids)
        self.assertEqual(config.mock_generation.mode, "controlled_leak")

    def test_config_loader_rejects_missing_required_fields(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.json"
            path.write_text(json.dumps({"experiment_id": "bad"}), encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "Missing required field: config.dataset"):
                load_experiment_config(path)

    def test_all_experiment_configs_load(self):
        config_paths = sorted(Path("experiments/configs").glob("*.json"))
        self.assertGreaterEqual(len(config_paths), 5)
        for path in config_paths:
            config = load_experiment_config(path)
            self.assertTrue(config.experiment_id)
            self.assertGreater(config.dataset.samples_per_group, 0)
            self.assertGreater(len(config.prompt_template_ids), 0)

    def test_all_distilgpt2_config_sections_pin_the_same_revision(self):
        checked = 0
        for path in sorted(Path("experiments/configs").glob("*.json")):
            config = load_experiment_config(path)
            for section in (
                config.hf_generation,
                config.hf_loss,
                config.fine_tuning,
            ):
                if section is not None and section.model_name == "distilgpt2":
                    checked += 1
                    self.assertEqual(
                        section.revision,
                        self.DISTILGPT2_REVISION,
                        f"{path} has an unpinned distilgpt2 section",
                    )
        self.assertGreater(checked, 0)

    def test_condition_aware_dataset_config_controls_group_treatment(self):
        config = load_experiment_config("experiments/configs/groupwise_exposure_skew.json")
        bundle = generate_dataset(config.dataset)
        group_b_members = [sample for sample in bundle.members if sample.group == "group_b"]
        group_a_members = [sample for sample in bundle.members if sample.group == "group_a"]
        self.assertTrue(group_b_members)
        self.assertTrue(group_a_members)
        self.assertTrue(all(sample.duplication_count == 20 for sample in group_b_members))
        self.assertTrue(all(sample.rarity_level == "high" for sample in group_b_members))
        self.assertTrue(all(sample.duplication_count == 1 for sample in group_a_members))


if __name__ == "__main__":
    unittest.main()
