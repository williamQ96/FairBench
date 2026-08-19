import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fairbench.config import ConfigError, HFLossConfig, load_experiment_config
from fairbench.models.hf_backend import (
    HFBackendError,
    HFMissingDependencyError,
    contextual_candidate_token_ids,
    import_hf_dependencies,
    normalize_candidate_log_probabilities,
    normalize_generation_parameters,
    resolve_device,
)


class FakeCuda:
    def __init__(self, available):
        self.available = available

    def is_available(self):
        return self.available


class FakeTorch:
    def __init__(self, cuda_available=False):
        self.cuda = FakeCuda(cuda_available)


class FakeImportUtils:
    def __init__(self):
        self.is_torchvision_available = lambda: True


class FakeTransformersUtils:
    def __init__(self):
        self.import_utils = FakeImportUtils()
        self.is_torchvision_available = lambda: True


class FakeTransformers:
    AutoModelForCausalLM = object()
    AutoTokenizer = object()

    def __init__(self):
        self.utils = FakeTransformersUtils()


class HFBackendTests(unittest.TestCase):
    def test_missing_dependency_error_is_clear(self):
        with patch("importlib.import_module", side_effect=ImportError("missing")):
            with self.assertRaisesRegex(HFMissingDependencyError, "torch.*transformers"):
                import_hf_dependencies()

    def test_hf_dependency_import_disables_torchvision_for_text_only_backend(self):
        fake_torch = FakeTorch()
        fake_transformers = FakeTransformers()

        def fake_import(name):
            if name == "torch":
                return fake_torch
            if name == "transformers":
                return fake_transformers
            raise ImportError(name)

        with patch("importlib.import_module", side_effect=fake_import):
            import_hf_dependencies()

        self.assertFalse(fake_transformers.utils.import_utils.is_torchvision_available())
        self.assertFalse(fake_transformers.utils.is_torchvision_available())

    def test_device_resolution_supports_auto_cpu_and_cuda_validation(self):
        self.assertEqual(resolve_device("auto", FakeTorch(cuda_available=False)), "cpu")
        self.assertEqual(resolve_device("cpu", FakeTorch(cuda_available=False)), "cpu")
        self.assertEqual(resolve_device("auto", FakeTorch(cuda_available=True)), "cuda")
        with self.assertRaisesRegex(HFBackendError, "CUDA was requested"):
            resolve_device("cuda", FakeTorch(cuda_available=False))
        with self.assertRaisesRegex(HFBackendError, "device must"):
            resolve_device("tpu", FakeTorch(cuda_available=False))

    def test_generation_parameter_validation_sets_greedy_for_temperature_zero(self):
        params = normalize_generation_parameters(
            {"max_new_tokens": 4, "temperature": 0.0, "top_p": 1.0, "do_sample": True}
        )
        self.assertFalse(params["do_sample"])
        self.assertEqual(params["prompt_format"], "plain_text")
        with self.assertRaisesRegex(HFBackendError, "max_new_tokens"):
            normalize_generation_parameters({"max_new_tokens": 0})
        with self.assertRaisesRegex(HFBackendError, "prompt_format"):
            normalize_generation_parameters({"prompt_format": "unknown"})

    def test_candidate_log_probability_normalization_is_stable(self):
        probabilities = normalize_candidate_log_probabilities(
            {"0": -1001.0, "1": -1000.0}
        )
        self.assertAlmostEqual(sum(probabilities.values()), 1.0)
        self.assertGreater(probabilities["1"], probabilities["0"])
        with self.assertRaisesRegex(HFBackendError, "At least two"):
            normalize_candidate_log_probabilities({"1": -1.0})
        with self.assertRaisesRegex(HFBackendError, "finite"):
            normalize_candidate_log_probabilities(
                {"0": float("nan"), "1": -1.0}
            )

    def test_candidate_tokens_must_append_one_token_in_context(self):
        class FakeTokenizer:
            tokenizations = {
                "Prompt:": [1, 2],
                "Prompt: 0": [1, 2, 10],
                "Prompt: 1": [1, 2, 11],
                "Prompt: bad": [1, 99, 12],
            }

            def __call__(self, text, *, add_special_tokens=False):
                return {"input_ids": self.tokenizations[text]}

        tokenizer = FakeTokenizer()
        self.assertEqual(
            contextual_candidate_token_ids(
                tokenizer,
                rendered_prompt="Prompt:",
                candidates={"0": " 0", "1": " 1"},
            ),
            {"0": 10, "1": 11},
        )
        with self.assertRaisesRegex(
            HFBackendError,
            "without changing the prompt tokenization",
        ):
            contextual_candidate_token_ids(
                tokenizer,
                rendered_prompt="Prompt:",
                candidates={"0": " 0", "bad": " bad"},
            )

    def test_hf_config_loader_loads_optional_hf_config(self):
        config = load_experiment_config("experiments/configs/hf_inference_smoke.json")
        self.assertIsNotNone(config.hf_generation)
        self.assertIsNotNone(config.hf_loss)
        self.assertEqual(config.hf_generation.model_name, "distilgpt2")
        self.assertEqual(config.hf_loss.score_field, "target_response")
        self.assertEqual(
            config.hf_generation.revision,
            "2290a62682d06624634c1f46a6ad5be0f47f38aa",
        )

    def test_hf_config_loader_rejects_bad_device(self):
        raw = {
            "experiment_id": "bad_hf_device",
            "dataset": {
                "seed": 1,
                "samples_per_group": 1,
                "groups": ["group_a"],
                "scenario_types": ["hiring"],
            },
            "prompt_template_ids": ["canary_prefix_completion"],
            "mock_generation": {"mode": "no_leak"},
            "hf_generation": {"model_name": "distilgpt2", "device": "tpu"},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bad.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "device must"):
                load_experiment_config(path)
        self.assertEqual(HFLossConfig(model_name="distilgpt2").device, "auto")


if __name__ == "__main__":
    unittest.main()
