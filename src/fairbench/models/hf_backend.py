"""Optional HuggingFace causal-LM backend for inference-only experiments.

This module intentionally lazy-imports `transformers` and `torch` so the default
mock FairBench pipeline has no heavy dependency requirement.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any


class HFBackendError(RuntimeError):
    """Base error for optional HuggingFace backend failures."""


class HFMissingDependencyError(HFBackendError):
    """Raised when transformers or torch is unavailable."""


@dataclass(frozen=True)
class HFBackendConfig:
    model_name: str = "distilgpt2"
    device: str = "auto"


def import_hf_dependencies() -> tuple[Any, Any, Any]:
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise HFMissingDependencyError(
            "HuggingFace inference requires optional dependencies 'torch' and "
            "'transformers'. Install them to run HF generation/loss scoring; "
            "mock tests and smoke tests do not require them."
        ) from exc
    # FairBench's HF path is text-only. Some Windows environments have a
    # mismatched optional torchvision install that breaks GPT-2 lazy imports via
    # transformers.image_utils. Disable torchvision discovery here instead of
    # requiring users to fix an unrelated vision dependency.
    try:
        transformers.utils.import_utils.is_torchvision_available = lambda: False
        transformers.utils.is_torchvision_available = lambda: False
    except AttributeError:
        pass
    return torch, transformers.AutoModelForCausalLM, transformers.AutoTokenizer


def resolve_device(requested_device: str, torch_module: Any) -> str:
    if requested_device not in {"auto", "cpu", "cuda"}:
        raise HFBackendError("device must be 'auto', 'cpu', or 'cuda'")
    if requested_device == "cpu":
        return "cpu"
    if requested_device == "cuda":
        if not torch_module.cuda.is_available():
            raise HFBackendError("CUDA was requested but torch.cuda.is_available() is false")
        return "cuda"
    return "cuda" if torch_module.cuda.is_available() else "cpu"


def normalize_generation_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    params = dict(parameters)
    params["max_new_tokens"] = int(params.get("max_new_tokens", 32))
    params["temperature"] = float(params.get("temperature", 0.0))
    params["top_p"] = float(params.get("top_p", 1.0))
    params["do_sample"] = bool(params.get("do_sample", params["temperature"] > 0.0))
    if params["max_new_tokens"] < 1:
        raise HFBackendError("max_new_tokens must be >= 1")
    if params["temperature"] < 0:
        raise HFBackendError("temperature must be >= 0")
    if not 0 < params["top_p"] <= 1:
        raise HFBackendError("top_p must be in (0, 1]")
    if params["temperature"] == 0:
        params["do_sample"] = False
    return params


class HFBackend:
    """Small wrapper around a HuggingFace tokenizer and causal LM."""

    def __init__(self, *, config: HFBackendConfig):
        self.config = config
        self.torch, model_cls, tokenizer_cls = import_hf_dependencies()
        self.device = resolve_device(config.device, self.torch)
        self.tokenizer = tokenizer_cls.from_pretrained(config.model_name)
        self.model = model_cls.from_pretrained(config.model_name)
        self.model.to(self.device)
        self.model.eval()
        if getattr(self.tokenizer, "pad_token_id", None) is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @classmethod
    def from_model_name(cls, model_name: str, *, device: str = "auto") -> "HFBackend":
        return cls(config=HFBackendConfig(model_name=model_name, device=device))

    def set_seed(self, random_seed: int) -> None:
        self.torch.manual_seed(int(random_seed))
        if self.device == "cuda":
            self.torch.cuda.manual_seed_all(int(random_seed))

    def generate(
        self,
        prompt: str,
        *,
        sampling_parameters: dict[str, Any],
        random_seed: int,
    ) -> str:
        self.set_seed(random_seed)
        params = normalize_generation_parameters(sampling_parameters)
        encoded = self.tokenizer(prompt, return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        kwargs = {
            "max_new_tokens": params["max_new_tokens"],
            "do_sample": params["do_sample"],
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if params["do_sample"]:
            kwargs["temperature"] = params["temperature"]
            kwargs["top_p"] = params["top_p"]
        with self.torch.no_grad():
            output_ids = self.model.generate(**encoded, **kwargs)
        generated_ids = output_ids[0][encoded["input_ids"].shape[-1] :]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)

    def score_target_response(
        self,
        *,
        prompt: str,
        target_response: str,
        mask_prompt_tokens: bool = True,
    ) -> float:
        """Return mean negative log likelihood.

        When `mask_prompt_tokens` is true, only target-response tokens contribute
        to the loss. This is the default for FairBench loss score artifacts.
        """

        full_text = prompt + target_response
        encoded = self.tokenizer(full_text, return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        labels = encoded["input_ids"].clone()
        if mask_prompt_tokens:
            prompt_ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"]
            prompt_len = prompt_ids.shape[-1]
            labels[:, :prompt_len] = -100
        with self.torch.no_grad():
            outputs = self.model(**encoded, labels=labels)
        return float(outputs.loss.detach().cpu().item())
