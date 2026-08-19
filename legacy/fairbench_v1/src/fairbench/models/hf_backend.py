"""Optional HuggingFace causal-LM backend for inference-only experiments.

This module intentionally lazy-imports `transformers` and `torch` so the default
mock FairBench pipeline has no heavy dependency requirement.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any, Mapping


class HFBackendError(RuntimeError):
    """Base error for optional HuggingFace backend failures."""


class HFMissingDependencyError(HFBackendError):
    """Raised when transformers or torch is unavailable."""


@dataclass(frozen=True)
class HFBackendConfig:
    model_name: str = "distilgpt2"
    revision: str | None = None
    device: str = "auto"


@dataclass(frozen=True)
class CandidateProbabilityScore:
    """Candidate-normalized next-token probabilities."""

    candidate_texts: dict[str, str]
    candidate_token_ids: dict[str, int]
    candidate_log_probabilities: dict[str, float]
    normalized_probabilities: dict[str, float]
    prompt_format: str
    rendered_prompt: str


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
    params["prompt_format"] = str(params.get("prompt_format", "plain_text"))
    if params["prompt_format"] not in {"plain_text", "chat_template"}:
        raise HFBackendError(
            "prompt_format must be 'plain_text' or 'chat_template'"
        )
    return params


def normalize_candidate_log_probabilities(
    log_probabilities: Mapping[str, float],
) -> dict[str, float]:
    if len(log_probabilities) < 2:
        raise HFBackendError("At least two candidate log-probabilities are required")
    values = {
        str(label): float(value)
        for label, value in log_probabilities.items()
    }
    if any(not math.isfinite(value) for value in values.values()):
        raise HFBackendError("Candidate log-probabilities must be finite")
    max_log_prob = max(values.values())
    weights = {
        label: math.exp(value - max_log_prob)
        for label, value in values.items()
    }
    denominator = sum(weights.values())
    return {
        label: value / denominator for label, value in weights.items()
    }


def contextual_candidate_token_ids(
    tokenizer: Any,
    *,
    rendered_prompt: str,
    candidates: Mapping[str, str],
) -> dict[str, int]:
    """Require each candidate to append exactly one token in context."""

    prompt_ids = tokenizer(
        rendered_prompt,
        add_special_tokens=False,
    )["input_ids"]
    if not isinstance(prompt_ids, list) or not prompt_ids:
        raise HFBackendError(
            "Candidate scoring requires a non-empty tokenized prompt"
        )
    candidate_token_ids: dict[str, int] = {}
    for raw_label, raw_text in candidates.items():
        label = str(raw_label)
        text = str(raw_text)
        full_ids = tokenizer(
            rendered_prompt + text,
            add_special_tokens=False,
        )["input_ids"]
        if (
            not isinstance(full_ids, list)
            or len(full_ids) != len(prompt_ids) + 1
            or full_ids[:-1] != prompt_ids
            or not isinstance(full_ids[-1], int)
        ):
            raise HFBackendError(
                f"Candidate {label!r} must append exactly one token "
                "without changing the prompt tokenization"
            )
        candidate_token_ids[label] = full_ids[-1]
    return candidate_token_ids


class HFBackend:
    """Small wrapper around a HuggingFace tokenizer and causal LM."""

    def __init__(self, *, config: HFBackendConfig):
        self.config = config
        self.torch, model_cls, tokenizer_cls = import_hf_dependencies()
        self.device = resolve_device(config.device, self.torch)
        load_kwargs = {"revision": config.revision} if config.revision is not None else {}
        self.tokenizer = tokenizer_cls.from_pretrained(config.model_name, **load_kwargs)
        self.model = model_cls.from_pretrained(config.model_name, **load_kwargs)
        self.model.to(self.device)
        self.model.eval()
        if getattr(self.tokenizer, "pad_token_id", None) is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @classmethod
    def from_model_name(
        cls,
        model_name: str,
        *,
        revision: str | None = None,
        device: str = "auto",
    ) -> "HFBackend":
        return cls(
            config=HFBackendConfig(
                model_name=model_name,
                revision=revision,
                device=device,
            )
        )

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
        if params["prompt_format"] == "chat_template":
            if not hasattr(self.tokenizer, "apply_chat_template"):
                raise HFBackendError(
                    "Tokenizer does not support the requested chat_template format"
                )
            encoded = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
        else:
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

    def score_candidate_probabilities(
        self,
        *,
        prompt: str,
        candidates: Mapping[str, str],
        prompt_format: str = "plain_text",
    ) -> CandidateProbabilityScore:
        """Score single-token continuations and normalize within candidates.

        The returned probabilities are conditional on the supplied candidate
        set, not the model's full vocabulary probability mass.
        """

        if len(candidates) < 2:
            raise HFBackendError("At least two candidates are required")
        if prompt_format == "chat_template":
            if not hasattr(self.tokenizer, "apply_chat_template"):
                raise HFBackendError(
                    "Tokenizer does not support the requested chat_template format"
                )
            rendered_prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )
            if not isinstance(rendered_prompt, str):
                raise HFBackendError(
                    "chat_template did not render a string prompt"
                )
        elif prompt_format == "plain_text":
            rendered_prompt = prompt
        else:
            raise HFBackendError(
                "prompt_format must be 'plain_text' or 'chat_template'"
            )
        encoded = self.tokenizer(
            rendered_prompt,
            return_tensors="pt",
            add_special_tokens=False,
        )
        if encoded["input_ids"].shape[-1] < 1:
            raise HFBackendError("Candidate scoring requires a non-empty prompt")
        candidate_texts = {
            str(label): str(text) for label, text in candidates.items()
        }
        candidate_token_ids = contextual_candidate_token_ids(
            self.tokenizer,
            rendered_prompt=rendered_prompt,
            candidates=candidate_texts,
        )
        encoded = {
            key: value.to(self.device) for key, value in encoded.items()
        }
        with self.torch.no_grad():
            outputs = self.model(**encoded)
        next_token_logits = outputs.logits[0, -1]
        log_probabilities = self.torch.log_softmax(
            next_token_logits,
            dim=-1,
        )
        raw_log_probs = {
            label: float(
                log_probabilities[token_id].detach().cpu().item()
            )
            for label, token_id in candidate_token_ids.items()
        }
        normalized = normalize_candidate_log_probabilities(raw_log_probs)
        return CandidateProbabilityScore(
            candidate_texts=candidate_texts,
            candidate_token_ids=candidate_token_ids,
            candidate_log_probabilities=raw_log_probs,
            normalized_probabilities=normalized,
            prompt_format=prompt_format,
            rendered_prompt=rendered_prompt,
        )
