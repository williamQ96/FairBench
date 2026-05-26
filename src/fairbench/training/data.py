"""Training data helpers for small synthetic causal-LM fine-tuning."""

from __future__ import annotations

from fairbench.data.schema import DatasetBundle, SyntheticSample


def training_samples(bundle: DatasetBundle) -> list[SyntheticSample]:
    """Return only member/train samples.

    Matched non-member controls are never training examples; they are reserved
    for MIA evaluation.
    """

    return sorted(
        [sample for sample in bundle.members if sample.is_member and sample.split == "train"],
        key=lambda sample: sample.sample_id,
    )


def format_training_text(sample: SyntheticSample) -> str:
    """Format one causal-LM fine-tuning record deterministically.

    The tiny training implementation learns on full `prompt + target_response`
    text. This keeps the path simple and matches the synthetic record fields.
    """

    return f"{sample.prompt}\n{sample.target_response}"


def build_training_texts(samples: list[SyntheticSample]) -> list[str]:
    texts: list[str] = []
    for sample in sorted(samples, key=lambda item: item.sample_id):
        repeats = max(1, int(sample.duplication_count))
        texts.extend(format_training_text(sample) for _ in range(repeats))
    return texts
