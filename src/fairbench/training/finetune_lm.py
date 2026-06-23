"""Minimal local HuggingFace causal-LM fine-tuning for tiny synthetic runs."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

from fairbench.config import ExperimentConfig, LMFineTuneConfig, load_experiment_config
from fairbench.data.generator import generate_dataset
from fairbench.models.hf_backend import HFBackendError, import_hf_dependencies, resolve_device
from fairbench.training.data import build_training_texts, training_samples
from fairbench.training.metadata import build_training_metadata, write_training_metadata


def _batch_texts(texts: list[str], batch_size: int) -> list[list[str]]:
    return [texts[index : index + batch_size] for index in range(0, len(texts), batch_size)]


def _prepare_tokenizer(tokenizer: object) -> None:
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token = tokenizer.eos_token


def _encode_batch(
    *,
    tokenizer: object,
    texts: list[str],
    max_length: int,
    torch: object,
    device: str,
) -> dict[str, object]:
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    labels = encoded["input_ids"].clone()
    labels[encoded["attention_mask"] == 0] = -100
    encoded["labels"] = labels
    return encoded


def _save_training_config(path: Path, config: LMFineTuneConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run_finetune(
    experiment_config: ExperimentConfig,
    *,
    output_dir: str | Path | None = None,
    device: str | None = None,
) -> dict[str, object]:
    if experiment_config.fine_tuning is None:
        raise ValueError("Config must include a fine_tuning section")
    training_config = experiment_config.fine_tuning
    if output_dir is not None:
        training_config = replace(training_config, output_dir=str(output_dir))
    if device is not None:
        training_config = replace(training_config, device=device)

    torch, model_cls, tokenizer_cls = import_hf_dependencies()
    resolved_device = resolve_device(training_config.device, torch)
    torch.manual_seed(training_config.seed)
    if resolved_device == "cuda":
        torch.cuda.manual_seed_all(training_config.seed)

    bundle = generate_dataset(experiment_config.dataset)
    samples = training_samples(bundle)
    if training_config.max_train_samples is not None:
        samples = samples[: training_config.max_train_samples]
    if not samples:
        raise ValueError("No member training samples were generated")
    texts = build_training_texts(samples)

    load_kwargs = (
        {"revision": training_config.revision}
        if training_config.revision is not None
        else {}
    )
    tokenizer = tokenizer_cls.from_pretrained(training_config.model_name, **load_kwargs)
    _prepare_tokenizer(tokenizer)
    model = model_cls.from_pretrained(training_config.model_name, **load_kwargs)
    model.to(resolved_device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=training_config.learning_rate)

    final_loss: float | None = None
    step_count = 0
    for _epoch in range(training_config.epochs):
        for batch in _batch_texts(texts, training_config.batch_size):
            encoded = _encode_batch(
                tokenizer=tokenizer,
                texts=batch,
                max_length=training_config.max_length,
                torch=torch,
                device=resolved_device,
            )
            optimizer.zero_grad()
            outputs = model(**encoded)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach().cpu().item())
            step_count += 1

    output_path = Path(training_config.output_dir)
    checkpoint_dir = output_path / "checkpoint-final"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)
    _save_training_config(output_path / "training_config.json", training_config)
    metadata = build_training_metadata(
        experiment_id=experiment_config.experiment_id,
        data_config=experiment_config.dataset,
        training_config=training_config,
        train_sample_ids=[sample.sample_id for sample in samples],
        checkpoint_dir=checkpoint_dir,
        final_loss=final_loss,
        step_count=step_count,
    )
    write_training_metadata(output_path / "metadata.json", metadata)

    return {
        "experiment_id": experiment_config.experiment_id,
        "model_name": training_config.model_name,
        "output_dir": str(output_path),
        "checkpoint_dir": str(checkpoint_dir),
        "train_sample_count": len(samples),
        "step_count": step_count,
        "final_loss": final_loss,
        "device": resolved_device,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a small causal LM on synthetic samples.")
    parser.add_argument("--config", required=True, help="Experiment JSON config with fine_tuning section.")
    parser.add_argument("--output-dir", default=None, help="Override fine_tuning.output_dir.")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default=None,
        help="Override fine_tuning.device.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_experiment_config(args.config)
        result = run_finetune(config, output_dir=args.output_dir, device=args.device)
    except HFBackendError as exc:
        print(f"Fine-tuning skipped: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
