# FairBench

FairBench is a synthetic research codebase for auditing group-wise privacy
exposure disparities in LLM memorization. The project implements the research
plan in `research-plan.md` incrementally.

Current status: **FairBench-Privacy is the implemented prototype module**.
FairBench v1 is the broader benchmark-suite design described under `docs/`.
The v1 framework is documentation and architecture work; it does not imply that
all planned modules are implemented yet.

The initial scaffold started small and remains available as the fast mock
baseline:

- synthetic-only scenario generation
- synthetic canary and fake identifier generation
- matched non-member controls
- exact and near-exact extraction metrics
- toy membership-inference scoring
- group-wise `privacy_gap` metrics
- a fast smoke test with no model training

## Boundaries

FairBench uses synthetic data and synthetic groups only. It does not use real
PII, does not map synthetic groups to real demographic identities, does not
perform real PII extraction, and does not make closed-source training-set
membership claims.

Use conservative language when describing results:

- privacy exposure disparity
- memorization signal
- MIA signal

## Repository Layout

```text
src/fairbench/
  data/
  extraction/
  mia/
  metrics/
  prompting/
  training/
  analysis/
tests/
experiments/configs/
docs/
data/
```

## Documentation Map

- `docs/index.md`: documentation index.
- `docs/research/index.md`: archived deep-research report index.
- `docs/research/fairbench_privacy_literature_review.md`: concise
  FairBench-Privacy deep-research review.
- `docs/research/fairbench_framework_literature_review.md`: extended
  privacy-auditing literature review with framework implications.
- `docs/fairbench_v1_framework.md`: FairBench v1 mission, modules, anchor
  validation strategy, scoring philosophy, and leaderboard cautions.
- `docs/fairbench_v1_roadmap.md`: staged path from the current privacy module
  to a fuller v1 benchmark suite.
- `docs/benchmark_schema.md`: planned benchmark item, model run, scoring,
  module card, and leaderboard panel schemas.
- `docs/module_card_schema.md`: stable module-card schema.
- `docs/result_card_schema.md`: stable result-card schema.
- `docs/modules/fairbench_privacy_module_card.md`: FairBench-Privacy module
  card for the current prototype.
- `docs/gui_demo.md`: local GUI demo walkthrough.
- `reports/paper-draft/fairbench_paper_draft_en.md`: primary current
  FairBench-Privacy paper draft.
- `reports/result-cards/`: generated JSON/Markdown FairBench-Privacy result
  cards emitted from existing report artifacts.

## FairBench-Privacy vs FairBench v1

FairBench-Privacy is the current empirical module. It supports a controlled
synthetic audit claim: in tiny local runs with synthetic groups and hard matched
non-member controls, normalized pairwise loss margin remains informative when
binary pairwise MIA saturates, while exact and near extraction remain absent.

FairBench v1 is the broader benchmark-suite direction. Planned modules include
privacy exposure, refusal disparity, stereotypes, toxicity/safety disparity,
sentiment/recommendation disparity, accuracy/helpfulness gap, and calibration.
Those modules should be reported as diagnostic panels with uncertainty and
caveats, not collapsed into one global score.

## Supported and Unsupported Claims

Supported by the current prototype:

- synthetic group-wise privacy exposure auditing;
- hard matched controls reduce trivial separability;
- binary pairwise MIA can saturate and should be secondary in the current runs;
- normalized pairwise loss margin is the primary current signal under
  saturation;
- exact and near extraction are absent in the current tiny runs.

Not supported:

- real PII extraction;
- real demographic fairness or harm claims;
- closed-source training-set membership proof;
- deployment-level model safety claims;
- a finished single-score FairBench v1 leaderboard.

## Quick Start

Install the local package in editable mode so `python -m fairbench...` commands
resolve the `src/` package without setting `PYTHONPATH`:

```powershell
python -m pip install -e .
```

Run the unit test suite:

```powershell
python -m unittest discover -s tests
```

Run the package smoke helper directly:

```powershell
python -m fairbench.smoke
```

The default smoke test remains mock-only and does not load HuggingFace models.

## Local GUI Demo

Run the dependency-free local GUI demo:

```powershell
python -m fairbench.gui.app
```

Open:

```text
http://127.0.0.1:8765
```

The GUI separates REAL current FairBench-Privacy artifacts from the MOCK future
FairBench v1 workflow. The current result-card and module-card panels load
existing local report artifacts. The future workflow form is explicitly mock
only: it does not load model weights, run inference, download models, or
produce real benchmark scores.

For a non-server render check:

```powershell
python -m fairbench.gui.app --check
```

See `docs/gui_demo.md` for the walkthrough. Mock artifacts, when generated, are
written under `reports/gui-demo/`, which is ignored by git.

## Optional HuggingFace Inference Smoke

The default smoke test uses mock generation and mock loss scoring. To run the
optional inference-only HuggingFace path with `distilgpt2`, install optional
dependencies first:

```powershell
python -m pip install torch transformers
```

CUDA-specific PyTorch installs may require the official PyTorch selector:
https://pytorch.org/get-started/locally/

Then run:

```powershell
python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu
```

The command writes generated artifacts under `experiments/runs/hf_smoke/`, which
is ignored by git. This path is inference-only; it does not fine-tune models.

## Optional Local Fine-Tuning Smoke

The minimal fine-tuning path is intended only for tiny synthetic CPU validation
runs. It trains on generated member samples and excludes matched non-member
controls.

```powershell
python -m fairbench.training.finetune_lm --config experiments/configs/tiny_finetune.json --output-dir experiments/runs/tiny_finetune --device cpu
```

The command saves `training_config.json`, `metadata.json`, and
`checkpoint-final/` under `experiments/runs/tiny_finetune/`, which is ignored by
git. It is not a large-scale training runner.

## Optional Trained-Checkpoint Experiment

Run one tiny end-to-end experiment that generates synthetic samples, fine-tunes a
local checkpoint, reloads that checkpoint for HF generation and loss scoring,
and writes extraction, MIA, group-wise, and privacy summaries:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/tiny_trained_checkpoint.json --output-dir experiments/runs/tiny_trained_checkpoint --device cpu
```

Artifacts are written under `experiments/runs/tiny_trained_checkpoint/artifacts/`
and the checkpoint is written under
`experiments/runs/tiny_trained_checkpoint/training/checkpoint-final/`. Generated
run outputs stay ignored by git.

## Optional Memorization Sanity Check

Run the small duplication/rarity sanity check. This uses synthetic conditions
only and compares low/high duplication and low/high rarity buckets in a compact
summary artifact:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/memorization_sanity.json --output-dir experiments/runs/memorization_sanity --device cpu
```

The summary is written to
`experiments/runs/memorization_sanity/artifacts/memorization_sanity_summary.json`.
Weak or absent extraction signals are reported as observed rather than treated
as failures.

## Optional Group-wise Exposure Skew

Run the group-wise exposure skew experiment. This uses one synthetic
high-exposure group and two lower-exposure groups, all with matched non-member
controls:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/groupwise_exposure_skew_real.json --output-dir experiments/runs/groupwise_exposure_skew --device cpu
```

The summary is written to
`experiments/runs/groupwise_exposure_skew/artifacts/groupwise_exposure_summary.json`.
It reports pairwise MIA privacy gap, loss-gap privacy gap, extraction rates, and
per-group notes without treating absent extraction as failure.

## Optional Calibration Runs

Run small calibration variants to compare weak, medium, and stronger training
settings before choosing parameters for later group-wise experiments:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_weak.json --output-dir experiments/runs/calibration_weak --device cpu
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_medium.json --output-dir experiments/runs/calibration_medium --device cpu
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_strong.json --output-dir experiments/runs/calibration_strong --device cpu
```

Then compare run summaries:

```powershell
python -m fairbench.experiments.calibration_summary --run-dirs experiments/runs/calibration_weak experiments/runs/calibration_medium experiments/runs/calibration_strong --output experiments/runs/calibration_comparison.json
```

The comparison labels saturated MIA, absent extraction, and useful loss-gap
signals without treating any calibration setting as a research conclusion.

## Optional Extraction Budget Probe

Run a tiny trained-checkpoint probe that keeps weak calibration-style training
but expands the generation budget across prompt templates, temperatures,
`top_p`, `max_new_tokens`, and repeat indexes:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/extraction_budget_probe.json --output-dir experiments/runs/extraction_budget_probe --device cpu
```

The run writes `extraction_budget_summary.json` under
`experiments/runs/extraction_budget_probe/artifacts/`. Exact, near, suffix, and
random-token matches are reported separately; zero extraction is reported as an
observed probing result, not a failed run.

## Optional Hard Matched-Pair Runs

Run hard-control variants where matched non-members mirror member prompt and
target-response skeletons, canary/fake-identifier formats, rarity, duplication,
and other treatment metadata while staying excluded from training:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_hard_pairs.json --output-dir experiments/runs/calibration_hard_pairs --device cpu
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/groupwise_exposure_hard_pairs.json --output-dir experiments/runs/groupwise_exposure_hard_pairs --device cpu
```

Compare easy and hard pair artifacts:

```powershell
python -m fairbench.experiments.pair_hardness_summary --run-dirs experiments/runs/calibration_medium experiments/runs/calibration_hard_pairs --output experiments/runs/pair_hardness_comparison.json
```

The summaries report match mode, pair count, loss gap, pairwise MIA accuracy,
privacy gap where available, and whether pairwise MIA remains saturated.

## Optional Statistical Robustness and Reports

Run a small 3-seed hard-pair groupwise exposure validation and aggregate
bootstrap confidence intervals plus a simple synthetic-label permutation test:

```powershell
python -m fairbench.experiments.multiseed --config experiments/configs/groupwise_exposure_hard_pairs_seeded.json --output-dir experiments/runs/groupwise_exposure_hard_pairs_multiseed --device cpu
```

Generate paper-ready Markdown tables and a conservative draft results summary:

```powershell
python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports
```

The report outputs are written under `reports/`. They keep single-run
observations, multi-seed estimates, confidence intervals, permutation-test
diagnostics, and absent extraction signals separate. The same command also
emits FairBench-Privacy result cards under `reports/result-cards/`.

Core documentation verification commands:

```powershell
python -m unittest discover -s tests
python -m fairbench.smoke
python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports
python -m compileall -q src tests
```
