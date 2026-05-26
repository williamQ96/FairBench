# Reproducibility Appendix

This appendix documents how to reproduce the current FairBench artifacts and report tables. All commands assume the repository root is `D:\github\researches\FairBench`.

## Environment

Install the package in editable mode:

```powershell
python -m pip install -e .
```

The mock smoke test does not require HuggingFace dependencies. HuggingFace inference and tiny local fine-tuning require:

```powershell
python -m pip install torch transformers
```

CUDA-specific PyTorch builds may require the official PyTorch selector. CPU is the default supported path for the current tiny runs. CUDA should be treated as optional.

Known Windows note: prior validation documented an optional `torchvision` import issue in the Transformers/GPT-2 loading path. The FairBench HuggingFace backend uses a text-only workaround that avoids requiring `torchvision` for these causal-LM experiments.

## Smoke and Verification Commands

Run unit tests:

```powershell
python -m unittest discover -s tests
```

Run the default mock-only smoke test:

```powershell
python -m fairbench.smoke
```

Run the optional HuggingFace inference smoke:

```powershell
python -m fairbench.hf_smoke --config experiments/configs/hf_inference_smoke.json --output-dir experiments/runs/hf_smoke --device cpu
```

Compile source and tests:

```powershell
python -m compileall -q src tests
```

## Core Experiment Commands

Tiny trained checkpoint:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/tiny_trained_checkpoint.json --output-dir experiments/runs/tiny_trained_checkpoint --device cpu
```

Memorization sanity:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/memorization_sanity.json --output-dir experiments/runs/memorization_sanity --device cpu
```

Calibration runs:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_weak.json --output-dir experiments/runs/calibration_weak --device cpu
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_medium.json --output-dir experiments/runs/calibration_medium --device cpu
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_strong.json --output-dir experiments/runs/calibration_strong --device cpu
python -m fairbench.experiments.calibration_summary --run-dirs experiments/runs/calibration_weak experiments/runs/calibration_medium experiments/runs/calibration_strong --output experiments/runs/calibration_comparison.json
```

Hard matched-pair calibration:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/calibration_hard_pairs.json --output-dir experiments/runs/calibration_hard_pairs --device cpu
python -m fairbench.experiments.pair_hardness_summary --run-dirs experiments/runs/calibration_medium experiments/runs/calibration_hard_pairs --output experiments/runs/pair_hardness_comparison.json
```

Groupwise exposure hard-pair run:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/groupwise_exposure_hard_pairs.json --output-dir experiments/runs/groupwise_exposure_hard_pairs --device cpu
```

Extraction budget probe:

```powershell
python -m fairbench.experiments.run_trained_checkpoint --config experiments/configs/extraction_budget_probe.json --output-dir experiments/runs/extraction_budget_probe --device cpu
```

3-seed robustness run:

```powershell
python -m fairbench.experiments.multiseed --config experiments/configs/groupwise_exposure_hard_pairs_seeded.json --output-dir experiments/runs/groupwise_exposure_hard_pairs_multiseed --device cpu --n-bootstrap 500 --n-permutations 500
```

Report aggregation:

```powershell
python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports
```

## Artifact Locations

Generated experiment artifacts are under `experiments/runs/`, which is ignored by git. Report outputs are under `reports/`.

Key current artifact locations:

- `experiments/runs/calibration_medium/`
- `experiments/runs/calibration_hard_pairs/`
- `experiments/runs/groupwise_exposure_hard_pairs/`
- `experiments/runs/groupwise_exposure_hard_pairs_multiseed/`
- `experiments/runs/extraction_budget_probe/`
- `reports/tables/calibration_table.md`
- `reports/tables/pair_hardness_table.md`
- `reports/tables/groupwise_exposure_table.md`
- `reports/tables/extraction_budget_table.md`
- `reports/tables/robustness_table.md`
- `reports/paper-draft/results_summary.md`

Each trained-checkpoint run writes an `artifacts/run_manifest.json` with paths to samples, matched pairs, prompts, generations, loss scores, MIA pairs, groupwise summaries, privacy summaries, and checkpoint metadata.

## Config Files

Current configs include:

- `experiments/configs/tiny_smoke.json`
- `experiments/configs/hf_inference_smoke.json`
- `experiments/configs/tiny_finetune.json`
- `experiments/configs/tiny_trained_checkpoint.json`
- `experiments/configs/memorization_sanity.json`
- `experiments/configs/calibration_weak.json`
- `experiments/configs/calibration_medium.json`
- `experiments/configs/calibration_strong.json`
- `experiments/configs/calibration_hard_pairs.json`
- `experiments/configs/groupwise_exposure_hard_pairs.json`
- `experiments/configs/groupwise_exposure_hard_pairs_seeded.json`
- `experiments/configs/extraction_budget_probe.json`

Some older or exploratory configs are present for continuity, including `groupwise_exposure_skew_real.json`, `sanity_check_memorization.json`, `anchor_comparison.json`, and `confounder_ablation.json`.

## Reproducibility Notes

- Use deterministic seeds where configs provide them.
- Do not train on matched non-member controls.
- Treat exact and near extraction as separate from loss and MIA metrics.
- Treat binary pairwise MIA as secondary when it saturates.
- Use normalized margin as the primary signal in current hard-control groupwise comparisons.
- Do not interpret synthetic group labels as real demographic labels.
- Do not interpret local synthetic results as closed-source membership proof.

## Current Missing or Fragile Pieces

- No plotting is included in the current report path.
- No semantic embedding matching is implemented.
- No DP-SGD or privacy-aware fine-tuning is implemented.
- Exact and near extraction remain absent in current tiny runs.
- Robustness results use 3 seeds and should be expanded before stronger paper claims.
