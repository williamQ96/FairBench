# FairBench Current Status

## Project State

FairBench currently has one implemented and validated prototype module:
**FairBench-Privacy**. This module audits group-wise privacy exposure disparity
under controlled synthetic data-treatment differences.

FairBench v1 is the broader planned benchmark framework. It is documented as a
future benchmark suite with module cards, result cards, diagnostic panels, and
careful leaderboard boundaries. The v1 framework is not fully implemented yet.

## Implemented Pipeline

The current FairBench-Privacy pipeline includes:

1. Synthetic scenario and target-response generation.
2. Synthetic group assignment, canaries, and fake identifiers.
3. Matched member and non-member control construction.
4. Tiny local causal-LM fine-tuning on member samples only.
5. HuggingFace generation and loss scoring paths for local checkpoints.
6. Extraction evaluation with exact and near matching.
7. Binary pairwise MIA and continuous loss-margin scoring.
8. Group-wise privacy-gap summaries.
9. Multi-seed robustness diagnostics with bootstrap confidence intervals and a
   synthetic-label permutation test.
10. Paper/report aggregation, result cards, module cards, and a local GUI demo.

The default smoke test remains mock-only and does not load model weights.

## Current Validated Results

The current result card and report tables support the following prototype-scoped
FairBench-Privacy results:

- `normalized_margin_privacy_gap`: `0.248642`
- 95% CI for `normalized_margin_privacy_gap`: `[0.138716, 0.396861]`
- pair-level high-minus-lower normalized margin: `0.225454`
- 95% CI for pair-level high-minus-lower normalized margin:
  `[0.127077, 0.336724]`
- pair-level permutation p-value: `0.001996`
- exact extraction: `0.0`
- near extraction: `0.0`
- easy controls mean margin: `0.292594`
- hard controls mean margin: `0.067361`

Interpretation: in the current tiny synthetic runs, exact and near extraction
remain absent, and binary pairwise MIA saturates. Normalized pairwise loss
margin is therefore the primary current signal. Hard matched controls reduce
trivial separability, while the synthetic high-exposure group still shows a
larger normalized-margin privacy exposure signal under those controls.

## Claim Boundaries

All current claims are limited to controlled, tiny, local, synthetic benchmark
experiments.

The current project does not support:

- real PII extraction;
- real demographic claims;
- closed-source training-set membership proof;
- deployment-level model safety claims;
- a completed FairBench v1 leaderboard;
- a single global fairness or safety score.

FairBench-Privacy uses synthetic data and synthetic groups only. MIA and
memorization signals are privacy exposure audit signals, not full fairness
metrics.

## GUI Demo

Run the local GUI demo:

```powershell
python -m fairbench.gui.app
```

Run a non-server render check:

```powershell
python -m fairbench.gui.app --check
```

The GUI separates current and future surfaces:

- REAL panels show the current FairBench-Privacy result card and module card.
- MOCK panels preview the future FairBench v1 workflow. They do not load model
  weights, run inference, download models, or produce real benchmark scores.

Generated GUI demo artifacts are written under `reports/gui-demo/`, which is
ignored by git.

## Main References Inside This Repo

- `README.md`
- `docs/index.md`
- `docs/fairbench_v1_framework.md`
- `docs/fairbench_v1_roadmap.md`
- `docs/benchmark_schema.md`
- `docs/module_card_schema.md`
- `docs/result_card_schema.md`
- `docs/gui_demo.md`
- `docs/modules/fairbench_privacy_module_card.md`
- `reports/result-cards/fairbench_privacy_result_card.json`
- `reports/paper-draft/fairbench_paper_draft_en.md`
- `reports/paper-draft/fairbench_paper_draft_zh.md`
