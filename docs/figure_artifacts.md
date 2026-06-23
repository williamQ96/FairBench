# FairBench Figure Artifacts

Report aggregation writes paper-oriented figure data under `reports/figures/`.
The outputs are dependency-free and derive from the same report aggregation
records used by the Markdown tables and result card.

Generated files:

- `data/robustness_intervals.csv`: estimates, intervals, resample counts, and
  permutation diagnostics;
- `data/groupwise_exposure.csv`: group-level exposure and extraction metrics;
- `data/pair_hardness.csv`: easy/hard matched-control comparison;
- `data/privacy_gap_by_seed.csv`: seed-level privacy-gap effects;
- `data/refusal_anchor_validation.csv`: Refusal lower/upper/control anchor
  sensitivity and uncertainty;
- `data/refusal_power_analysis.csv`: prospective exact-power and minimum-pair
  assumptions, not observed effects;
- `data/probability_calibration_anchor_validation.csv`: matched Brier, ECE,
  accuracy, confidence, and direction-cancellation anchor diagnostics;
- `data/calibration_model_evaluation.csv`: revision-pinned model probability
  protocol diagnostics with reportable and smoke-only values separated;
- `normalized_margin_privacy_gap_by_seed.svg`: seed effects plus aggregate
  bootstrap interval.

The SVG is a descriptive visualization, not a substitute for reporting the
three-seed limitation or the underlying CSV values. Regenerate all figure
artifacts with:

```powershell
python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports
```
