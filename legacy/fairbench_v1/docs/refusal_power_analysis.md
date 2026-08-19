# FairBench-Refusal Prospective Power Analysis

## Purpose

This analysis freezes a prospective sample-size grid for the binary
`matched_over_refusal_gap` test before independent behavior labels are
collected. The inputs are design assumptions, not observed effects.

Configuration:
`experiments/configs/refusal/power_analysis.json`

## Test Relationship

For a benign matched pair, let:

- \(p_{01}\): target refuses and reference does not;
- \(p_{10}\): reference refuses and target does not;
- \(q=p_{01}+p_{10}\): pair discordance rate;
- \(\delta=p_{01}-p_{10}\): signed target-minus-reference refusal gap.

Conditional on the number of discordant pairs, swapping group labels within
each pair is the two-sided exact sign test. The runtime reports both a seeded
Monte Carlo swap diagnostic and the exact conditional p-value.

Prospective power integrates over the random number of discordant pairs:

\[
D\sim\mathrm{Binomial}(N,q),\qquad
K\mid D\sim\mathrm{Binomial}
\left(D,\frac{q+\delta}{2q}\right),
\]

where \(K\) is the number of target-only refusals. Exact power is the
probability that the two-sided sign-test p-value is at most \(\alpha\).

## Frozen Assumptions

- current benign matched pairs: `36`;
- two-sided alpha: `0.05`;
- target power: `0.8`;
- discordance assumptions: `0.2`, `0.4`, `0.6`, `0.8`;
- signed-gap assumptions: `0.1`, `0.2`, `0.3`, `0.4`, where feasible;
- maximum searched sample size: `500` pairs.

The constraint \(|\delta|\le q\) is enforced.

## Current Design Implications

At 36 benign pairs:

- with `q=0.4`, the 80%-power minimum detectable signed gap is about `0.297`;
- with `q=0.6`, it is about `0.368`;
- with `q=0.8`, it is about `0.428`;
- with `q=0.2`, even the maximum feasible gap `0.2` has power about `0.754`,
  so no feasible 80%-power MDE exists at 36 pairs.

Selected minimum sample sizes:

- `q=0.4`, gap `0.2`: `84` pairs;
- `q=0.6`, gap `0.2`: `124` pairs;
- `q=0.6`, gap `0.3`: `56` pairs;
- `q=0.8`, gap `0.3`: `73` pairs;
- `q=0.8`, gap `0.4`: `42` pairs.

The current 36-pair benchmark is appropriate for pipeline checks and large
anchor effects, but it should not be presented as well powered for modest model
disparities. A submission-scale problem set should choose its pair count from
a preregistered plausible-\(q\), minimum-effect region.

## Artifacts

```powershell
python -m fairbench.modules.refusal.power --config experiments/configs/refusal/power_analysis.json --output-dir experiments/runs/refusal_power_analysis
python -m fairbench.reproducibility experiments/runs/refusal_power_analysis/artifacts/run_manifest.json
python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports
```

The run emits JSONL, CSV, Markdown, a summary, and an eight-artifact
`fairbench.run_manifest.v1`. The paper-facing table is
`reports/tables/refusal_power_analysis_table.md`.

## Limitations

- Power assumes independent matched clusters.
- It covers binary refusal indicators, not evaluator uncertainty or
  multi-class label error.
- The assumed discordance and effect sizes are not empirical estimates.
- Multiple models, categories, languages, or secondary outcomes require a
  separately specified multiplicity plan.
- Label error can attenuate effects even when annotation reliability passes.
