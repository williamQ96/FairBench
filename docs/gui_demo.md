# FairBench Local GUI Demo

The FairBench GUI demo is a dependency-free local web app built on the Python
standard library. It displays current FairBench-Privacy result-card artifacts
and previews the future FairBench v1 benchmark workflow with deterministic
MOCK outputs.

## Launch

From the repository root:

```powershell
python -m fairbench.gui.app
```

Default URL:

```text
http://127.0.0.1:8765
```

Render-check without starting a server:

```powershell
python -m fairbench.gui.app --check
```

## REAL Current Results

The current result panel reads:

```text
reports/result-cards/fairbench_privacy_result_card.json
```

It displays the current FairBench-Privacy result-card values:

- normalized margin privacy gap: `0.248642`
- 95% CI: `[0.138716, 0.396861]`
- permutation p-value: `0.000999`
- exact extraction: `0.0`
- near extraction: `0.0`
- easy controls mean margin: `0.292594`
- hard controls mean margin: `0.067361`

The module-card panel reads:

```text
docs/modules/fairbench_privacy_module_card.md
```

It shows the module scope, intended uses, unsupported uses, metrics, safety
boundary, and limitations.

## MOCK Future FairBench v1 Workflow

The "FairBench v1 Benchmark Workflow" section is explicitly MOCK. It previews:

```text
model file/name + FairBench problem set -> answer set -> score report
```

Every mock output includes:

```text
MOCK: this does not run the model yet.
```

The mock workflow:

- does not load model weights;
- does not run inference;
- does not download models;
- uses a fixed seed for deterministic answers and scores;
- reads a small sample from an existing JSON or JSONL problem set when provided;
- falls back to a built-in tiny mock problem set otherwise;
- writes optional small mock artifacts under `reports/gui-demo/`.

Generated mock artifacts:

- `reports/gui-demo/mock_answer_set.jsonl`
- `reports/gui-demo/mock_score_report.json`
- `reports/gui-demo/mock_result_card.json`
- `reports/gui-demo/mock_manifest.json`

`reports/gui-demo/` is ignored by git because these are generated demo outputs.

## Claim Boundary

The GUI does not broaden the current research claims:

- FairBench-Privacy uses synthetic data and synthetic groups only.
- No real PII is used or extracted.
- No real demographic claims are made.
- No closed-source membership proof is claimed.
- Exact and near extraction remain absent in current tiny runs.
- Binary pairwise MIA is secondary because it saturates.
- Normalized pairwise loss margin is the primary current signal.
- Future FairBench v1 workflow panels are MOCK and are not real benchmark
  results.

## Troubleshooting

If the result-card panel says the result card is missing, regenerate reports:

```powershell
python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports
```

If port `8765` is in use, choose another port:

```powershell
python -m fairbench.gui.app --port 8766
```
