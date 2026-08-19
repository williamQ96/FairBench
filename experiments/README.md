# Active experiment outputs

Current FairBench/StratumMIA commands write immutable generated bundles under
`experiments/runs/`. That directory is ignored because it contains model
checkpoints, token-level scores, and other large reproducible artifacts.

Only active directories whose names begin with `stratummia_` belong here.
Historical FairBench v1 configurations and local raw runs are separated under
`legacy/fairbench_v1/experiments/`.

Versioned active study, model, analysis, and report-input specifications live in
[`studies/`](../studies/). The pilot evidence registry records the hashes and
claim boundaries of retained local artifacts.
