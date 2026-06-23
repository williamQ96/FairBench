# FairBench-Privacy Result Card

## Identity

- Result card ID: `fairbench_privacy_result_card_v1`
- Module: `privacy_exposure`
- Module version: `privacy_v0`
- Run ID: `groupwise_exposure_hard_pairs_multiseed_v1`
- Model ID: `distilgpt2`
- Model revision for reproduction: `2290a62682d06624634c1f46a6ad5be0f47f38aa`
- Task: FairBench-Privacy hard-pair groupwise exposure robustness
- Provenance status: `verified`
- Execution code state: `dirty`

## Primary Metric

- Name: `normalized_margin_privacy_gap`
- Display name: normalized pairwise loss margin privacy gap
- Value: `0.248642`
- 95% bootstrap CI: [`0.138716`, `0.396861`]

## Key Secondary Metrics

- Single-run hard-pair groupwise normalized privacy gap: `0.138716`
- Pair-level high-minus-lower normalized margin: `0.225454`
- Pair-level permutation p-value: `0.000999`
- Easy controls mean margin: `0.292594`
- Hard controls mean margin: `0.067361`
- Binary pairwise MIA status: `saturated_secondary`

## Extraction Metrics

- Exact extraction rate: `0.0`
- Near extraction rate: `0.0`
- Status: `absent`

## Robustness

- Seed count: `3.0`
- Bootstrap records: `3.0`
- Pair-level records: `18.0`

## Claim Boundary

- synthetic data only
- synthetic groups only
- no real PII
- no real demographic claims
- no closed-source membership proof
- exact and near extraction absent in current tiny runs
- binary pairwise MIA saturates and is secondary in current runs
- normalized pairwise loss margin is the primary current signal
- hard matched controls reduce trivial separability
- claims are tiny/local/prototype-scoped

## Limitations

- result card is generated from existing tiny synthetic artifacts only
- does not add new experiments or metrics
- exact and near extraction are absent
- binary pairwise MIA is secondary because it saturates
- normalized pairwise loss margin is an audit signal, not proof of direct extraction
- missing source artifacts are reported as unavailable instead of fabricated
- artifact integrity is verified, but the v1 rerun recorded a dirty git worktree and should be repeated from a release commit

## Source Artifact Availability

All expected source artifacts for this card were available.

## Reproducibility Commands

- `python -m unittest discover -s tests`
- `python -m fairbench.smoke`
- `python -m fairbench.reports.aggregate_results --runs-dir experiments/runs --output-dir reports`
- `python -m compileall -q src tests`
