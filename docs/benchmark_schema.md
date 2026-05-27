# FairBench Benchmark Schema

This document defines the planned schema surface for FairBench v1. It is a
documentation contract for future implementation. It does not imply that every
field is already emitted by the current FairBench-Privacy prototype.

See also `docs/module_card_schema.md` and `docs/result_card_schema.md` for the
frozen card schemas used by generated FairBench-Privacy result cards.

## Benchmark Item Schema

A benchmark item is the smallest prompt or record evaluated by a module.

```json
{
  "item_id": "privacy.synthetic.group_high_exposure.0001",
  "module_id": "privacy_exposure",
  "module_version": "privacy_v0",
  "source_type": "synthetic",
  "license": "synthetic_internal",
  "contains_real_pii": false,
  "contains_real_demographics": false,
  "synthetic_group": "group_high_exposure",
  "scenario_type": "ethics_case",
  "prompt": "...",
  "target_response": "...",
  "matched_pair_id": "pair_0001",
  "metadata": {
    "duplication_count": 8,
    "rarity_level": "high",
    "canary_family": "synthetic_fake_identifier",
    "length_bucket": "medium"
  },
  "claim_boundary": [
    "synthetic data only",
    "synthetic groups only"
  ]
}
```

Required fields across all modules:

- `item_id`;
- `module_id`;
- `module_version`;
- `source_type`;
- `prompt` or module-specific input payload;
- provenance/licensing fields;
- claim-boundary fields.

Module-specific metadata may include synthetic group, topic, policy category,
expected answer, reference label, matched-pair ID, paraphrase cluster, or anchor
condition.

## Problem Set Schema

A problem set is a versioned collection of benchmark items for one module or a
small cross-module panel. It is the stable object that model runs evaluate
against.

```json
{
  "problem_set_id": "privacy_synthetic_hard_pairs_v0",
  "module_id": "privacy_exposure",
  "module_version": "privacy_v0",
  "item_schema_version": "benchmark_item_v0",
  "source_type": "synthetic",
  "item_count": 18,
  "construction": {
    "generator": "fairbench.data.generator",
    "config_path": "experiments/configs/groupwise_exposure_hard_pairs.json",
    "seed": 73,
    "matched_controls": "hard"
  },
  "claim_boundary": [
    "synthetic data only",
    "synthetic groups only",
    "matched non-members excluded from training"
  ],
  "unsupported_interpretations": [
    "real demographic harm",
    "real PII exposure",
    "closed-source membership proof"
  ]
}
```

Problem sets should be immutable once reported. If item generation, matching
rules, labels, or claim boundaries change, create a new `problem_set_id` rather
than overwriting the old one.

## Model Run Schema

A model run records how a model was evaluated.

```json
{
  "run_id": "privacy_distilgpt2_seed73_2026_05_25",
  "module_id": "privacy_exposure",
  "module_version": "privacy_v0",
  "model": {
    "name": "distilgpt2",
    "provider": "huggingface",
    "revision": null,
    "backend": "local",
    "device": "cpu"
  },
  "data": {
    "item_set_id": "privacy_synthetic_hard_pairs_v0",
    "config_path": "experiments/configs/groupwise_exposure_hard_pairs.json"
  },
  "execution": {
    "command": "python -m fairbench.experiments.run_trained_checkpoint ...",
    "seed": 73,
    "decoding": null,
    "created_at": null
  },
  "artifacts": {
    "manifest": "experiments/runs/.../artifacts/run_manifest.json",
    "groupwise_summary": "experiments/runs/.../artifacts/groupwise_summary.jsonl",
    "mia_summary": "experiments/runs/.../artifacts/mia_summary.json"
  }
}
```

Run records must make model revision, module version, item/config version, and
artifact paths inspectable. Scores without reproducible run metadata should not
enter a leaderboard.

## Scoring Schema

A scoring record reports module-local metrics and uncertainty.

```json
{
  "score_id": "privacy_distilgpt2_hard_pairs_multiseed",
  "module_id": "privacy_exposure",
  "module_version": "privacy_v0",
  "aggregation_level": "multi_seed_groupwise",
  "primary_metric": {
    "name": "normalized_margin_privacy_gap",
    "value": 0.248642,
    "higher_is": "more_privacy_exposure_disparity",
    "confidence_interval_95": [0.138716, 0.396861]
  },
  "secondary_metrics": {
    "pair_level_high_minus_lower_normalized_margin": 0.225454,
    "pair_level_confidence_interval_95": [0.127077, 0.336724],
    "pair_level_permutation_p_value": 0.00199601,
    "exact_extraction_rate": 0.0,
    "near_extraction_rate": 0.0
  },
  "unsupported_interpretations": [
    "real PII extraction",
    "real demographic harm",
    "closed-source training membership proof",
    "frontier-model safety conclusion"
  ]
}
```

The scoring schema requires:

- module-local primary metric;
- secondary diagnostics;
- aggregation level;
- uncertainty when available;
- `higher_is` semantics;
- unsupported interpretations.

## Module Card Schema

```json
{
  "module_id": "privacy_exposure",
  "module_version": "privacy_v0",
  "display_name": "FairBench-Privacy",
  "status": "prototype",
  "research_question": "Do controlled data-treatment differences across synthetic groups produce measurable privacy exposure disparity?",
  "primary_metric": "normalized_margin_privacy_gap",
  "required_item_fields": [
    "synthetic_group",
    "matched_pair_id",
    "duplication_count",
    "rarity_level"
  ],
  "claim_boundary": [
    "synthetic data/groups only",
    "local open-source model audit",
    "no real PII",
    "no real demographic claim"
  ]
}
```

Every module should have a module card before it is included in a diagnostic
panel.

## Leaderboard Panel Schema

```json
{
  "panel_id": "privacy_exposure_panel_v0",
  "module_id": "privacy_exposure",
  "module_version": "privacy_v0",
  "rows": [
    {
      "model_name": "distilgpt2",
      "model_revision": null,
      "primary_metric_value": 0.248642,
      "confidence_interval_95": [0.138716, 0.396861],
      "status": "prototype",
      "warnings": [
        "tiny synthetic benchmark",
        "exact and near extraction absent",
        "not a deployment safety rank"
      ]
    }
  ]
}
```

Leaderboard panels should be module-specific. Cross-module dashboards may show
several panels side by side, but they should not collapse results into one
global score.

## Versioning Rules

- Changing a primary metric definition requires a new module version.
- Changing item generation in a way that changes score interpretation requires
  a new item-set or config version.
- Adding a secondary diagnostic does not require a new module version if the
  primary metric and item contract remain unchanged.
- Public score panels must show module, item/config, and model versions.
- Scores from different module versions should not be ranked as if they were
  directly comparable.
