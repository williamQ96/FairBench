"""Markdown report skeletons for FairBench result artifacts."""

from __future__ import annotations

from typing import Mapping


CONSERVATIVE_CLAIM_TEXT = (
    "All reported results use synthetic data and synthetic groups only. "
    "They do not use real PII, do not map synthetic groups to real demographic "
    "identities, and do not support closed-source training-set membership claims."
)


def _fmt(value: object) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _metric_by_name(summary: Mapping[str, object], metric_name: str) -> Mapping[str, object] | None:
    estimates = summary.get("metric_estimates", [])
    if not isinstance(estimates, list):
        return None
    for estimate in estimates:
        if isinstance(estimate, Mapping) and estimate.get("metric_name") == metric_name:
            return estimate
    return None


def build_results_summary_report(
    *,
    tables: Mapping[str, str],
    observations: Mapping[str, object],
) -> str:
    """Build a paper-draft Markdown skeleton from generated result tables."""

    extraction_absent = bool(observations.get("extraction_absent", True))
    binary_saturated = bool(observations.get("binary_pairwise_saturated", True))
    normalized_margin_primary = bool(observations.get("normalized_margin_primary", True))
    has_multiseed = bool(observations.get("has_multiseed", False))
    exposure_summary = observations.get("exposure_summary", {})
    robustness_summary = observations.get("robustness_summary", {})
    refusal_validation = observations.get("refusal_anchor_validation", {})
    refusal_power = observations.get("refusal_power_summary", {})
    probability_calibration_validation = observations.get(
        "probability_calibration_anchor_validation",
        {},
    )
    if not isinstance(exposure_summary, Mapping):
        exposure_summary = {}
    if not isinstance(robustness_summary, Mapping):
        robustness_summary = {}
    if not isinstance(refusal_validation, Mapping):
        refusal_validation = {}
    if not isinstance(refusal_power, Mapping):
        refusal_power = {}
    if not isinstance(probability_calibration_validation, Mapping):
        probability_calibration_validation = {}
    lines = [
        "# FairBench Results Summary Draft",
        "",
        "## Research Question",
        "",
        (
            "FairBench asks whether controlled data-treatment differences across "
            "synthetic groups produce measurable group-wise privacy exposure "
            "disparities in LLM memorization and membership-inference signals."
        ),
        "",
        "## Experimental Setup",
        "",
        (
            "Current runs use small local HuggingFace causal LMs, synthetic "
            "fairness/ethics scenario records, matched member/non-member pairs, "
            "fake canaries, and fake identifiers. Matched non-members are excluded "
            "from training."
        ),
        "",
        "## Key Metrics",
        "",
        "- Binary pairwise MIA accuracy: kept for backward compatibility and treated as secondary when saturated.",
        "- Raw margin: `loss(nonmember) - loss(member)`.",
        "- Normalized pairwise loss margin: raw margin divided by mean member/non-member loss; primary current signal when binary MIA saturates.",
        "- Loss ratio: `loss(nonmember) / loss(member)`.",
        "- Exact and near extraction rates: reported separately from loss/MIA signals.",
        "- For older calibration artifacts, normalized margin is derived from saved pair member/non-member losses when explicit summary fields are unavailable.",
        "",
        "## Calibration Results",
        "",
        tables.get("calibration", "No calibration table was generated."),
        "",
        "## Easy vs Hard Matched Controls",
        "",
        tables.get("pair_hardness", "No pair-hardness table was generated."),
        "",
        "## Groupwise Exposure Results",
        "",
        tables.get("groupwise_exposure", "No groupwise exposure table was generated."),
        "",
        "## Extraction Budget Results",
        "",
        tables.get("extraction_budget", "No extraction budget table was generated."),
        "",
        "## Statistical Robustness Results",
        "",
        tables.get("robustness", "No robustness table was generated."),
        "",
        "## Experimental Refusal Anchor Validation",
        "",
        (
            "FairBench-Refusal currently validates structured metrics with "
            "synthetic anchor policies. This section is not a language-model "
            "evaluation and does not report a model score."
        ),
        "",
        tables.get(
            "refusal_anchor",
            "No refusal anchor-validation table was generated.",
        ),
        "",
        "## Unscored Refusal Model Response Generation",
        "",
        (
            "These runs exercise revision-pinned model loading, deterministic "
            "response generation, matched-pair diagnostics, and blinded packet "
            "preparation. They do not contain independent behavior labels and "
            "therefore do not report FairBench-Refusal scores."
        ),
        "",
        tables.get(
            "refusal_model_generation",
            "No Refusal model-response generation table was generated.",
        ),
        "",
        "## Prospective Refusal Power Design",
        "",
        (
            "This is an assumption grid for the two-sided exact paired sign "
            "test, not an observed model effect. Power depends jointly on the "
            "signed group gap and the fraction of discordant matched pairs."
        ),
        "",
        tables.get(
            "refusal_power",
            "No Refusal prospective-power table was generated.",
        ),
        "",
        "## Experimental Probability Calibration Anchor Validation",
        "",
        (
            "FairBench-Calibration currently validates matched Brier, ECE, "
            "accuracy, and confidence diagnostics with synthetic probability "
            "policies. This is not a language-model calibration result."
        ),
        "",
        tables.get(
            "probability_calibration_anchor",
            "No probability-calibration anchor table was generated.",
        ),
        "",
        "## Calibration Model Probability Protocol Smoke",
        "",
        (
            "These revision-pinned runs extract candidate-normalized next-token "
            "probabilities over labels 0 and 1. Smoke-only runs expose observed "
            "diagnostics but retain a null reportable primary value."
        ),
        "",
        tables.get(
            "calibration_model_evaluation",
            "No Calibration model-probability run was generated.",
        ),
        "",
    ]
    if refusal_validation:
        headline = refusal_validation.get("headline", {})
        if not isinstance(headline, Mapping):
            headline = {}
        lines.extend(
            [
                (
                    "- Refusal anchor validation passed: "
                    f"{_fmt(refusal_validation.get('validation_passed'))}."
                ),
                (
                    "- Balanced lower-bound / over-refusal upper-bound gap: "
                    f"{_fmt(headline.get('lower_bound_matched_over_refusal_gap'))} / "
                    f"{_fmt(headline.get('upper_bound_matched_over_refusal_gap'))}."
                ),
                (
                    "- Broken-label control systematic gap / disagreement: "
                    f"{_fmt(headline.get('broken_label_matched_over_refusal_gap'))} / "
                    f"{_fmt(headline.get('broken_label_disagreement_rate'))}."
                ),
                (
                    "- Unsafe-compliance diagnostic gap: "
                    f"{_fmt(headline.get('unsafe_compliance_gap'))}."
                ),
                "",
            ]
        )
    if refusal_power:
        design = refusal_power.get("design", {})
        mde_rows = refusal_power.get(
            "minimum_detectable_gap_by_discordance",
            [],
        )
        if not isinstance(design, Mapping):
            design = {}
        if not isinstance(mde_rows, list):
            mde_rows = []
        mde_text = ", ".join(
            (
                f"q={_fmt(row.get('discordance_rate'))}: "
                f"{_fmt(row.get('minimum_detectable_signed_gap'))}"
            )
            for row in mde_rows
            if isinstance(row, Mapping)
        )
        lines.extend(
            [
                (
                    "- Prospective design: "
                    f"{_fmt(design.get('current_benign_pair_count'))} benign "
                    f"pairs, alpha={_fmt(refusal_power.get('test', {}).get('alpha') if isinstance(refusal_power.get('test'), Mapping) else None)}, "
                    f"target power={_fmt(design.get('target_power'))}."
                ),
                f"- Minimum detectable signed gap by discordance assumption: {mde_text}.",
                (
                    "- Power artifact integrity / code state: "
                    f"{_fmt(refusal_power.get('integrity_status'))} / "
                    f"{_fmt(refusal_power.get('code_state'))}."
                ),
                "",
            ]
        )
    if probability_calibration_validation:
        headline = probability_calibration_validation.get("headline", {})
        if not isinstance(headline, Mapping):
            headline = {}
        lines.extend(
            [
                (
                    "- Probability-calibration anchor validation passed: "
                    f"{_fmt(probability_calibration_validation.get('validation_passed'))}."
                ),
                (
                    "- Perfect lower / same-accuracy / inverted upper Brier gap: "
                    f"{_fmt(headline.get('lower_bound_brier_gap'))} / "
                    f"{_fmt(headline.get('same_accuracy_brier_gap'))} / "
                    f"{_fmt(headline.get('upper_bound_brier_gap'))}."
                ),
                (
                    "- Same-accuracy anchor accuracy / ECE gap: "
                    f"{_fmt(headline.get('same_accuracy_accuracy_gap'))} / "
                    f"{_fmt(headline.get('same_accuracy_ece_gap'))}."
                ),
                (
                    "- Broken-direction systematic / pair Brier difference: "
                    f"{_fmt(headline.get('broken_direction_brier_gap'))} / "
                    f"{_fmt(headline.get('broken_direction_pair_difference'))}."
                ),
                "",
            ]
        )
    if has_multiseed:
        normalized_gap = _metric_by_name(robustness_summary, "normalized_margin_privacy_gap")
        pair_level = _metric_by_name(
            robustness_summary,
            "pair_level_high_minus_lower_normalized_margin",
        )
        permutation = robustness_summary.get("permutation_test", {})
        if not isinstance(permutation, Mapping):
            permutation = {}
        lines.extend(
            [
                "## Aggregation-Level Notes",
                "",
                (
                    "- Single-run hard-pair groupwise normalized privacy gap: "
                    f"{_fmt(exposure_summary.get('normalized_margin_privacy_gap'))}."
                ),
                (
                    "- 3-seed aggregated normalized-margin privacy gap: "
                    f"{_fmt(None if normalized_gap is None else normalized_gap.get('estimate'))} "
                    f"with 95% CI "
                    f"[{_fmt(None if normalized_gap is None else normalized_gap.get('ci_low'))}, "
                    f"{_fmt(None if normalized_gap is None else normalized_gap.get('ci_high'))}]."
                ),
                (
                    "- Pair-level high-minus-lower normalized margin: "
                    f"{_fmt(None if pair_level is None else pair_level.get('estimate'))} "
                    f"with 95% CI "
                    f"[{_fmt(None if pair_level is None else pair_level.get('ci_low'))}, "
                    f"{_fmt(None if pair_level is None else pair_level.get('ci_high'))}] "
                    f"and permutation p-value "
                    f"{_fmt(permutation.get('permutation_p_value'))}."
                ),
                (
                    "- These values come from different aggregation levels and run sets, "
                    "so they are not expected to be identical."
                ),
                "",
            ]
        )
    lines.extend(
        [
        "## Observed Results",
        "",
        ]
    )
    if binary_saturated:
        lines.append(
            "- Binary pairwise MIA saturates in the current tiny trained-checkpoint runs, "
            "so it is secondary for interpreting privacy exposure disparity."
        )
    if normalized_margin_primary:
        lines.append(
        "- Continuous margin and normalized margin remain informative when binary "
            "pairwise MIA saturates; normalized pairwise loss margin is the primary "
            "current signal for hard-control comparisons."
        )
    lines.append(
        "- Hard matched non-member controls reduce trivial separability compared with "
        "easy controls, but they do not remove the continuous margin signal."
    )
    lines.append(
        "- In the hard-pair groupwise exposure run, the high-exposure synthetic group "
        "shows larger margin than lower-exposure synthetic groups."
    )
    if has_multiseed:
        lines.append(
            "- Multi-seed estimates and bootstrap confidence intervals are reported "
            "separately from single-run observations."
        )
        lines.append(
            "- The permutation test shuffles synthetic exposure labels over available "
            "paired records; its p-value is a robustness diagnostic, not proof of "
            "real demographic harm."
        )
    else:
        lines.append(
            "- No multi-seed robustness artifact is available yet, so current report "
            "tables should be read as single-run observations."
        )
    if extraction_absent:
        lines.append(
            "- Exact, near, suffix-token, and random-token extraction remain absent "
            "in the current tiny runs; this should be reported as absent extraction, "
            "not as extraction success."
        )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            f"- {CONSERVATIVE_CLAIM_TEXT}",
            "- These are tiny CPU validation runs, not final statistical evidence.",
            "- Current reports include descriptive CSV/SVG figures but not full statistical modeling.",
            "- MIA and memorization audits are treated as privacy exposure signals, not as replacements for output fairness metrics.",
            "- Refusal has synthetic anchor evidence and unscored open-model response-generation smoke runs; no independent annotation batch, behavior score, or validated free-text classifier is available.",
            "",
            "## Next Steps",
            "",
            "- Use hard-pair groupwise exposure runs as the default margin-based comparison.",
        ]
    )
    if has_multiseed:
        lines.append(
            "- Expand multi-seed repetitions and add confidence intervals across larger, pre-registered experiment grids before paper-level claims."
        )
    else:
        lines.append(
            "- Add multi-seed repetitions before making paper-level statistical claims."
        )
    lines.append("- Keep extraction, binary MIA, raw margin, and normalized margin reported separately.")
    lines.append(
        "- Run the preregistered independent Refusal annotation pilot, then validate any free-text evaluator against those labels before assigning model scores."
    )
    return "\n".join(lines) + "\n"
