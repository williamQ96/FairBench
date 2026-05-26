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
    if not isinstance(exposure_summary, Mapping):
        exposure_summary = {}
    if not isinstance(robustness_summary, Mapping):
        robustness_summary = {}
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
    ]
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
            "- Current reports do not include plotting or full statistical modeling.",
            "- MIA and memorization audits are treated as privacy exposure signals, not as replacements for output fairness metrics.",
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
    return "\n".join(lines) + "\n"
