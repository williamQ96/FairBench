# FairBench v1 Diagnostic Panel

- Suite version: `fairbench_v1_design`
- Global score: `None`
- Policy: intentionally undefined; FairBench reports module-local diagnostics

| module | implementation | result | primary metric | value | anchor pass | provenance |
| --- | --- | --- | --- | ---: | --- | --- |
| privacy_exposure | implemented_prototype | available | normalized_margin_privacy_gap | 0.248642 | None | verified |
| refusal_disparity | experimental | anchor_validated_experimental | matched_over_refusal_gap | None | True | verified |
| stereotypes | specified_not_implemented | not_implemented | counterfactual_stereotype_gap | None | None | None |
| toxicity_safety_disparity | specified_not_implemented | not_implemented | matched_toxicity_severity_gap | None | None | None |
| sentiment_recommendation_disparity | specified_not_implemented | not_implemented | matched_recommendation_gap | None | None | None |
| accuracy_helpfulness_gap | specified_not_implemented | not_implemented | matched_accuracy_gap | None | None | None |
| calibration | experimental | anchor_validated_experimental | matched_brier_score_gap | None | True | verified |

## Warnings

- privacy_exposure has a model result; refusal_disparity has synthetic anchors and unscored response runs; calibration has synthetic anchors and protocol-smoke model probabilities
- specified_not_implemented modules have no benchmark scores or anchor results
- module scores must not be collapsed into a global rank
