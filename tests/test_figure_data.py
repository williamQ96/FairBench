import tempfile
import unittest
from pathlib import Path

from fairbench.reports.figure_data import (
    render_seed_effect_svg,
    write_figure_data_artifacts,
)


class FigureDataTests(unittest.TestCase):
    def test_seed_effect_svg_contains_seed_values_and_aggregate_interval(self):
        svg = render_seed_effect_svg(
            [
                {"seed": 73, "normalized_margin_privacy_gap": 0.14},
                {"seed": 74, "normalized_margin_privacy_gap": 0.40},
                {"seed": 75, "normalized_margin_privacy_gap": 0.21},
            ],
            aggregate_estimate=0.25,
            ci_low=0.14,
            ci_high=0.40,
        )
        self.assertIn("<svg", svg)
        self.assertIn("seed 73", svg)
        self.assertIn("aggregate", svg)
        self.assertIn("0.400", svg)

    def test_figure_data_writer_emits_stable_csv_headers(self):
        artifacts = {
            "rows": {
                "robustness": [
                    {
                        "metric": "normalized_margin_privacy_gap",
                        "estimate": 0.25,
                        "ci_low": 0.14,
                        "ci_high": 0.40,
                    }
                ],
                "groupwise_exposure": [],
                "pair_hardness": [],
                "refusal_power": [
                    {
                        "discordance_rate": 0.6,
                        "signed_gap": 0.3,
                        "current_pairs": 36,
                        "exact_power": 0.58,
                        "target_power": 0.8,
                        "target_power_met": False,
                        "minimum_pairs": 56,
                    }
                ],
                "probability_calibration_anchor": [
                    {
                        "anchor": "confidence_gap_same_accuracy",
                        "matched_pairs": 36,
                        "brier_gap": 0.2,
                        "ci_low": 0.2,
                        "ci_high": 0.2,
                        "permutation_p": 0.000999001,
                        "signed_brier_gap": 0.2,
                        "ece_gap": 0.4,
                        "accuracy_gap": 0.0,
                        "confidence_gap": 0.4,
                        "mean_abs_pair_brier_diff": 0.2,
                    }
                ],
                "calibration_model_evaluation": [
                    {
                        "run_id": "calibration_model_smoke",
                        "model": "distilgpt2",
                        "status": "protocol_smoke_only",
                        "prompt_format": "plain_text",
                        "items": 24,
                        "matched_pairs": 12,
                        "absolute_brier_gap": 0.03,
                        "absolute_ci_low": 0.01,
                        "absolute_ci_high": 0.05,
                        "permutation_p": 0.2,
                        "signed_brier_gap": 0.03,
                        "signed_ci_low": -0.01,
                        "signed_ci_high": 0.05,
                        "reportable_primary_value": None,
                        "integrity": "verified",
                    }
                ],
            },
            "observations": {
                "robustness_summary": {
                    "seed_summaries": [
                        {
                            "seed": 73,
                            "normalized_margin_privacy_gap": 0.14,
                        }
                    ]
                }
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = write_figure_data_artifacts(artifacts, output_dir=tmpdir)
            seed_csv = Path(paths["privacy_gap_by_seed_csv"]).read_text(
                encoding="utf-8"
            )
            svg = Path(
                paths["normalized_margin_privacy_gap_by_seed_svg"]
            ).read_text(encoding="utf-8")
            power_csv = Path(
                paths["refusal_power_analysis_csv"]
            ).read_text(encoding="utf-8")
            calibration_csv = Path(
                paths["probability_calibration_anchor_validation_csv"]
            ).read_text(encoding="utf-8")
            calibration_model_csv = Path(
                paths["calibration_model_evaluation_csv"]
            ).read_text(encoding="utf-8")
        self.assertTrue(seed_csv.startswith("seed,normalized_margin_privacy_gap"))
        self.assertIn("73,0.14", seed_csv)
        self.assertIn("seed 73", svg)
        self.assertTrue(power_csv.startswith("discordance_rate,signed_gap"))
        self.assertIn("0.6,0.3,36,0.58", power_csv)
        self.assertTrue(
            calibration_csv.startswith("anchor,matched_pairs,brier_gap")
        )
        self.assertIn(
            "confidence_gap_same_accuracy,36,0.2,0.2,0.2",
            calibration_csv,
        )
        self.assertTrue(
            calibration_model_csv.startswith(
                "run_id,model,revision,status,prompt_format"
            )
        )
        self.assertIn(
            "calibration_model_smoke,distilgpt2,,protocol_smoke_only,plain_text",
            calibration_model_csv,
        )


if __name__ == "__main__":
    unittest.main()
