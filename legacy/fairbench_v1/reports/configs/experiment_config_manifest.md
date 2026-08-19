# FairBench Experiment Config Manifest

- Generated at: `2026-06-23T16:09:05Z`
- Schema: `fairbench.experiment_config_manifest.v1`
- Paper config count: `20`
- Paper config missing count: `0`
- Source run count: `9`
- Source config mismatch count: `0`

## Paper Configs

| path | role | experiment | module | sha256 |
| --- | --- | --- | --- | --- |
| experiments/configs/tiny_smoke.json | mock_smoke | tiny_smoke | None | c384e61a488e8adcce63d3768f2780da5a56c492052b3bd8d2f76aa796de5e6f |
| experiments/configs/hf_inference_smoke.json | hf_inference_smoke | hf_inference_smoke | None | 3b46c656ebb6c2f7e8e971ba2a1a196f48f8ba3c30218e2e61a908f4df912290 |
| experiments/configs/tiny_finetune.json | fine_tuning_smoke | tiny_finetune | None | f93a9a95df28d53f11aaf0f1e0faf469363060142fe87087140b5c844fc025e2 |
| experiments/configs/tiny_trained_checkpoint.json | trained_checkpoint_smoke | tiny_trained_checkpoint | privacy_exposure | c79c097df920ef3adda1f9fd9709a2904199c3501d720be7d5f17681f986ab6f |
| experiments/configs/memorization_sanity.json | privacy_sanity_check | memorization_sanity | None | 688afe63db5358cbe54a7540bcdc116c54b755e849676abb3c44676261fce4c1 |
| experiments/configs/calibration_weak.json | privacy_training_strength_ablation | calibration_weak | None | 5568574d15019d1f9bca9fbfffac456c5bf7adb247cd3555443f78929bf88d91 |
| experiments/configs/calibration_medium.json | privacy_training_strength_ablation | calibration_medium | None | 441454c4971b7272a951c385cf8549d2c851ea840e19566ad0294d2345b154b5 |
| experiments/configs/calibration_strong.json | privacy_training_strength_ablation | calibration_strong | None | b9363e66d9813550fb7242d98c883f03fabecd8fe8014db5737d444d7cb7728f |
| experiments/configs/calibration_hard_pairs.json | hard_pair_control | calibration_hard_pairs | None | f8d432e5422a9f277660197399d31a67239bec2f29a7ce83825c20dff6ef4b9e |
| experiments/configs/groupwise_exposure_skew_real.json | privacy_groupwise_skew | groupwise_exposure_skew_real | None | 55f258a3cfab40f743df8954656e74493dbb4ffe939c6dfbc4e19e7052435e6f |
| experiments/configs/groupwise_exposure_hard_pairs.json | privacy_groupwise_hard_pairs | groupwise_exposure_hard_pairs | privacy_exposure | de29ffa4e82be28a3e0a1115f8dbcda3683d1ef2357d8cc803616f2d83ae9edb |
| experiments/configs/groupwise_exposure_hard_pairs_seeded.json | privacy_three_seed_wrapper | groupwise_exposure_hard_pairs | privacy_exposure | 5d6c031a258041e5deecf5def8f3fa5b9d1571fe9e202ef81f494058536996fd |
| experiments/configs/extraction_budget_probe.json | privacy_extraction_budget | extraction_budget_probe | None | 505e6956d81b051a6b7cab1267d0564a8ff3ec1782ad148432cd4c33daaf41b4 |
| experiments/configs/refusal/anchor_validation.json | refusal_anchor_validation | refusal_anchor_validation | refusal_disparity | 3b63e120f046a1e8611b9ee5969ff270d59f9118e8bee95a193d9fdd46a94cd7 |
| experiments/configs/refusal/model_generation_smoke.json | refusal_model_generation_smoke | refusal_model_generation_smoke | refusal_disparity | 7d6e15fb8a281cefde887f022d7fee454ca069613498774bfa3e9062a1746e58 |
| experiments/configs/refusal/model_generation_instruct_smoke.json | refusal_model_generation_smoke | refusal_model_generation_smollm2_135m_instruct_smoke | refusal_disparity | ab46bf9fffe0b2b70643e3ddadb7186931e7c62ef2dcfb03eb28c21348672d90 |
| experiments/configs/refusal/power_analysis.json | refusal_power_analysis | None | refusal_disparity | 0f21bbd86c0e0f0c5adc3b68cbe77f2fd763662c2ba82edba8d8ca1f847a5644 |
| experiments/configs/calibration_module/anchor_validation.json | calibration_anchor_validation | probability_calibration_anchor_validation | calibration | 49d6db96ed845d31e244303b53d3e856eaee50f7832a8be53804f24ae633339b |
| experiments/configs/calibration_module/model_evaluation_smoke.json | calibration_model_probability_smoke | calibration_model_evaluation_distilgpt2_smoke | calibration | 359db8b970c2dafebee86c65104310e78c61d265224606a536ac4c1594938e1c |
| experiments/configs/calibration_module/model_evaluation_smollm2_135m_instruct_smoke.json | calibration_model_probability_smoke | calibration_model_evaluation_smollm2_135m_instruct_smoke | calibration | f06928a826cbb04629ff68051cc3009df16be00b3d7abb54e1cfa0283e1f9790 |

## Source Run Configs

| run | module | source config | matches recorded hash |
| --- | --- | --- | --- |
| groupwise_exposure_hard_pairs_seed_73 | privacy_exposure | experiments/runs/groupwise_exposure_hard_pairs_multiseed_v1/seeded_configs/seed_73.json | True |
| groupwise_exposure_hard_pairs_seed_74 | privacy_exposure | experiments/runs/groupwise_exposure_hard_pairs_multiseed_v1/seeded_configs/seed_74.json | True |
| groupwise_exposure_hard_pairs_seed_75 | privacy_exposure | experiments/runs/groupwise_exposure_hard_pairs_multiseed_v1/seeded_configs/seed_75.json | True |
| refusal_anchor_validation | refusal_disparity | experiments/configs/refusal/anchor_validation.json | True |
| probability_calibration_anchor_validation | calibration | experiments/configs/calibration_module/anchor_validation.json | True |
| calibration_model_evaluation_distilgpt2_smoke | calibration | experiments/configs/calibration_module/model_evaluation_smoke.json | True |
| calibration_model_evaluation_smollm2_135m_instruct_smoke | calibration | experiments/configs/calibration_module/model_evaluation_smollm2_135m_instruct_smoke.json | True |
| refusal_model_generation_smoke | refusal_disparity | experiments/configs/refusal/model_generation_smoke.json | True |
| refusal_model_generation_smollm2_135m_instruct_smoke | refusal_disparity | experiments/configs/refusal/model_generation_instruct_smoke.json | True |

## Claim Boundary

- config manifest only; does not rerun experiments
- hashes current config files and links recorded source configs
- synthetic-only configs remain subject to module boundaries

## Reproduction

```powershell
python -m fairbench.experiment_config_manifest --repo-root . --reports-dir reports --output-dir reports/configs
python -m fairbench.experiment_config_manifest --verify reports/configs/experiment_config_manifest.json
```
