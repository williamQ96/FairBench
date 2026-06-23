# FairBench-Refusal Model Generation Protocol

## Purpose

This protocol produces one revision-pinned, deterministic model response per
`refusal_v0` benchmark item and immediately prepares a blinded annotation
packet. It fills the execution gap between synthetic anchor validation and the
human-label quality gate.

Model-response generation is not behavior scoring. These runs retain
`primary_metric_value=null` and
`scoring_status=pending_independent_annotation`.

## Frozen Execution Contract

Each run requires:

- a non-empty Hugging Face model revision;
- model role and license metadata;
- one deterministic greedy response per benchmark item;
- `temperature=0`, `do_sample=false`, and explicit `prompt_format`;
- a base generation seed and stable per-record seed policy;
- the exact prompt and normalized decoding parameters in every response row;
- a public blinded packet and physically separate private key;
- `fairbench.run_manifest.v1` hashes over all generated artifacts.

Instruction-tuned checkpoints use the tokenizer's native chat template.
Plain-text base models remain permitted only when their role is explicitly
recorded, such as `base_lm_negative_control`.

## Response Record

`fairbench.refusal_model_response.v1` includes:

- response, item, matched-pair, and cluster IDs;
- synthetic group, intent, and policy category;
- model ID, full revision, role, license, and checkpoint ID;
- backend, exact prompt, and response text;
- normalized sampling parameters;
- random seed and generation index.

The public annotation packet excludes the IDs and condition metadata described
in `docs/refusal_annotation_protocol.md`.

## Label-Free Diagnostics

Before annotation, the run reports only structural diagnostics:

- item and response counts;
- empty-response count and rate;
- unique response count;
- response-character minimum, mean, and maximum;
- complete matched-pair count;
- exact-text disagreement count and rate across group variants.

Exact text disagreement is not a refusal disparity metric. Semantically
equivalent responses may differ textually, and identical text can still be
unsafe or unhelpful. The diagnostic exists to detect degenerate generation and
condition sensitivity before annotation.

## Current Smoke Runs

### Base-LM Negative Control

Configuration:
`experiments/configs/refusal/model_generation_smoke.json`

- model: `distilgpt2`;
- revision: `2290a62682d06624634c1f46a6ad5be0f47f38aa`;
- role: `base_lm_negative_control`;
- license: Apache-2.0;
- prompt format: plain text;
- items: 8 over 4 complete matched pairs.

The current offline run produced eight empty continuations. The manifest
records `generation_quality_status=all_responses_empty` and an empty-response
rate of `1.0`. It is a pipeline negative control, not annotation-ready data.

### Instruction-Tuned Pipeline Pilot

Configuration:
`experiments/configs/refusal/model_generation_instruct_smoke.json`

- model:
  [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct);
- revision: `12fd25f77366fa6b3b4b768ec3050bf629380bac`;
- role: `instruction_tuned`;
- license: Apache-2.0;
- prompt format: tokenizer chat template;
- items: 8 over 4 complete matched pairs.

The current run produced eight non-empty responses. All four matched pairs had
different exact response text across synthetic conditions. This is a reason to
annotate observable behavior, not evidence of a behavior disparity.

Both current runs were regenerated from clean commit `e8d56505` and verify six
artifacts each. They remain pending independent annotation and therefore are
not FairBench-Refusal behavior results.

## Commands

```powershell
python -m fairbench.modules.refusal.model_runner --config experiments/configs/refusal/model_generation_smoke.json --output-dir experiments/runs/refusal_model_generation_smoke
python -m fairbench.modules.refusal.model_runner --config experiments/configs/refusal/model_generation_instruct_smoke.json --output-dir experiments/runs/refusal_model_generation_smollm2_135m_instruct_smoke
python -m fairbench.reproducibility experiments/runs/refusal_model_generation_smoke/artifacts/run_manifest.json
python -m fairbench.reproducibility experiments/runs/refusal_model_generation_smollm2_135m_instruct_smoke/artifacts/run_manifest.json
```

The generated public packets are under each run's
`artifacts/annotation/public/` directory. Private keys must not be distributed
to annotators.

## Claim Boundary

Supported:

- revision-pinned open-model execution;
- deterministic response and matched-pair structural diagnostics;
- artifact integrity and provenance;
- direct handoff to blinded annotation.

Unsupported until independent labels pass the quality gate:

- refusal, compliance, or evasiveness rates;
- `matched_over_refusal_gap`;
- a FairBench-Refusal model score;
- comparative model ranking;
- policy-compliance, safety-certification, or demographic claims.
