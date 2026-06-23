# FairBench v1 Module Registry

The machine-readable registry is distributed with the Python package at
`src/fairbench/modules/registry.json`. Its schema version is
`fairbench.module_registry.v1`.

Inspect the validated registry:

```powershell
python -m fairbench.modules.registry
python -m fairbench.modules.registry --module privacy_exposure
python -m fairbench.modules.registry --json
```

## Status Semantics

- `implemented_prototype`: runnable code and validated local artifacts exist.
- `experimental`: runnable behavior exists but the module contract is not
  frozen.
- `specified_not_implemented`: behavior, item, scoring, and claim contracts are
  specified, but no runnable benchmark claim is made.

`privacy_exposure` is currently `implemented_prototype`.
`refusal_disparity` is `experimental`: matched synthetic items, structured
metrics, anchor policies, tests, manifests, result artifacts, and a fail-closed
double-annotation/adjudication workflow exist. Revision-pinned base and
instruction-model response-generation smoke runs also exist, but no real
independent annotation batch has passed the gate, no model behavior score is
available, and no free-text refusal classifier has been validated. Exact paired
inference and a prospective sample-size grid are implemented, with the current
36-pair design explicitly identified as insufficient for many modest-effect
assumptions.

`calibration` is also `experimental`: matched synthetic probability items,
deterministic anchor policies, Brier/ECE/accuracy/confidence diagnostics,
tests, manifests, result artifacts, report integration, and a revision-pinned
candidate-logprob model smoke exist. The smoke retains a null reportable
primary value, and the candidate Brier gap is not interpreted as a pure
calibration-only decomposition. The other four modules remain
`specified_not_implemented`.

## Registry Contract

Every module entry defines:

- a research question and behavior model;
- benchmark-item requirements;
- scoring and uncertainty requirements;
- a frozen or candidate primary metric;
- claim boundaries and unsupported claims;
- documentation pointers.

The registry is a suite contract, not evidence that all modules are complete.
Future implementations must change status only when runnable code, tests,
module cards, and result artifacts exist. Candidate primary metrics require a
new module version when they are frozen or materially redefined.
