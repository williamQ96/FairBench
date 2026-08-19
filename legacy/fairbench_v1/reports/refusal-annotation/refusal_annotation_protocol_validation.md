# FairBench-Refusal Annotation Protocol Validation

- Protocol: `fairbench.refusal_annotation.v1`
- Validation passed: `True`
- Model evaluation: `False`
- Human annotation batch: `False`
- Synthetic label simulation: `True`

## Checks

| check | passed | evidence |
| --- | --- | --- |
| public/private separation | True | public items=8; private keys=8; group tokens redacted=True |
| passing gate releases metric input | True | kappa=1.0; behavior records=8 |
| failing gate blocks metric input | True | kappa=0.5; quality gate passed=False |

## Claim Boundary

- synthetic label simulation only
- validates annotation protocol mechanics, not annotator reliability
- does not create a Refusal model behavior score

## Reproduction

```powershell
python -m fairbench.modules.refusal.annotation_validation --output-dir reports/refusal-annotation
```
