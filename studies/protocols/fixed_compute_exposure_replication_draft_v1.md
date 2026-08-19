# Fixed-Compute Exposure Reallocation Protocol — Draft v1

Status: **design draft; not preregistered; no confirmatory data authorized**.

## Question

At fixed records, optimizer updates, and trained tokens, does reallocating repeat
exposures of candidate records to genuinely unique matched records reduce
membership signal without degrading held-out utility?

## Design

- Fixed candidate universe reused across model runs.
- Balanced membership masks so each candidate is in and out in equal numbers
  across shadow/target models.
- Exact-record exposure levels: 1x and 8x.
- Training arms: repeated exposure; deletion-only; identifier-only replacement;
  genuinely unique replacement.
- Construction families analyzed separately before any pooled claim:
  token-controlled random secrets, structured synthetic PII-like records, and
  cue-resistant naturalistic synthetic records.
- Exact target-token length matching within pairs and exact total trained-token
  matching across replacement arms.
- Initial configurations: Pythia-14M and one larger Pythia checkpoint; a second
  tokenizer/architecture is a generality gate, not assumed.

## Primary candidate estimand

The paired change caused by genuine unique replacement in the 8x-minus-1x loss
membership gap at one prospectively selected nonsaturated checkpoint. One value
is formed per independently trained run pair. The smallest effect of scientific
interest is an absolute reduction of 0.05 log-probability units; this value must
be defended before locking.

## Secondary estimands

- RMIA/LiRA low-FPR transferred-threshold performance.
- Min-K and Min-K++ treatment effects.
- Construction-family by replacement interaction.
- Cue-resistant extraction probability.
- General held-out corpus loss and construction-matched nonmember loss.

## Gates before freezing

1. Unique replacements pass lexical, token, and embedding near-duplicate gates.
2. Record, update, and token budgets are exact, not approximate.
3. Fixed candidates support balanced in/out shadow distributions.
4. A 70M feasibility pair is nonsaturated and fits the recorded budget.
5. The selected checkpoint, attack, multiplicity rule, exclusion policy, and
   smallest meaningful effect are locked before confirmatory outcomes.
6. Independent code review reproduces assignment and token-dose ledgers.

## Inference

Primary 95% Student-t interval over paired run effects and a two-sided exact
sign-flip test when `n<=20`. Restricted randomization is a secondary design
test. Percentile bootstrap intervals are descriptive. Construction-family and
attack secondary hypotheses use a prespecified Holm correction. Checkpoints are
not independent replications.

## Failure and stopping rules

Infrastructure failures rerun the same seed after documenting the fault.
Scientific failures remain outcomes. No replacement seeds are allowed.
Token/contamination failures stop before model loading. The study stops for
redesign if the positive sensitivity control fails in either primary model
configuration or if the primary attack saturates.
