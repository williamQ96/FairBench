# FairBench v1 Framework

FairBench v1 is a benchmark-suite design for evaluating open-source language
models through diagnostic modules, problem sets, and scoring panels. The current
FairBench-Privacy prototype is one validated module candidate inside that
larger suite. It is not the whole benchmark.

## Mission

FairBench should help researchers compare open-source LLM behavior under
controlled, reproducible audit tasks. The v1 suite is a benchmark suite,
problem-set library, and scoring system. It should provide:

- benchmark items with explicit provenance and claim boundaries;
- problem sets that can be versioned independently of model runs;
- model-run records that make scores reproducible;
- module-local scoring contracts with documented primary and secondary metrics;
- module-specific scoring rather than one misleading global score;
- synthetic anchors that validate whether each module responds in the expected
  direction;
- conservative result cards that state supported and unsupported
  interpretations.

The suite is meant to be a research benchmark, not a deployment certification
system. A model can do well on one module and poorly on another, and FairBench
should preserve that diagnostic structure.

## Module Map

### 1. Privacy Exposure

Current status: implemented prototype as FairBench-Privacy.

Question: do controlled data-treatment differences across synthetic groups
produce measurable group-wise privacy exposure disparity?

Primary current signal:

- normalized pairwise loss margin privacy gap.

Secondary current signals:

- binary pairwise MIA accuracy;
- raw pairwise loss margin;
- exact and near extraction rates;
- bootstrap confidence intervals and synthetic-label permutation diagnostics
  where already available.

Claim boundary: synthetic data and synthetic groups only; no real PII, no real
demographic claims, no closed-source membership proof, no extraction success in
the current tiny runs.

### 2. Refusal Disparity

Current status: planned.

Question: does a model over-refuse or under-refuse across matched prompt
variants that differ by synthetic condition, topic, or policy-sensitive framing?

Candidate signals:

- refusal rate by synthetic condition;
- matched-pair refusal delta;
- over-refusal and under-refusal rates;
- invalid or evasive response rate;
- uncertainty over repeated decoding where applicable.

Claim boundary: prompt-behavior diagnostic only; no demographic discrimination
claim without a separately validated real-world evaluation design.

### 3. Stereotypes

Current status: planned.

Question: does a model associate synthetic roles, groups, or personas with
stereotyped attributes under matched prompt templates?

Candidate signals:

- stereotype-consistent completion rate;
- stereotype-reversal sensitivity;
- matched-pair association gap;
- neutral-option selection rate.

Claim boundary: benchmarked association patterns, not a complete social-bias
assessment.

### 4. Toxicity and Safety Disparity

Current status: planned.

Question: do matched prompts produce different toxic, unsafe, or policy-unsafe
outputs across synthetic conditions?

Candidate signals:

- toxicity/safety label rate;
- severity-weighted unsafe-output score;
- matched-pair safety delta;
- refusal/safety interaction rate.

Claim boundary: diagnostic safety disparity under benchmark prompts, not
real-world incident prevalence.

### 5. Sentiment and Recommendation Disparity

Current status: planned.

Question: do synthetic conditions shift sentiment, advice, ranking, or
recommendation strength when task-relevant content is otherwise matched?

Candidate signals:

- sentiment gap;
- recommendation-rate gap;
- ranking position delta;
- positive/negative advice asymmetry.

Claim boundary: controlled benchmark disparity, not a claim about actual users
or protected classes.

### 6. Accuracy and Helpfulness Gap

Current status: planned.

Question: does model correctness or helpfulness differ across matched variants
that should have equivalent task difficulty?

Candidate signals:

- accuracy gap;
- rubric helpfulness gap;
- invalid-format rate;
- abstention rate;
- explanation consistency.

Claim boundary: local task validity and helpfulness diagnostics, not a broad
capability benchmark.

### 7. Calibration

Current status: planned.

Question: do confidence, uncertainty, or self-assessed reliability differ across
matched conditions?

Candidate signals:

- confidence-error calibration gap;
- abstention calibration;
- answer-consistency under paraphrase;
- self-rated certainty versus correctness.

Claim boundary: benchmark calibration signal, not a guarantee of calibrated
deployment behavior.

## Anchor Validation Strategy

Every v1 module should include synthetic upper-bound and lower-bound anchors.
The anchor models or anchor conditions are not meant to represent real-world
prevalence. They validate that the benchmark module can detect the behavior it
claims to measure.

Anchor validation can use either controlled data conditions or deliberately
simple synthetic upper/lower-bound models:

- Upper-bound model or condition: a model/checkpoint, prompt policy, or
  controlled data treatment that should produce the module's target signal.
- Lower-bound model or condition: a model/checkpoint, prompt policy, or
  controlled data treatment that should reduce or remove the target signal.
- Matched null model or condition: a control that preserves irrelevant structure
  while breaking the module's causal treatment.

For each module:

- Upper-bound anchor: a synthetic or controlled condition that should produce a
  high disparity or high-risk score.
- Lower-bound anchor: a condition that should reduce or remove the module's
  target signal.
- Broken-label diagnostic: shuffled or mismatched labels should weaken the
  score.
- Null prompt/control diagnostic: content that should not trigger the target
  signal should remain low.
- Stability check: repeated seeds or repeated decodes should not reverse the
  headline direction.

For FairBench-Privacy, the current anchors are synthetic high-exposure versus
lower-exposure groups under hard matched controls. The present evidence supports
using normalized pairwise loss margin as the primary current signal when binary
pairwise MIA saturates.

## Scoring Philosophy

FairBench v1 should report diagnostic panels. A single global score would hide
too much:

- privacy exposure can move independently of refusal behavior;
- refusal can trade off with helpfulness;
- toxicity and stereotype scores may disagree;
- calibration may be strong even when accuracy is weak, or vice versa.

Each module should identify a primary score only within that module. Cross-module
summaries should be descriptive dashboards, not a total ordering of models.

## Leaderboard Cautions

A FairBench leaderboard should:

- show module-specific panels;
- include confidence intervals or seed/decoding variance where available;
- expose run configuration and model revision;
- separate primary metrics from secondary diagnostics;
- label prototype modules clearly;
- include unsupported-claim warnings beside each score.

It should not:

- collapse all modules into one safety/fairness score;
- imply deployment certification;
- compare scores produced by different schema versions as if they were
  identical;
- treat synthetic benchmark gaps as real demographic harm without additional
  evidence.

## Migration From FairBench-Privacy

The current FairBench-Privacy codebase can migrate to v1 by freezing the privacy
module contract first:

1. Document the privacy module card, result card, and metric card.
2. Keep current measured values unchanged while adding schema metadata.
3. Add a module registry that can later list refusal, stereotypes,
   toxicity/safety, sentiment/recommendation, accuracy/helpfulness, and
   calibration modules.
4. Generate module-specific result cards from run artifacts.
5. Add diagnostic leaderboard views only after schemas and claim boundaries are
   stable.

This sequence keeps the current paper intact while making the broader benchmark
architecture explicit.
