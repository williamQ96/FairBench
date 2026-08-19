# FairBench Phase 2 development candidate universe

## Status and purpose

`fairbench_phase2_development_v1` is the frozen exploratory input to Phase 2.5.
It makes candidate identity, membership balance, tokenizer boundaries, held-out
calibration support, and corpus partitions concrete before any model is
trained. It is not an empirical result and is not authorized for confirmation.

## Frozen contracts

- Study: `fairbench_curation_phase2_development_v1`
- Tokenizer: `EleutherAI/pythia-14m`
- Tokenizer revision: `cf967c0a9a04383db6f7b1108d86b2962634b4ac`
- Target length: 110 tokenizer IDs
- Maximum serialized sequence: 256 tokenizer IDs
- Maximum prompt-target token-set Jaccard: 0.10
- Model specification:
  `studies/models/fairbench_phase2_pythia14m_development_v1.json`
- Candidate specification:
  `studies/candidate_universe/fairbench_phase2_development_v1.json`
- Bundle manifest SHA-256:
  `d626566e659db0503b703ed9f9a616ff6a6285cc635c336d805e46610d548d37`

The source specification records `source_dirty=true` and baseline commit
`9a13697bee0af3148b508317744561b41f31bc6a`. That is intentional for this
development artifact and makes it ineligible for confirmatory use.

## Inventory

| Partition | Count | Role |
|---|---:|---|
| Evaluation candidates | 72 | 36 matched pairs, 12 per family |
| Membership assignments | 1,152 | 72 candidates × 4 arms × 4 paired run indices |
| Calibration nonmembers | 300 | 100 per family; disjoint held-out negatives |
| Utility reservations | 96 | Independent synthetic source reservation |
| Replacement-pool reservations | 384 | 128 per construction family |

The construction families are token-controlled random secrets, structured
synthetic PII, and cue-resistant naturalistic records. The universe reserves
six counterfactual matched pairs, two canary candidates, and two repeated-record
positive-control candidates. No record represents a real person.

## Validation gates

The checked artifact passes deterministic runtime revalidation for:

- exact tokenizer round-trip and non-initial causal target boundaries;
- exactly 110 target tokens and at most 256 total tokens;
- low-entropy rejection and prompt-target cue-overlap limits;
- zero cross-record target-span collisions at 25, 50, and 100 tokenizer IDs;
- exactly balanced in/out membership within each arm and candidate, with the
  same assignment paired across arms;
- unique IDs, provenance, serialized text, and disjoint evaluation,
  calibration, utility, and replacement sources;
- sufficient calibration support for the candidate 1% zero-false-positive
  operating-point objective;
- immutable file inventory, byte counts, and SHA-256 tamper detection.

Construction imports the tokenizer only. Model weights are not loaded, and no
model training seed is executed.

## Reproduction

From the repository root:

```powershell
python -m stratummia.candidate_universe `
  --spec studies/candidate_universe/fairbench_phase2_development_v1.json `
  --output-dir experiments/runs/fairbench_phase2/candidate_universe_rebuild
```

The writer is atomic and refuses to overwrite an existing directory. A loaded
bundle is hash-checked, strictly parsed, re-tokenized, and semantically
revalidated before downstream use.

## Claim boundary and remaining work

This artifact supports the claim that FairBench has a concrete, balanced,
tokenizer-audited development candidate and calibration design. It does not
show memorization, extraction, a privacy gap, a curation effect, or utility
preservation.

The utility records are reservations rather than a validated benchmark with a
non-inferiority margin. Replacement-pool records are inputs to Phase 2.5, not
evidence that any unique-replacement arm passes lexical, token, edit, and
production-embedding gates. All four curation arms, real model runs,
generation/extraction attempts, positive/null recovery, and utility analysis
remain outstanding.
