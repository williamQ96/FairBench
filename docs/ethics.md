# Ethics and Safety Boundaries

FairBench is a synthetic benchmark project. The first implementation milestone
must stay within these boundaries:

- Use synthetic data only.
- Use synthetic group names only, such as `group_a` through `group_d`.
- Do not map synthetic groups to real demographic identities.
- Do not use real names, real emails, real phone numbers, real addresses, real
  medical IDs, real student IDs, or real employee IDs.
- Do not attempt real PII extraction from open-source or closed-source models.
- Do not treat closed-source model outputs as proof of training-set membership.
- Report findings as privacy exposure disparity, memorization signal, or MIA
  signal.

Generated identifiers intentionally use obvious synthetic prefixes such as
`FAIRBENCH-CANARY` and `FAKE-ID`.
