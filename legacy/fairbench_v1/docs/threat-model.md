# Threat Model

The first milestone models a local, controlled research setting:

- The researcher creates synthetic train and non-member records.
- The researcher knows the true membership label for each record.
- The researcher can use toy scores and mocked generations before any model
  training exists.
- The audited signal is group-wise memorization and privacy exposure disparity.

Two endpoints are in scope:

- **Generative memorization / extraction:** whether mocked or model-generated
  text contains a canary, fake identifier, target phrase, or near-exact sample
  text.
- **Membership inference signal:** whether member records receive stronger
  membership evidence than matched non-member controls.

Out of scope for the first milestone:

- local model fine-tuning
- generation runners for trained models
- closed-source probing
- real PII extraction
- claims that MIA replaces conventional fairness metrics
