# Compute and Storage Budget — Fixed-Compute Replication Draft v1

## Measured Pythia-14M pilot

| Quantity | Measured value |
|---|---:|
| Untreated model runs | 16 |
| Replacement model runs | 16 |
| Untreated saved checkpoints per run, including base | 6 |
| Replacement saved checkpoints per run, including base | 4 |
| Replacement mean training/scoring wall time | 32.69 seconds/run |
| Replacement range | 29.76–35.37 seconds/run |
| Maximum recorded CUDA allocation | 2.162 GB |
| Estimated untreated wall time from feasibility timing | 41.5 seconds/run |
| Untreated artifacts | 3.146 GiB |
| Replacement and derived artifacts | 1.937 GiB |
| Combined artifacts | 5.083 GiB |
| Approximate serial GPU time for all 32 models | 19.8 GPU-minutes |

The two installed accelerators allow paired execution, but GPU-minutes—not
elapsed wall time—are the portable budget. Attack derivation is CPU-bound and
small relative to training at this scale. The untreated run predates native
wall-time telemetry, so its value is a measured feasibility estimate rather
than a per-run manifest aggregate.

## Tier-0 budget

| Work | Runs | GPU-time planning value | Storage ceiling |
|---|---:|---:|---:|
| Pythia-14M genuine unique replacement validity | 32 models (16 pairs) | 25 GPU-min | 6 GiB |
| Pythia-70M feasibility | 4 models (2 pairs) | 15 GPU-min | 4 GiB |
| Shadow-attack plumbing | 16 small models | 20 GPU-min | 6 GiB |
| Token/construction audits | deterministic CPU | 2 CPU-hours | 1 GiB |
| Contingency | — | 20 GPU-min | 3 GiB |
| **Tier-0 ceiling** | **52 models** | **80 GPU-min** | **20 GiB** |

## Conditional confirmatory ceiling

Do not allocate this budget until every protocol gate passes. A provisional
two-scale study with 16 paired runs per scale is 64 trained models. Using a
conservative 5x multiplier for the larger scale gives a ceiling of 3 GPU-hours
and 30 GiB. A second architecture adds another 2 GPU-hours and 20 GiB.

Strong LiRA can dominate this budget because shadow models multiply training
runs. Start with a balanced fixed-candidate pilot and stop if it does not
materially improve transferred low-FPR conclusions over Min-K baselines.

## Stop conditions

- Any arm exceeds exact record/update/token balance.
- Replacement records fail near-duplicate gates.
- The primary checkpoint saturates.
- The larger model exceeds 10 GiB peak allocation or 10 minutes per run under
  the pilot schedule.
- Projected raw storage exceeds 50 GiB without an artifact-retention revision.
