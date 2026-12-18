# G2 exact DP: does the sequence matter? (SEQ_MODEL.md section 6)

Cells: one courier, 3..7 pending tasks, at most 3 known areas; exact DP over the 92 training rows (equal weights). Evaluation days 08-01..10-31, snapshots 08:00 and 10:00, six regions per city, H = 20 min, p50 capacity, volumes v = 1 + X_a / n_a, costs of the submitted paper (courier km 0.10, late 1.5, driver fee 8 + 1.2 x 0.10 per km).

## Counts

| City | Eligible | Sampled (cap 400, seed 0) | Solved | Skipped (time > 60 s) | Skipped (state limit) |
|---|---:|---:|---:|---:|---:|
| jl | 761 | 400 | 383 | 11 | 6 |
| yt | 583 | 400 | 385 | 7 | 8 |
| sh | 363 | 363 | 340 | 21 | 2 |
| hz | 207 | 207 | 201 | 4 | 2 |
| cq | 1003 | 400 | 397 | 3 | 0 |

## Pooled values (sums over solved instances)

| Quantity | Sum | Mean |
|---|---:|---:|
| V_PI | 647.04 | 0.379 |
| V_DP | 651.97 | 0.382 |
| V_FIX | 652.12 | 0.382 |
| V_FV | 700.89 | 0.411 |
| V_EDD | 718.54 | 0.421 |

## Gate statistics

| Scope | Instances | g = sum(V_FV-V_DP)/sum(V_FV-V_PI) | Share sum(V_FIX-V_DP)/sum(V_FV-V_PI) |
|---|---:|---:|---:|
| jl | 383 | 0.9333 | 0.0028 |
| yt | 385 | 0.8824 | 0.0024 |
| sh | 340 | 0.9070 | 0.0041 |
| hz | 201 | 0.9168 | 0.0026 |
| cq | 397 | 0.9074 | 0.0021 |
| **pooled** | 1706 | **0.9083** | 0.0027 |

Day-cluster bootstrap 95 % interval for pooled g: [0.8985, 0.9172] (10000 resamples of 92 evaluation dates pooled over the cities, seed 0).

## Ordering checks (tolerance 1e-9; counts of violations)

| Check | Violations |
|---|---:|
| V_PI <= V_DP | 0 |
| V_DP <= V_FIX | 0 |
| V_DP <= V_FV | 0 |
| V_FIX <= V_FV | 0 |

## Runtime

Mean DP states per instance: 125791.5; max seconds per instance: 59.85; total solver seconds: 12765.4.
Build and read time (seconds): jl 12.0; yt 57.4; sh 69.8; hz 96.8; cq 54.5

**Verdict:** GO (pooled g = 0.9083, threshold 0.05).

Notes: V_FIX - V_DP is the part due to adapting the order itself; V_FV - V_DP the part due to the submitted model's first-visit-only decision. Intervals are descriptive for the pooled point estimate.
