# Experiment R: summary (frozen at 2ef35ca, Ele.me days 15-28 read once afterwards)

Specification: papers/tempo/EXPERIMENT_REAL.md (changelog records every change before the
evaluation days were read). Gates: G1 PASS (usable share 0.9943), G2 PASS.

## Estimation layer (R1, RD1 = RMSE(own) - RMSE(pooled), log-factor scale)

| data | RD1 | CI95 | decision |
|---|---|---|---|
| Meituan, 8 days LOO | -0.0031 | [-0.0073, +0.0001] | inconclusive |
| Ele.me history days 1-14 LOO | -0.0013 | [-0.0023, -0.0004] | inconclusive (CI below 0) |
| **Ele.me days 15-28, confirmatory** | **+0.0061** | **[+0.0027, +0.0098]** | **pooled better** |

On the confirmatory days pooling lowers RMSE by about 4% of the own-only RMSE (0.157 vs
0.163); the gain is largest early in the day (10:00: 0.0165) and vanishes by 19:00.
Both pooled and own estimators halve the error of the history prior (0.341).

## Decision layer (R2, RD2 = saving of TEMPO over per-vehicle learning, % of fixed-law mean cost)

Holm over the six confirmatory cells (r2_holm6_confirmatory.csv):

| data | family | RD2 | CI95 | Holm p | decision |
|---|---|---|---|---|---|
| Meituan | City | 0.00 | [0.00, 0.00] | 1.0 | equivalent (no recourse triggered) |
| Meituan | Dethloff | -1.28 | [-4.42, 1.77] | 1.0 | inconclusive |
| Meituan | SalhiNagy | -1.48 | [-6.93, 2.06] | 1.0 | inconclusive |
| Ele.me 15-28 | City | 0.37 | [-2.28, 3.17] | 1.0 | inconclusive |
| Ele.me 15-28 | Dethloff | 1.02 | [-0.92, 3.06] | 1.0 | inconclusive |
| Ele.me 15-28 | SalhiNagy | -0.76 | [-4.97, 3.24] | 1.0 | inconclusive |

Both learning policies cut cost against the fixed law on Ele.me days 15-28 (Dethloff
297.9 -> 282.1 route, 278.7 TEMPO; oracle 261.3); TEMPO closes 52% of the gap to the
oracle against 43% for per-vehicle learning on Dethloff, 30% vs 19% on City, 68% vs 73% on
SalhiNagy. None of the cost differences between the two learning policies is resolved.

## Reading

Courier day factors vary far less than bike-share factors (city sd 0.07-0.09 vs 0.37).
Pooling helps the estimate of the day factor on the held-out Ele.me days, but at that
variability the cost difference to per-vehicle learning is within noise. The real-data
experiment supports the information claim and does not support a cost claim.
