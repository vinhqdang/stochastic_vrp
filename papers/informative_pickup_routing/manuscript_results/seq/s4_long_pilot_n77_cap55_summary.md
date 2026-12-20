# S4 information-relaxation certificates (long; SIM_SPEC section 11 and 11.1)

Per tour: U_o = best fixed-order value (local search from EDD and nearest-neighbour orders), LB_R = LB_r(W_o) (realised cost), LB_E = LB_e(W_o) (expected cost), LB_R0 = LB_r(0) = V_PI, LB_E0 = LB_e(0), LB = max(LB_R, LB_E), cert = U_o - LB.  F = 8, no area hand-off, 1800 s budget per tour, state limit 10000000.

Shares are pooled over solved tours (sums), with day-cluster bootstrap 95 % intervals (10,000 resamples of calendar dates, seed 0).

## Counts

| City | Eligible | Sampled | Solved | Skipped (time) | Skipped (states) | Skipped (error) |
|---|---:|---:|---:|---:|---:|---:|
| jl | 96 | 2 | 1 | 0 | 0 | 1 |
| yt | 81 | 2 | 0 | 0 | 0 | 2 |
| sh | 84 | 2 | 0 | 0 | 0 | 2 |
| hz | 48 | 2 | 0 | 0 | 0 | 2 |
| cq | 136 | 2 | 0 | 0 | 0 | 2 |

Tours sampled in total: 10; solved: 1; skipped: 9.

## Certified share and bounds (pooled)

| Quantity | Pooled value [95 % bootstrap] |
|---|---|
| cert share sum(cert)/sum(LB) | 0.009 [0.009, 0.009] |
| gap of the fixed order over V_PI: sum(U_o - LB_R0)/sum(LB_R0) | 0.002 [0.002, 0.002] |
| EDD excess: sum(U_EDD - U_o)/sum(U_o) | 0.060 [0.060, 0.060] |
| tours with cert <= 1 % of LB | 1 of 1 |
| sum(LB_R)/sum(LB) (realised share of the max) | 1.0000 |
| sum(LB_E)/sum(LB) | 1.0000 |
| LB_E larger than LB_R (tours) | 0 |
| LB_R larger than LB_E (tours) | 0 |
| LB_R = LB_E within 1e-9 (tours) | 1 |

### Per city

| City | Tours | cert share [bootstrap] | gap over V_PI | EDD excess |
|---|---:|---|---|---|
| jl | 1 | 0.009 [0.009, 0.009] | 0.002 [0.002, 0.002] | 0.060 [0.060, 0.060] |

### By number of pending tasks

| n | Tours | cert share [bootstrap] | gap over V_PI | EDD excess | mean seconds | max seconds |
|---:|---:|---|---|---|---:|---:|
| 7 | 1 | 0.009 [0.009, 0.009] | 0.002 [0.002, 0.002] | 0.060 [0.060, 0.060] | 275.92 | 275.92 |

## Checks (solved tours violating each check; tolerance 1e-9)

| Check | Violations |
|---|---:|
| LB_R <= U_o | 0 |
| LB_E <= U_o | 0 |
| LB <= U_o | 0 |
| LB_R0 <= LB_R (count LB_R0 > LB_R) | 1 |
| LB_E0 <= LB_E (count LB_E0 > LB_E) | 1 |
| viol_lb_u flag (LB > U_o) | 0 |

## Timing

Mean seconds per solved tour: 275.92; max: 275.92.

## Runs

Jobs run in this invocation: 9; wall time of this invocation: 487 s.
