# S4 information-relaxation certificates (long; SIM_SPEC section 11 and 11.1)

Per tour: U_o = best fixed-order value (local search from EDD and nearest-neighbour orders), LB_R = LB_r(W_o) (realised cost), LB_E = LB_e(W_o) (expected cost), LB_R0 = LB_r(0) = V_PI, LB_E0 = LB_e(0), LB = max(LB_R, LB_E), cert = U_o - LB.  F = 8, no area hand-off, 1800 s budget per tour, state limit 10000000.

Shares are pooled over solved tours (sums), with day-cluster bootstrap 95 % intervals (10,000 resamples of calendar dates, seed 0).

## Counts

| City | Eligible | Sampled | Solved | Skipped (time) | Skipped (states) | Skipped (error) |
|---|---:|---:|---:|---:|---:|---:|
| jl | 96 | 10 | 10 | 0 | 0 | 0 |
| yt | 81 | 10 | 10 | 0 | 0 | 0 |
| sh | 84 | 10 | 10 | 0 | 0 | 0 |
| hz | 48 | 10 | 10 | 0 | 0 | 0 |
| cq | 136 | 10 | 10 | 0 | 0 | 0 |

Tours sampled in total: 50; solved: 50; skipped: 0.

## Certified share and bounds (pooled)

| Quantity | Pooled value [95 % bootstrap] |
|---|---|
| cert share sum(cert)/sum(LB) | 0.002 [0.001, 0.005] |
| gap of the fixed order over V_PI: sum(U_o - LB_R0)/sum(LB_R0) | 0.008 [0.005, 0.012] |
| EDD excess: sum(U_EDD - U_o)/sum(U_o) | 0.082 [0.057, 0.107] |
| tours with cert <= 1 % of LB | 47 of 50 |
| sum(LB_R)/sum(LB) (realised share of the max) | 0.9948 |
| sum(LB_E)/sum(LB) | 1.0000 |
| LB_E larger than LB_R (tours) | 10 |
| LB_R larger than LB_E (tours) | 0 |
| LB_R = LB_E within 1e-9 (tours) | 40 |

### Per city

| City | Tours | cert share [bootstrap] | gap over V_PI | EDD excess |
|---|---:|---|---|---|
| jl | 10 | 0.001 [0.000, 0.004] | 0.008 [0.001, 0.017] | 0.155 [0.085, 0.237] |
| yt | 10 | 0.000 [0.000, 0.001] | 0.006 [0.002, 0.011] | 0.069 [0.023, 0.131] |
| sh | 10 | 0.007 [0.000, 0.026] | 0.016 [0.006, 0.032] | 0.072 [0.038, 0.112] |
| hz | 10 | 0.001 [0.000, 0.002] | 0.006 [0.001, 0.015] | 0.078 [0.024, 0.130] |
| cq | 10 | 0.003 [0.000, 0.007] | 0.009 [0.002, 0.019] | 0.051 [0.021, 0.091] |

### By number of pending tasks

| n | Tours | cert share [bootstrap] | gap over V_PI | EDD excess | mean seconds | max seconds |
|---:|---:|---|---|---|---:|---:|
| 7 | 50 | 0.002 [0.001, 0.005] | 0.008 [0.005, 0.012] | 0.082 [0.057, 0.107] | 194.65 | 344.43 |

## Checks (solved tours violating each check; tolerance 1e-9)

| Check | Violations |
|---|---:|
| LB_R <= U_o | 0 |
| LB_E <= U_o | 0 |
| LB <= U_o | 0 |
| LB_R0 <= LB_R (count LB_R0 > LB_R) | 11 |
| LB_E0 <= LB_E (count LB_E0 > LB_E) | 2 |
| viol_lb_u flag (LB > U_o) | 0 |

## Timing

Mean seconds per solved tour: 194.65; max: 344.43.

## Runs

Jobs run in this invocation: 50; wall time of this invocation: 9991 s.
