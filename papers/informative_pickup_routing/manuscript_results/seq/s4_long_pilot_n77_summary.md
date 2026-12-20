# S4 information-relaxation certificates (long; SIM_SPEC section 11 and 11.1)

Per tour: U_o = best fixed-order value (local search from EDD and nearest-neighbour orders), LB_R = LB_r(W_o) (realised cost), LB_E = LB_e(W_o) (expected cost), LB_R0 = LB_r(0) = V_PI, LB_E0 = LB_e(0), LB = max(LB_R, LB_E), cert = U_o - LB.  F = 8, no area hand-off, 1800 s budget per tour, state limit 10000000.

Shares are pooled over solved tours (sums), with day-cluster bootstrap 95 % intervals (10,000 resamples of calendar dates, seed 0).

## Counts

| City | Eligible | Sampled | Solved | Skipped (time) | Skipped (states) | Skipped (error) |
|---|---:|---:|---:|---:|---:|---:|
| jl | 96 | 2 | 1 | 0 | 0 | 1 |
| yt | 81 | 2 | 2 | 0 | 0 | 0 |
| sh | 84 | 2 | 2 | 0 | 0 | 0 |
| hz | 48 | 2 | 2 | 0 | 0 | 0 |
| cq | 136 | 2 | 2 | 0 | 0 | 0 |

Tours sampled in total: 10; solved: 9; skipped: 1.

## Certified share and bounds (pooled)

| Quantity | Pooled value [95 % bootstrap] |
|---|---|
| cert share sum(cert)/sum(LB) | 0.001 [0.000, 0.002] |
| gap of the fixed order over V_PI: sum(U_o - LB_R0)/sum(LB_R0) | 0.002 [0.000, 0.008] |
| EDD excess: sum(U_EDD - U_o)/sum(U_o) | 0.138 [0.127, 0.208] |
| tours with cert <= 1 % of LB | 9 of 9 |
| sum(LB_R)/sum(LB) (realised share of the max) | 0.9846 |
| sum(LB_E)/sum(LB) | 1.0000 |
| LB_E larger than LB_R (tours) | 5 |
| LB_R larger than LB_E (tours) | 0 |
| LB_R = LB_E within 1e-9 (tours) | 4 |

### Per city

| City | Tours | cert share [bootstrap] | gap over V_PI | EDD excess |
|---|---:|---|---|---|
| jl | 1 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.076 [0.076, 0.076] |
| yt | 2 | 0.000 [0.000, 0.000] | 0.000 [-0.000, 0.000] | 0.150 [0.067, 0.212] |
| sh | 2 | 0.002 [0.002, 0.002] | 0.002 [0.002, 0.002] | 0.110 [0.110, 0.110] |
| hz | 2 | 0.001 [0.000, 0.003] | 0.001 [0.000, 0.003] | 0.165 [0.147, 0.195] |
| cq | 2 | 0.000 [0.000, 0.001] | 0.011 [0.001, 0.028] | 0.080 [0.000, 0.198] |

### By number of pending tasks

| n | Tours | cert share [bootstrap] | gap over V_PI | EDD excess | mean seconds | max seconds |
|---:|---:|---|---|---|---:|---:|
| 7 | 9 | 0.001 [0.000, 0.002] | 0.002 [0.000, 0.008] | 0.138 [0.127, 0.208] | 214.38 | 270.59 |

## Checks (solved tours violating each check; tolerance 1e-9)

| Check | Violations |
|---|---:|
| LB_R <= U_o | 0 |
| LB_E <= U_o | 0 |
| LB <= U_o | 0 |
| LB_R0 <= LB_R (count LB_R0 > LB_R) | 5 |
| LB_E0 <= LB_E (count LB_E0 > LB_E) | 1 |
| viol_lb_u flag (LB > U_o) | 0 |

## Timing

Mean seconds per solved tour: 214.38; max: 270.59.

## Runs

Jobs run in this invocation: 10; wall time of this invocation: 2235 s.
