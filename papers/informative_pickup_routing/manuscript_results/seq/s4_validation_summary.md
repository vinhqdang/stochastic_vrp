# S4 information-relaxation certificates (validation; SIM_SPEC section 11 and 11.1)

Per tour: U_o = best fixed-order value (local search from EDD and nearest-neighbour orders), LB_R = LB_r(W_o) (realised cost), LB_E = LB_e(W_o) (expected cost), LB_R0 = LB_r(0) = V_PI, LB_E0 = LB_e(0), LB = max(LB_R, LB_E), cert = U_o - LB.  F = 8, no area hand-off, 900 s budget per tour, state limit 2000000.

Shares are pooled over solved tours (sums), with day-cluster bootstrap 95 % intervals (10,000 resamples of calendar dates, seed 0).

## Counts

| City | Eligible | Sampled | Solved | Skipped (time) | Skipped (states) | Skipped (error) |
|---|---:|---:|---:|---:|---:|---:|
| jl | 665 | 60 | 60 | 0 | 0 | 0 |
| yt | 502 | 60 | 60 | 0 | 0 | 0 |
| sh | 279 | 60 | 60 | 0 | 0 | 0 |
| hz | 159 | 60 | 60 | 0 | 0 | 0 |
| cq | 867 | 60 | 60 | 0 | 0 | 0 |

Tours sampled in total: 300; solved: 300; skipped: 0.

## Certified share and bounds (pooled)

| Quantity | Pooled value [95 % bootstrap] |
|---|---|
| cert share sum(cert)/sum(LB) | 0.001 [0.000, 0.001] |
| gap of the fixed order over V_PI: sum(U_o - LB_R0)/sum(LB_R0) | 0.009 [0.007, 0.011] |
| EDD excess: sum(U_EDD - U_o)/sum(U_o) | 0.064 [0.048, 0.081] |
| tours with cert <= 1 % of LB | 293 of 300 |
| sum(LB_R)/sum(LB) (realised share of the max) | 0.9906 |
| sum(LB_E)/sum(LB) | 1.0000 |
| LB_E larger than LB_R (tours) | 130 |
| LB_R larger than LB_E (tours) | 0 |
| LB_R = LB_E within 1e-9 (tours) | 170 |

### Per city

| City | Tours | cert share [bootstrap] | gap over V_PI | EDD excess |
|---|---:|---|---|---|
| jl | 60 | 0.000 [0.000, 0.001] | 0.006 [0.003, 0.009] | 0.108 [0.065, 0.163] |
| yt | 60 | 0.000 [0.000, 0.000] | 0.012 [0.008, 0.017] | 0.087 [0.049, 0.131] |
| sh | 60 | 0.002 [0.000, 0.003] | 0.010 [0.006, 0.013] | 0.036 [0.023, 0.052] |
| hz | 60 | 0.000 [0.000, 0.001] | 0.007 [0.004, 0.010] | 0.040 [0.016, 0.069] |
| cq | 60 | 0.002 [0.000, 0.005] | 0.011 [0.006, 0.017] | 0.048 [0.021, 0.081] |

### By number of pending tasks

| n | Tours | cert share [bootstrap] | gap over V_PI | EDD excess | mean seconds | max seconds |
|---:|---:|---|---|---|---:|---:|
| 3 | 81 | 0.000 [0.000, 0.000] | 0.010 [0.007, 0.015] | 0.040 [0.020, 0.067] | 0.09 | 0.17 |
| 4 | 69 | 0.000 [0.000, 0.000] | 0.007 [0.005, 0.009] | 0.093 [0.041, 0.153] | 0.51 | 0.87 |
| 5 | 78 | 0.002 [0.001, 0.004] | 0.012 [0.007, 0.017] | 0.067 [0.039, 0.098] | 3.35 | 8.02 |
| 6 | 72 | 0.001 [0.000, 0.001] | 0.006 [0.004, 0.010] | 0.062 [0.042, 0.088] | 23.11 | 62.23 |

## Checks (solved tours violating each check; tolerance 1e-9)

| Check | Violations |
|---|---:|
| LB_R <= U_o | 0 |
| LB_E <= U_o | 0 |
| LB <= U_o | 0 |
| LB_R0 <= LB_R (count LB_R0 > LB_R) | 76 |
| LB_E0 <= LB_E (count LB_E0 > LB_E) | 4 |
| viol_lb_u flag (LB > U_o) | 0 |

## Validation against the exact S1 values (fee 8, lam 1)

Joined with s1_instances.csv: 300 solved tours; unjoined: 0.

| Quantity | Value [95 % bootstrap] |
|---|---|
| tightness of LB_R: sum(V_DP-LB_R)/sum(V_DP) | 0.010 [0.007, 0.012] |
| tightness of LB_E: sum(V_DP-LB_E)/sum(V_DP) | 0.000 [0.000, 0.000] |
| tightness of LB: sum(V_DP-LB)/sum(V_DP) | 0.000 [0.000, 0.000] |
| per tour (V_DP-LB)/V_DP: median / mean / max | 0.00 % / 0.02 % / 2.02 % |
| (U_o-V_FIX)/V_FIX pooled | 0.000 [0.000, 0.001] |
| (U_o-V_FIX)/V_FIX per tour: median / max | 0.00 % / 6.10 % |
| U_o equal to V_FIX within 1e-9 | 296 of 300 |
| max abs difference LB_R0 - V_PI | 0.000000000000 |
| LB_R <= V_DP violations | 0 |
| LB_E <= V_DP violations | 0 |
| LB <= V_DP violations | 0 |
| U_o >= V_FIX violations | 0 |

## Timing

Mean seconds per solved tour: 6.56; max: 62.23.

## Runs

Jobs run in this invocation: 300; wall time of this invocation: 2324 s.
