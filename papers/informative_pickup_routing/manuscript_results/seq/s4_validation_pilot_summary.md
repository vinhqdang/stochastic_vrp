# S4 information-relaxation certificates (validation, pilot; SIM_SPEC section 11 and 11.1)

Per tour: U_o = best fixed-order value (local search from EDD and nearest-neighbour orders), LB_R = LB_r(W_o) (realised cost), LB_E = LB_e(W_o) (expected cost), LB_R0 = LB_r(0) = V_PI, LB_E0 = LB_e(0), LB = max(LB_R, LB_E), cert = U_o - LB.  F = 8, no area hand-off, 900 s budget per tour, state limit 2000000.

Shares are pooled over solved tours (sums), with day-cluster bootstrap 95 % intervals (10,000 resamples of calendar dates, seed 0).

## Counts

| City | Eligible | Sampled | Solved | Skipped (time) | Skipped (states) | Skipped (error) |
|---|---:|---:|---:|---:|---:|---:|
| jl | 665 | 4 | 4 | 0 | 0 | 0 |
| yt | 502 | 4 | 4 | 0 | 0 | 0 |
| sh | 279 | 4 | 4 | 0 | 0 | 0 |
| hz | 159 | 4 | 4 | 0 | 0 | 0 |
| cq | 867 | 4 | 4 | 0 | 0 | 0 |

Tours sampled in total: 20; solved: 20; skipped: 0.

## Certified share and bounds (pooled)

| Quantity | Pooled value [95 % bootstrap] |
|---|---|
| cert share sum(cert)/sum(LB) | 0.002 [-0.000, 0.003] |
| gap of the fixed order over V_PI: sum(U_o - LB_R0)/sum(LB_R0) | 0.009 [0.005, 0.010] |
| EDD excess: sum(U_EDD - U_o)/sum(U_o) | 0.059 [0.035, 0.062] |
| tours with cert <= 1 % of LB | 18 of 20 |
| sum(LB_R)/sum(LB) (realised share of the max) | 0.9914 |
| sum(LB_E)/sum(LB) | 1.0000 |
| LB_E larger than LB_R (tours) | 9 |
| LB_R larger than LB_E (tours) | 0 |
| LB_R = LB_E within 1e-9 (tours) | 11 |

### Per city

| City | Tours | cert share [bootstrap] | gap over V_PI | EDD excess |
|---|---:|---|---|---|
| jl | 4 | 0.002 [0.000, 0.002] | 0.015 [0.014, 0.018] | 0.187 [0.157, 0.192] |
| yt | 4 | 0.000 [-0.000, 0.000] | 0.005 [0.002, 0.006] | 0.043 [0.000, 0.053] |
| sh | 4 | 0.010 [0.010, 0.010] | 0.021 [0.021, 0.021] | 0.035 [0.035, 0.035] |
| hz | 4 | 0.000 [-0.000, 0.000] | 0.000 [0.000, 0.003] | 0.010 [0.010, 0.015] |
| cq | 4 | 0.001 [0.000, 0.001] | 0.012 [0.000, 0.014] | 0.074 [0.000, 0.087] |

### By number of pending tasks

| n | Tours | cert share [bootstrap] | gap over V_PI | EDD excess | mean seconds | max seconds |
|---:|---:|---|---|---|---:|---:|
| 3 | 2 | -0.000 [-0.000, 0.000] | 0.013 [0.000, 0.019] | 0.162 [0.000, 0.242] | 0.12 | 0.16 |
| 4 | 6 | 0.000 [0.000, 0.000] | 0.011 [0.011, 0.013] | 0.104 [0.101, 0.117] | 0.72 | 0.93 |
| 5 | 4 | 0.004 [0.004, 0.004] | 0.015 [0.015, 0.015] | 0.032 [0.032, 0.032] | 66.20 | 162.33 |
| 6 | 8 | 0.003 [-0.000, 0.003] | 0.006 [0.002, 0.006] | 0.045 [0.000, 0.050] | 50.01 | 151.24 |

## Checks (solved tours violating each check; tolerance 1e-9)

| Check | Violations |
|---|---:|
| LB_R <= U_o | 0 |
| LB_E <= U_o | 0 |
| LB <= U_o | 0 |
| LB_R0 <= LB_R (count LB_R0 > LB_R) | 7 |
| LB_E0 <= LB_E (count LB_E0 > LB_E) | 0 |
| viol_lb_u flag (LB > U_o) | 0 |

## Validation against the exact S1 values (fee 8, lam 1)

Joined with s1_instances.csv: 20 solved tours; unjoined: 0.

| Quantity | Value [95 % bootstrap] |
|---|---|
| tightness of LB_R: sum(V_DP-LB_R)/sum(V_DP) | 0.009 [0.009, 0.010] |
| tightness of LB_E: sum(V_DP-LB_E)/sum(V_DP) | 0.001 [-0.000, 0.001] |
| tightness of LB: sum(V_DP-LB)/sum(V_DP) | 0.001 [-0.000, 0.001] |
| per tour (V_DP-LB)/V_DP: median / mean / max | 0.00 % / 0.12 % / 2.02 % |
| (U_o-V_FIX)/V_FIX pooled | 0.001 [0.000, 0.001] |
| (U_o-V_FIX)/V_FIX per tour: median / max | 0.00 % / 2.86 % |
| U_o equal to V_FIX within 1e-9 | 18 of 20 |
| max abs difference LB_R0 - V_PI | 0.000000000000 |
| LB_R <= V_DP violations | 0 |
| LB_E <= V_DP violations | 0 |
| LB <= V_DP violations | 0 |
| U_o >= V_FIX violations | 0 |

## Timing

Mean seconds per solved tour: 33.47; max: 162.33.

## Runs

Jobs run in this invocation: 20; wall time of this invocation: 1050 s.
