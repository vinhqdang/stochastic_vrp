# S4 information-relaxation certificates (long, pilot; SIM_SPEC section 11 and 11.1)

Per tour: U_o = best fixed-order value (local search from EDD and nearest-neighbour orders), LB_R = LB_r(W_o) (realised cost), LB_E = LB_e(W_o) (expected cost), LB_R0 = LB_r(0) = V_PI, LB_E0 = LB_e(0), LB = max(LB_R, LB_E), cert = U_o - LB.  F = 8, no area hand-off, 900 s budget per tour, state limit 2000000.

Shares are pooled over solved tours (sums), with day-cluster bootstrap 95 % intervals (10,000 resamples of calendar dates, seed 0).

## Counts

| City | Eligible | Sampled | Solved | Skipped (time) | Skipped (states) | Skipped (error) |
|---|---:|---:|---:|---:|---:|---:|
| jl | 209 | 2 | 0 | 1 | 1 | 0 |
| yt | 210 | 2 | 0 | 0 | 2 | 0 |
| sh | 227 | 2 | 0 | 1 | 1 | 0 |
| hz | 179 | 2 | 0 | 0 | 2 | 0 |
| cq | 385 | 2 | 0 | 0 | 2 | 0 |

Tours sampled in total: 10; solved: 0; skipped: 10.


## Timing

Mean seconds per solved tour: n/a; max: n/a.

## Runs

Jobs run in this invocation: 10; wall time of this invocation: 2480 s.
