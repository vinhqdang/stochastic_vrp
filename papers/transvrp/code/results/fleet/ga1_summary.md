# G-A1 summary: one-shot standby vehicles (prototype)

Design: `papers/transvrp/ALGORITHM_V3_STANDBY.md` sections 1-3 and 8. Code: `papers/transvrp/code/transvrp/fleet/ga1.py`.

## Parameters

- Fleet: R = 20 routes, seeded sample (default_rng(1)) without replacement from the 62 eligible routes.
- Demand: one-factor lognormal, a = 0.3 (rho = 0.5); candidates tried in order [0.3, 0.2, 0.4, 0.5, 0.15], accepted when the fleet mean no-recourse breach rate is in [0.05, 0.40].
- Training: N = 20000 days per route (seed 100 + fleet position); test: N = 2000 joint days (seed 7).
- Price grid: 21 points on [0, 159.8] (max emergency price over the fleet).
- Clock: cumulative planned distance D/scale to each stop (no service times).

## Breach rates (no recourse, test days)

- a = 0.3: fleet mean 0.3716, min 0.0810, median 0.4200, max 0.5150

## Handoffs wanted by the unlimited policy (fcfs, K = R)

- Mean handoffs per day: 7.385; quantiles 50/90/99: 6.0 / 16.0 / 19.0.
- Self-check: K = R fcfs equals the sum of decoupled lam = 0 route costs; max absolute deviation per day = 4.547e-13.

## Table

| K | policy_or_bound | mean_cost | stderr | mean_handoffs_per_day |
|---|---|---|---|---|
| 0 | none | 660.3914 | 14.7690 | 0.000 |
| 0 | fcfs | 660.3914 | 14.7690 | 0.000 |
| 0 | static | 660.3914 | 14.7690 | 0.000 |
| 0 | clearing | 660.3914 | 14.7690 | 0.000 |
| 0 | clairvoyant_topK_bound | 660.3914 | 14.7690 | n/a |
| 0 | lagrangian_est_test | 660.3914 | 14.7690 | 0.000 |
| 0 | lagrangian_est_train | 687.6729 | n/a | n/a |
| 1 | none | 660.3914 | 14.7690 | 0.000 |
| 1 | fcfs | 644.9592 | 14.1338 | 0.840 |
| 1 | static | 633.6743 | 14.0937 | 0.491 |
| 1 | clearing | 647.5246 | 14.3920 | 0.365 |
| 1 | clairvoyant_topK_bound | 606.3076 | 14.1217 | n/a |
| 1 | lagrangian_est_test | 600.7431 | 14.1811 | 1.178 |
| 1 | lagrangian_est_train | 625.9912 | n/a | n/a |
| 2 | none | 660.3914 | 14.7690 | 0.000 |
| 2 | fcfs | 625.8851 | 13.5292 | 1.579 |
| 2 | static | 610.1535 | 13.5549 | 1.026 |
| 2 | clearing | 621.5488 | 13.6952 | 1.066 |
| 2 | clairvoyant_topK_bound | 568.6407 | 13.5577 | n/a |
| 2 | lagrangian_est_test | 555.5722 | 13.6684 | 2.314 |
| 2 | lagrangian_est_train | 579.8856 | n/a | n/a |
| 4 | none | 660.3914 | 14.7690 | 0.000 |
| 4 | fcfs | 584.5451 | 12.4042 | 2.866 |
| 4 | static | 570.7567 | 12.5544 | 2.044 |
| 4 | clearing | 579.0037 | 12.5659 | 2.334 |
| 4 | clairvoyant_topK_bound | 509.1778 | 12.4456 | n/a |
| 4 | lagrangian_est_test | 483.4648 | 12.8003 | 3.768 |
| 4 | lagrangian_est_train | 506.3451 | n/a | n/a |
| 20 | none | 660.3914 | 14.7690 | 0.000 |
| 20 | fcfs | 429.0407 | 7.9144 | 7.385 |
| 20 | static | 429.0407 | 7.9144 | 7.385 |
| 20 | clearing | 429.0407 | 7.9144 | 7.385 |
| 20 | clairvoyant_topK_bound | 325.7224 | 7.3386 | n/a |
| 20 | lagrangian_est_test | 429.0407 | 7.9144 | 7.385 |
| 20 | lagrangian_est_train | 441.3668 | n/a | n/a |

`lagrangian_est_test`: max over the grid of [mean over test days of the summed decoupled lagrangian cost - lam K]; estimated, not a guaranteed bound. `lagrangian_est_train`: the same with the training values V_lagr. `clairvoyant_topK_bound` is a valid per-day lower bound.

## Gap analysis per K

gap = (fcfs - lagrangian_est_test) / lagrangian_est_test; closed share = (fcfs - policy) / (fcfs - lagrangian_est_test); paired difference is fcfs - clearing per day with its standard error.

| K | gap_fcfs % | closed by static | closed by clearing | fcfs - clearing (mean, se) |
|---|---|---|---|---|
| 0 | 0.00 | n/a | n/a | 0.0000 (0.0000) |
| 1 | 7.36 | 0.255 | -0.058 | -2.5654 (0.9036) |
| 2 | 12.66 | 0.224 | 0.062 | 4.3363 (1.0807) |
| 4 | 20.91 | 0.136 | 0.055 | 5.5413 (1.1638) |
| 20 | 0.00 | n/a | n/a | 0.0000 (0.0000) |

## Pass rule at K = 2

PASS requires fcfs at least 3.0% above the estimated Lagrangian bound and clearing closing at least 50% of that gap. Observed: gap 12.66%, clearing closes 0.062. Result: **FAIL**.

Runtime: 21.4 s.

