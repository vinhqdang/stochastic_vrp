# S1 sensitivity map: when does information about pickup volumes pay? (SEQ_MODEL.md section 6)

Exploratory; not a gate. Instances: one courier, 3..6 pending tasks, at most 3 known areas (as G2), exact DP over the 92 training rows (equal weights). Sample: up to 60 per city, numpy default_rng(0) over sorted indices (all if fewer). Same instances in all nine settings. Each setting: driver fee F (km rate unchanged) and spread lam, X' = max(0, Xbar + lam (X - Xbar)) column-wise; courier capacity as in G2 (p50). V_OL: best open-loop plan (fixed order, fixed return points, fixed hand-off point), overflow forced.

Shares are pooled over solved instances of a setting, relative to sum(V_DP). Brackets: day-cluster bootstrap 95 % interval (10,000 resamples of calendar dates pooled over cities, seed 0).

## Per setting

| F | lam | Solved | Skipped (time) | Skipped (states) | Mean X'/mean X | (V_OL-V_DP)/sum V_DP | (V_FIX-V_DP)/sum V_DP | (V_DP-V_PI)/sum V_DP | (V_FV-V_DP)/sum V_DP | First action is hand-off |
|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| 8 | 1 | 300 | 0 | 0 | 1.000 | 0.024 [0.020, 0.028] | 0.000 [0.000, 0.000] | 0.008 [0.007, 0.010] | 0.080 [0.065, 0.098] | 0.000 [0.000, 0.000] |
| 8 | 4 | 300 | 0 | 0 | 2.701 | 0.017 [0.015, 0.020] | 0.001 [0.000, 0.001] | 0.008 [0.006, 0.009] | 0.065 [0.051, 0.081] | 0.000 [0.000, 0.000] |
| 8 | 16 | 300 | 0 | 0 | 9.683 | 0.013 [0.010, 0.015] | 0.001 [0.000, 0.002] | 0.008 [0.006, 0.009] | 0.049 [0.038, 0.061] | 0.000 [0.000, 0.000] |
| 1 | 1 | 300 | 0 | 0 | 1.000 | 0.024 [0.020, 0.028] | 0.000 [0.000, 0.000] | 0.008 [0.007, 0.010] | 0.080 [0.065, 0.098] | 0.000 [0.000, 0.000] |
| 1 | 4 | 300 | 0 | 0 | 2.701 | 0.017 [0.015, 0.020] | 0.001 [0.000, 0.001] | 0.008 [0.007, 0.010] | 0.065 [0.051, 0.081] | 0.000 [0.000, 0.000] |
| 1 | 16 | 300 | 0 | 0 | 9.683 | 0.026 [0.021, 0.031] | 0.001 [0.000, 0.001] | 0.065 [0.053, 0.078] | 0.050 [0.040, 0.061] | 0.000 [0.000, 0.000] |
| 0.25 | 1 | 300 | 0 | 0 | 1.000 | 0.024 [0.020, 0.028] | 0.000 [0.000, 0.000] | 0.009 [0.007, 0.011] | 0.080 [0.064, 0.097] | 0.000 [0.000, 0.000] |
| 0.25 | 4 | 300 | 0 | 0 | 2.701 | 0.020 [0.017, 0.023] | 0.001 [0.000, 0.001] | 0.017 [0.013, 0.020] | 0.065 [0.051, 0.080] | 0.000 [0.000, 0.000] |
| 0.25 | 16 | 300 | 0 | 0 | 9.683 | 0.070 [0.058, 0.082] | 0.001 [0.000, 0.001] | 0.131 [0.117, 0.146] | 0.054 [0.044, 0.064] | 0.017 [0.004, 0.031] |

## Ordering checks (tolerance 1e-9; number of solved instances violating each check)

| F | lam | V_PI <= V_DP | V_DP <= V_OL | V_PI <= V_OL | V_OL <= V_EDD | V_DP <= V_FIX | V_FIX <= V_OL | V_FIX <= V_FV | V_DP <= V_FV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 8 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 8 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.25 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.25 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.25 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Pooled means per setting (over solved instances)

| F | lam | Mean V_PI | Mean V_DP | Mean V_FIX | Mean V_FV | Mean V_OL | Mean V_EDD | Mean seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 0.371 | 0.374 | 0.374 | 0.404 | 0.383 | 0.412 | 1.80 |
| 8 | 4 | 0.389 | 0.392 | 0.392 | 0.417 | 0.398 | 0.426 | 1.92 |
| 8 | 16 | 0.525 | 0.529 | 0.529 | 0.555 | 0.535 | 0.564 | 2.04 |
| 1 | 1 | 0.371 | 0.374 | 0.374 | 0.404 | 0.383 | 0.412 | 1.83 |
| 1 | 4 | 0.388 | 0.392 | 0.392 | 0.417 | 0.398 | 0.426 | 1.98 |
| 1 | 16 | 0.488 | 0.522 | 0.522 | 0.548 | 0.535 | 0.564 | 2.10 |
| 0.25 | 1 | 0.371 | 0.374 | 0.374 | 0.404 | 0.383 | 0.412 | 1.88 |
| 0.25 | 4 | 0.384 | 0.391 | 0.391 | 0.416 | 0.398 | 0.426 | 1.92 |
| 0.25 | 16 | 0.427 | 0.491 | 0.492 | 0.518 | 0.526 | 0.564 | 2.03 |

## Runs

Instances sampled per (city): jl 60, yt 60, sh 60, hz 60, cq 60.
Jobs solved in this invocation: 2700; solved rows in total: 2700; skipped rows in total: 0.
Wall time of this run (this invocation): 2039 s.
