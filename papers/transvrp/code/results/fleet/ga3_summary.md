# G-A3 summary: headroom test by direct policy search over state-dependent prices

Design: `papers/transvrp/ALGORITHM_V3_STANDBY.md` sections 7, 12, 13 and the G-A2 summary. Code: `papers/transvrp/code/transvrp/fleet/ga3.py` (imports `ga1.py`, `ga2.py`, `dual_bound.py`). Table: `ga3_table.csv`.

## Setup

- Same world as G-A2: R = 20 routes (default_rng(1)), a = 0.3, rho = 0.5, start offsets default_rng(3), latest planned finish L = 567.7875, test days N = 2000 (seed 7), tuning days N = 2000 (seed 11), return noise seeds (7, 99) and (11, 99).
- Time buckets: 4 equal-width buckets of [0, L]. Free-vehicle cells: j = 1, 2, 3+ (j = min(free vehicles, 3)).
- Price grid: 21 points on [0, 159.8402] (also the reserve grid).
- Coordinate descent: start from the best static price of the same (variant, K) (tuned on tuning days in G-A2); each sweep tries all 21 values per cell and moves only on strict improvement; at most 6 sweeps.

## Reproduction of G-A2 baselines

Test means of fcfs, static price and rent recomputed here, compared with `ga2_table.csv`:

| variant | K | policy | recomputed | ga2_table.csv | abs diff |
|---|---|---|---|---|---|
| oneshot | 1 | fcfs | 642.581892 | 642.581892 | 4.6e-07 |
| oneshot | 1 | static | 635.509890 | 635.509890 | 5.6e-08 |
| oneshot | 1 | rent | 636.538369 | 636.538369 | 3.6e-07 |
| oneshot | 2 | fcfs | 626.479510 | 626.479510 | 1.0e-09 |
| oneshot | 2 | static | 614.676755 | 614.676755 | 9.9e-08 |
| oneshot | 2 | rent | 616.002781 | 616.002781 | 2.0e-07 |
| oneshot | 4 | fcfs | 595.148509 | 595.148509 | 2.3e-07 |
| oneshot | 4 | static | 579.237266 | 579.237266 | 9.7e-08 |
| oneshot | 4 | rent | 581.620949 | 581.620949 | 3.2e-07 |
| rand | 1 | fcfs | 615.122171 | 615.122171 | 3.4e-07 |
| rand | 1 | static | 608.892840 | 608.892840 | 1.8e-07 |
| rand | 1 | rent | 608.417397 | 608.417397 | 3.1e-08 |
| rand | 2 | fcfs | 576.828279 | 576.828279 | 2.7e-07 |
| rand | 2 | static | 569.833543 | 569.833543 | 4.9e-07 |
| rand | 2 | rent | 568.937674 | 568.937674 | 2.0e-07 |
| rand | 4 | fcfs | 515.874195 | 515.874195 | 3.7e-07 |
| rand | 4 | static | 512.706644 | 512.706644 | 2.0e-07 |
| rand | 4 | rent | 512.035204 | 512.035204 | 4.3e-07 |

## Test results per variant and K

Test mean cost (se). V = mean(none) - policy. Ratio = V(policy)/V(fcfs) with delta-method se on the paired days. Paired difference = static price minus policy (positive = policy is cheaper), with paired se over the 2,000 test days. Tuning mean = the tuning-day cost of the final table (overfitting check).

### oneshot, K = 1

| policy | tuning mean | test mean (se) | V | V/V(fcfs) (se) | static - policy (se) | handoffs/day | reuses/day | sweeps, converged |
|---|---|---|---|---|---|---|---|---|
| none | 689.637 | 660.391 (14.769) | 0.000 | - | - | 0.000 | 0.000 | - |
| fcfs | 669.960 | 642.582 (14.034) | 17.810 | 1 (by definition) | -7.072 (0.746) | 0.840 | 0.000 | - |
| static price (lam 39.960, idx 5) | 661.831 | 635.510 (14.170) | 24.882 | 1.397 (0.058) | +0.000 (0.000) | 0.598 | 0.000 | - |
| rent | 663.244 | 636.538 (14.167) | 23.853 | 1.339 (0.052) | -1.028 (0.521) | 0.718 | 0.000 | - |
| (a) by_free | 661.831 | 635.510 (14.170) | 24.882 | 1.397 (0.058) | +0.000 (0.000) | 0.598 | 0.000 | 1 sweeps, yes |
| (b) by_time | 660.248 | 634.178 (14.120) | 26.213 | 1.472 (0.070) | +1.332 (0.675) | 0.545 | 0.000 | 3 sweeps, yes |
| (c) by_free_time | 660.248 | 634.178 (14.120) | 26.213 | 1.472 (0.070) | +1.332 (0.675) | 0.545 | 0.000 | 3 sweeps, yes |
| (e) reserve | 661.887 | 635.371 (14.217) | 25.020 | 1.405 (0.063) | +0.139 (0.403) | 0.588 | 0.000 | 2 sweeps, yes |
| (f) reserve_time | 661.098 | 635.268 (14.185) | 25.123 | 1.411 (0.059) | +0.242 (0.444) | 0.603 | 0.000 | 3 sweeps, yes |

Note (K = 1): with one vehicle only j = 1 occurs, so family (a) is one price for all times, the same policy as static; its tuned value is the static value.

### oneshot, K = 2

| policy | tuning mean | test mean (se) | V | V/V(fcfs) (se) | static - policy (se) | handoffs/day | reuses/day | sweeps, converged |
|---|---|---|---|---|---|---|---|---|
| none | 689.637 | 660.391 (14.769) | 0.000 | - | - | 0.000 | 0.000 | - |
| fcfs | 651.034 | 626.480 (13.506) | 33.912 | 1 (by definition) | -11.803 (1.026) | 1.579 | 0.000 | - |
| static price (lam 39.960, idx 5) | 639.458 | 614.677 (13.689) | 45.715 | 1.348 (0.042) | +0.000 (0.000) | 1.026 | 0.000 | - |
| rent | 641.860 | 616.003 (13.719) | 44.389 | 1.309 (0.038) | -1.326 (0.742) | 1.326 | 0.000 | - |
| (a) by_free | 639.050 | 613.827 (13.629) | 46.564 | 1.373 (0.043) | +0.850 (0.443) | 0.958 | 0.000 | 2 sweeps, yes |
| (b) by_time | 637.947 | 613.235 (13.641) | 47.157 | 1.391 (0.044) | +1.442 (0.465) | 1.063 | 0.000 | 3 sweeps, yes |
| (c) by_free_time | 633.703 | 609.173 (13.510) | 51.219 | 1.510 (0.047) | +5.504 (0.580) | 1.085 | 0.000 | 4 sweeps, yes |
| (e) reserve | 645.391 | 620.084 (13.551) | 40.307 | 1.189 (0.027) | -5.408 (0.754) | 1.377 | 0.000 | 2 sweeps, yes |
| (f) reserve_time | 643.176 | 618.333 (13.448) | 42.059 | 1.240 (0.030) | -3.656 (0.886) | 1.323 | 0.000 | 6 sweeps, no (6 sweeps) |

### oneshot, K = 4

| policy | tuning mean | test mean (se) | V | V/V(fcfs) (se) | static - policy (se) | handoffs/day | reuses/day | sweeps, converged |
|---|---|---|---|---|---|---|---|---|
| none | 689.637 | 660.391 (14.769) | 0.000 | - | - | 0.000 | 0.000 | - |
| fcfs | 617.551 | 595.149 (12.636) | 65.243 | 1 (by definition) | -15.911 (1.239) | 2.866 | 0.000 | - |
| static price (lam 31.968, idx 4) | 602.214 | 579.237 (12.809) | 81.154 | 1.244 (0.025) | +0.000 (0.000) | 2.044 | 0.000 | - |
| rent | 604.355 | 581.621 (12.891) | 78.770 | 1.207 (0.023) | -2.384 (0.810) | 2.329 | 0.000 | - |
| (a) by_free | 599.783 | 576.520 (12.700) | 83.872 | 1.286 (0.026) | +2.717 (0.555) | 2.009 | 0.000 | 2 sweeps, yes |
| (b) by_time | 601.406 | 578.447 (12.796) | 81.944 | 1.256 (0.025) | +0.790 (0.305) | 2.148 | 0.000 | 2 sweeps, yes |
| (c) by_free_time | 594.706 | 572.787 (12.615) | 87.604 | 1.343 (0.027) | +6.450 (0.541) | 2.109 | 0.000 | 2 sweeps, yes |
| (e) reserve | 611.574 | 589.182 (12.597) | 71.209 | 1.091 (0.011) | -9.945 (1.116) | 2.712 | 0.000 | 2 sweeps, yes |
| (f) reserve_time | 608.214 | 586.363 (12.478) | 74.029 | 1.135 (0.012) | -7.125 (1.199) | 2.708 | 0.000 | 4 sweeps, yes |

### rand, K = 1

| policy | tuning mean | test mean (se) | V | V/V(fcfs) (se) | static - policy (se) | handoffs/day | reuses/day | sweeps, converged |
|---|---|---|---|---|---|---|---|---|
| none | 689.637 | 660.391 (14.769) | 0.000 | - | - | 0.000 | 0.000 | - |
| fcfs | 639.775 | 615.122 (13.282) | 45.269 | 1 (by definition) | -6.229 (0.972) | 1.927 | 1.087 | - |
| static price (lam 23.976, idx 3) | 633.763 | 608.893 (13.450) | 51.499 | 1.138 (0.025) | +0.000 (0.000) | 1.464 | 0.732 | - |
| rent | 632.746 | 608.417 (13.496) | 51.974 | 1.148 (0.028) | +0.475 (0.820) | 1.497 | 0.779 | - |
| (a) by_free | 633.763 | 608.893 (13.450) | 51.499 | 1.138 (0.025) | +0.000 (0.000) | 1.464 | 0.732 | 1 sweeps, yes |
| (b) by_time | 632.751 | 608.237 (13.451) | 52.154 | 1.152 (0.027) | +0.656 (0.503) | 1.518 | 0.793 | 2 sweeps, yes |
| (c) by_free_time | 632.751 | 608.237 (13.451) | 52.154 | 1.152 (0.027) | +0.656 (0.503) | 1.518 | 0.793 | 2 sweeps, yes |
| (d) by_free_time_busy | 632.751 | 608.237 (13.451) | 52.154 | 1.152 (0.027) | +0.656 (0.503) | 1.518 | 0.793 | 2 sweeps, yes |
| (e) reserve | 632.983 | 607.822 (13.463) | 52.569 | 1.161 (0.027) | +1.071 (0.651) | 1.482 | 0.751 | 2 sweeps, yes |
| (f) reserve_time | 632.282 | 607.186 (13.475) | 53.206 | 1.175 (0.027) | +1.707 (0.707) | 1.457 | 0.748 | 2 sweeps, yes |

### rand, K = 2

| policy | tuning mean | test mean (se) | V | V/V(fcfs) (se) | static - policy (se) | handoffs/day | reuses/day | sweeps, converged |
|---|---|---|---|---|---|---|---|---|
| none | 689.637 | 660.391 (14.769) | 0.000 | - | - | 0.000 | 0.000 | - |
| fcfs | 597.991 | 576.828 (12.173) | 83.563 | 1 (by definition) | -6.995 (0.946) | 3.319 | 1.772 | - |
| static price (lam 15.984, idx 2) | 591.327 | 569.834 (12.322) | 90.558 | 1.084 (0.013) | +0.000 (0.000) | 2.858 | 1.446 | - |
| rent | 590.346 | 568.938 (12.406) | 91.454 | 1.094 (0.016) | +0.896 (0.816) | 2.809 | 1.433 | - |
| (a) by_free | 590.168 | 568.785 (12.400) | 91.607 | 1.096 (0.015) | +1.049 (0.589) | 2.677 | 1.331 | 2 sweeps, yes |
| (b) by_time | 589.294 | 568.748 (12.351) | 91.644 | 1.097 (0.014) | +1.086 (0.532) | 2.783 | 1.414 | 2 sweeps, yes |
| (c) by_free_time | 588.696 | 568.269 (12.429) | 92.123 | 1.102 (0.016) | +1.565 (0.808) | 2.581 | 1.292 | 3 sweeps, yes |
| (d) by_free_time_busy | 588.303 | 568.676 (12.377) | 91.715 | 1.098 (0.014) | +1.157 (0.735) | 2.710 | 1.373 | 2 sweeps, yes |
| (e) reserve | 594.113 | 572.828 (12.178) | 87.564 | 1.048 (0.010) | -2.994 (0.805) | 3.155 | 1.645 | 2 sweeps, yes |
| (f) reserve_time | 593.135 | 573.965 (12.232) | 86.426 | 1.034 (0.010) | -4.132 (0.948) | 3.013 | 1.548 | 3 sweeps, yes |

### rand, K = 4

| policy | tuning mean | test mean (se) | V | V/V(fcfs) (se) | static - policy (se) | handoffs/day | reuses/day | sweeps, converged |
|---|---|---|---|---|---|---|---|---|
| none | 689.637 | 660.391 (14.769) | 0.000 | - | - | 0.000 | 0.000 | - |
| fcfs | 535.467 | 515.874 (10.505) | 144.517 | 1 (by definition) | -3.168 (0.784) | 5.189 | 2.483 | - |
| static price (lam 7.992, idx 1) | 532.166 | 512.707 (10.630) | 147.685 | 1.022 (0.006) | +0.000 (0.000) | 4.829 | 2.247 | - |
| rent | 532.419 | 512.035 (10.699) | 148.356 | 1.027 (0.007) | +0.671 (0.718) | 4.767 | 2.222 | - |
| (a) by_free | 531.339 | 511.199 (10.733) | 149.193 | 1.032 (0.008) | +1.508 (0.680) | 4.553 | 2.100 | 2 sweeps, yes |
| (b) by_time | 530.771 | 510.765 (10.670) | 149.626 | 1.035 (0.007) | +1.942 (0.868) | 4.505 | 2.135 | 3 sweeps, yes |
| (c) by_free_time | 528.976 | 509.830 (10.663) | 150.562 | 1.042 (0.007) | +2.877 (0.601) | 4.696 | 2.248 | 3 sweeps, yes |
| (d) by_free_time_busy | 527.622 | 510.256 (10.684) | 150.135 | 1.039 (0.007) | +2.450 (0.683) | 4.638 | 2.211 | 3 sweeps, yes |
| (e) reserve | 535.045 | 514.737 (10.507) | 145.654 | 1.008 (0.004) | -2.030 (0.810) | 5.088 | 2.406 | 2 sweeps, yes |
| (f) reserve_time | 534.577 | 514.734 (10.514) | 145.657 | 1.008 (0.005) | -2.027 (0.879) | 5.016 | 2.366 | 3 sweeps, yes |

## Tuned tables

Entries are the lam (or theta) values from the grid, with the grid index in brackets.

### oneshot, K = 1

- (a) by_free: lam by j: j=1 39.960, j=2 39.960, j>=3 39.960  [indices 5 5 5]
- (b) by_time: lam by bucket 1..4: 55.944, 55.944, 31.968, 7.992  [indices 7 7 4 1]
- (c) by_free_time: rows j=1,2,3+; cols buckets 1..4: [55.944, 55.944, 31.968, 7.992] | [39.960, 39.960, 39.960, 39.960] | [39.960, 39.960, 39.960, 39.960]  [indices 7 7 4 1 5 5 5 5 5 5 5 5]
- (e) reserve: theta (single) 31.968  [indices 4]
- (f) reserve_time: theta by bucket 1..4: 23.976, 39.960, 31.968, 7.992  [indices 3 5 4 1]

### oneshot, K = 2

- (a) by_free: lam by j: j=1 47.952, j=2 39.960, j>=3 39.960  [indices 6 5 5]
- (b) by_time: lam by bucket 1..4: 39.960, 47.952, 31.968, 7.992  [indices 5 6 4 1]
- (c) by_free_time: rows j=1,2,3+; cols buckets 1..4: [71.928, 55.944, 31.968, 7.992] | [31.968, 39.960, 39.960, 23.976] | [39.960, 39.960, 39.960, 39.960]  [indices 9 7 4 1 4 5 5 3 5 5 5 5]
- (e) reserve: theta (single) 31.968  [indices 4]
- (f) reserve_time: theta by bucket 1..4: 63.936, 47.952, 31.968, 7.992  [indices 8 6 4 1]

### oneshot, K = 4

- (a) by_free: lam by j: j=1 47.952, j=2 23.976, j>=3 31.968  [indices 6 3 4]
- (b) by_time: lam by bucket 1..4: 31.968, 31.968, 23.976, 15.984  [indices 4 4 3 2]
- (c) by_free_time: rows j=1,2,3+; cols buckets 1..4: [39.960, 55.944, 31.968, 0.000] | [63.936, 31.968, 7.992, 15.984] | [31.968, 31.968, 39.960, 15.984]  [indices 5 7 4 0 8 4 1 2 4 4 5 2]
- (e) reserve: theta (single) 31.968  [indices 4]
- (f) reserve_time: theta by bucket 1..4: 63.936, 47.952, 31.968, 7.992  [indices 8 6 4 1]

### rand, K = 1

- (a) by_free: lam by j: j=1 23.976, j=2 23.976, j>=3 23.976  [indices 3 3 3]
- (b) by_time: lam by bucket 1..4: 31.968, 23.976, 23.976, 0.000  [indices 4 3 3 0]
- (c) by_free_time: rows j=1,2,3+; cols buckets 1..4: [31.968, 23.976, 23.976, 0.000] | [23.976, 23.976, 23.976, 23.976] | [23.976, 23.976, 23.976, 23.976]  [indices 4 3 3 0 3 3 3 3 3 3 3 3]
- (d) by_free_time_busy: no-long-busy: [31.968, 23.976, 23.976, 0.000] | [23.976, 23.976, 23.976, 23.976] | [23.976, 23.976, 23.976, 23.976]; long-busy: [23.976, 23.976, 23.976, 23.976] | [23.976, 23.976, 23.976, 23.976] | [23.976, 23.976, 23.976, 23.976]  [indices 4 3 3 0 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3 3]
- (e) reserve: theta (single) 15.984  [indices 2]
- (f) reserve_time: theta by bucket 1..4: 15.984, 23.976, 15.984, 0.000  [indices 2 3 2 0]

### rand, K = 2

- (a) by_free: lam by j: j=1 15.984, j=2 23.976, j>=3 15.984  [indices 2 3 2]
- (b) by_time: lam by bucket 1..4: 15.984, 23.976, 15.984, 0.000  [indices 2 3 2 0]
- (c) by_free_time: rows j=1,2,3+; cols buckets 1..4: [15.984, 23.976, 15.984, 7.992] | [23.976, 31.968, 23.976, 0.000] | [15.984, 15.984, 15.984, 15.984]  [indices 2 3 2 1 3 4 3 0 2 2 2 2]
- (d) by_free_time_busy: no-long-busy: [0.000, 31.968, 7.992, 7.992] | [15.984, 31.968, 23.976, 7.992] | [15.984, 15.984, 15.984, 15.984]; long-busy: [0.000, 15.984, 15.984, 0.000] | [15.984, 15.984, 15.984, 15.984] | [15.984, 15.984, 15.984, 15.984]  [indices 0 4 1 1 2 4 3 1 2 2 2 2 0 2 2 0 2 2 2 2 2 2 2 2]
- (e) reserve: theta (single) 7.992  [indices 1]
- (f) reserve_time: theta by bucket 1..4: 0.000, 23.976, 7.992, 0.000  [indices 0 3 1 0]

### rand, K = 4

- (a) by_free: lam by j: j=1 7.992, j=2 7.992, j>=3 15.984  [indices 1 1 2]
- (b) by_time: lam by bucket 1..4: 0.000, 23.976, 7.992, 0.000  [indices 0 3 1 0]
- (c) by_free_time: rows j=1,2,3+; cols buckets 1..4: [7.992, 7.992, 0.000, 0.000] | [0.000, 7.992, 0.000, 0.000] | [7.992, 23.976, 7.992, 7.992]  [indices 1 1 0 0 0 1 0 0 1 3 1 1]
- (d) by_free_time_busy: no-long-busy: [7.992, 31.968, 0.000, 7.992] | [0.000, 0.000, 0.000, 15.984] | [7.992, 31.968, 7.992, 7.992]; long-busy: [47.952, 7.992, 0.000, 0.000] | [15.984, 7.992, 0.000, 0.000] | [0.000, 15.984, 0.000, 7.992]  [indices 1 4 0 1 0 0 0 2 1 4 1 1 6 1 0 0 2 1 0 0 0 2 0 1]
- (e) reserve: theta (single) 7.992  [indices 1]
- (f) reserve_time: theta by bucket 1..4: 0.000, 15.984, 7.992, 0.000  [indices 0 2 1 0]

## Gap to the best bound (G-A2)

Best bound = larger of the M = 0 and in-sample martingale bounds of G-A2 (`ga2_table.csv`). Gap = (cost - bound) / bound, %.

| variant | K | best bound | source | fcfs | static | rent | best family by tuning (gap %) | best test policy (gap %) |
|---|---|---|---|---|---|---|---|---|
| oneshot | 1 | 615.527 | M (in-sample mu) | 4.40 | 3.25 | 3.41 | (b) by_time (3.03) | (b) by_time (3.03) |
| oneshot | 2 | 582.200 | M (in-sample mu) | 7.61 | 5.58 | 5.81 | (c) by_free_time (4.63) | (c) by_free_time (4.63) |
| oneshot | 4 | 531.001 | M (in-sample mu) | 12.08 | 9.08 | 9.53 | (c) by_free_time (7.87) | (c) by_free_time (7.87) |
| rand | 1 | 570.899 | M (in-sample mu) | 7.75 | 6.66 | 6.57 | (f) reserve_time (6.36) | (f) reserve_time (6.36) |
| rand | 2 | 511.436 | M (in-sample mu) | 12.79 | 11.42 | 11.24 | (d) by_free_time_busy (11.19) | (c) by_free_time (11.11) |
| rand | 4 | 440.125 | M (in-sample mu) | 17.21 | 16.49 | 16.34 | (d) by_free_time_busy (15.93) | (c) by_free_time (15.84) |

## Headline: is there material headroom over the static price? (K = 2)

- oneshot, K = 2: best family by tuning cost = (c) by_free_time. Test cost 609.173 against static 614.677: gain 5.504 cost units (16.23% of V(fcfs) = 33.912); paired se 0.580; exceeds 3 paired se (9.48 se).
- rand, K = 2: best family by tuning cost = (d) by_free_time_busy. Test cost 568.676 against static 569.834: gain 1.157 cost units (1.38% of V(fcfs) = 83.563); paired se 0.735; does NOT exceed 3 paired se (1.57 se).

## Judgment calls and deviations

- Cells: j is the free-vehicle count before the handoff (min with 3); buckets use the event time t, which is the same for all days (offsets are fixed). The bucket width is L/4 with L the latest planned finish (max over routes of offset + duration).
- Busy flag (family d): a vehicle is 'out for longer than 50% of its base' if it is still busy at t and t minus its start exceeds 0.5 x its planned base duration base[r][k] (the deterministic base of the handoff that sent it out). The flag is 1 if any vehicle qualifies.
- Table families (a)-(d) start every cell at the static price of the same (variant, K). Reserve families start at theta = 0 (which is FCFS). Family (e) is a single theta, so one sweep over the 21 values is exhaustive and the second sweep only confirms it.
- Coordinate descent moves only on strict improvement, so no cell moves to a tie. It is monotone by construction: the test sets the tuning cost of each accepted move below the previous.
- Family (a) at K = 1 uses only the j = 1 cell; the search over the other cells cannot change the cost, so those values stay at the static value.
- Selection of the best family is on tuning days only; the test-day best is listed separately.
- Reserve theta is the grid value on the same 21-point grid as the prices (the brief specifies the grid, not the theta range).
- The rent baseline is the G-A2 tuned rent; the static price baseline is the G-A2 tuned price. Both are recomputed here; the test means agree with `ga2_table.csv` to within 5e-7 (the CSV rounding), see the reproduction table.
- Only the constraint busy <= K is enforced by vehicle assignment (first free vehicle), as in G-A2; a handoff with no free vehicle does not end the route.

Runtime: 173.9 s.
