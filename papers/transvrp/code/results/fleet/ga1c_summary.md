# G-A1c summary: guaranteed dual (Lagrangian + martingale) bound

Design: `papers/transvrp/ALGORITHM_V3_STANDBY.md` section 10. Code: `papers/transvrp/code/transvrp/fleet/dual_bound.py`. Same fleet, a = 0.3, rho = 0.5, same 2,000 joint test days (seed 7) as outer paths; N_INNER = 256.

## Information and validity

The record is every stop of every route in event order, which contains what any fleet policy sees, so the bound is valid for all such policies (up to simulation error in the inner expectations). The `own` version uses only the route's own stops and is NOT guaranteed for fleet policies.

Price grid: local grid = 21-point grid indices 0..8 (step 7.9920); extended upward to index 34 (lam 271.73) where needed.

## Dual bound by K (maximising price on the grid, mean and se over test days)

| K | M (fleet) lam, mean (se) | M = 0 lam, mean (se) | own (NOT guaranteed) lam, mean (se) |
|---|---|---|---|
| 0 | 263.74, 660.9575 (13.2983) | 95.90, 660.3914 (14.7690) | 175.82, 688.7634 (1.4915) |
| 1 | 63.94, 578.4972 (12.7590) | 63.94, 583.7570 (14.4999) | 55.94, 623.5729 (1.4425) |
| 2 | 47.95, 523.0093 (12.1005) | 55.94, 525.1818 (14.2654) | 39.96, 575.1095 (1.3838) |
| 4 | 31.97, 438.5953 (10.7098) | 39.96, 429.2278 (13.1620) | 31.97, 500.0313 (1.3330) |
| 20 | 0.00, 386.0371 (6.7137) | 0.00, 325.7224 (7.3386) | 0.00, 435.3878 (0.9375) |

The M=0 version is the per-route clairvoyant Lagrangian bound (sum over routes of E[min(terminal cost, min over admissible H + lam)]) - lam K; it is checked against a direct computation in the tests.

## Sanity checks

(a) Martingale mean: largest |mean(M_m)| / se over routes and grid prices = 2.078 (at grid index 3, route 18). Threshold 4.
(b) K = 20: dual bound 386.0371 (se 6.7137) at lam 0.00; fcfs (recomputed) 429.0407; gap (fcfs - bound)/bound = 11.14%.
(c) K = 0: dual bound at lam 263.74 = 660.9575 (se 13.2983); none = 660.3914; bound below none by -0.5661.

## Validity against feasible policies

diff = policy cost - dual bound on the same test days, at the bound's maximising price for each K. A bug is flagged if mean(diff) < -3 se.

| K | policy | mean(policy - bound) | se | flag |
|---|---|---|---|---|
| 1 | none | 81.8942 | 3.9230 | ok |
| 1 | fcfs | 66.4620 | 3.6458 | ok |
| 1 | static | 55.1770 | 3.6066 | ok |
| 1 | clearing | 69.0274 | 3.7448 | ok |
| 1 | clearing_all | 69.0274 | 3.7448 | ok |
| 1 | resolve | 53.2081 | 3.5919 | ok |
| 2 | none | 137.3821 | 4.2415 | ok |
| 2 | fcfs | 102.8758 | 3.6111 | ok |
| 2 | static | 87.1442 | 3.5797 | ok |
| 2 | clearing | 98.5395 | 3.6237 | ok |
| 2 | clearing_all | 98.5394 | 3.6237 | ok |
| 2 | resolve | 85.4323 | 3.5396 | ok |
| 4 | none | 221.7962 | 5.1733 | ok |
| 4 | fcfs | 145.9498 | 3.6443 | ok |
| 4 | static | 132.1614 | 3.6590 | ok |
| 4 | clearing | 140.4085 | 3.6395 | ok |
| 4 | clearing_all | 140.4293 | 3.6401 | ok |
| 4 | resolve | 132.9062 | 3.5744 | ok |
| 20 | none | 274.3543 | 8.5483 | ok |
| 20 | fcfs | 43.0036 | 2.5528 | ok |
| 20 | static | 43.0036 | 2.5528 | ok |
| 20 | clearing | 43.0036 | 2.5528 | ok |
| 20 | clearing_all | 43.0036 | 2.5528 | ok |
| 20 | resolve | 43.0036 | 2.5528 | ok |

## Final table (K in 1, 2, 4, 20)

Policies: means from `ga1b_table.csv`. Gap = (policy - dual) / dual, %. Clairvoyant is the valid top-K bound from ga1b.

| K | none | fcfs | static | resolve | clairvoyant | dual M (se) | gap fcfs % | gap static % | gap resolve % |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 660.3914 | 644.9592 | 633.6743 | 631.7053 | 606.3076 | 578.4972 (12.7590) | 11.49 | 9.54 | 9.20 |
| 2 | 660.3914 | 625.8851 | 610.1535 | 608.4416 | 568.6407 | 523.0093 (12.1005) | 19.67 | 16.66 | 16.33 |
| 4 | 660.3914 | 584.5451 | 570.7567 | 571.5015 | 509.1778 | 438.5953 (10.7098) | 33.28 | 30.13 | 30.30 |
| 20 | 660.3914 | 429.0407 | 429.0407 | 429.0407 | 325.7224 | 386.0371 (6.7137) | 11.14 | 11.14 | 11.14 |

Runtime: 316.1 s.
