# G-A2 summary: reusable standby vehicles with random return (prototype)

Design: `papers/transvrp/ALGORITHM_V3_STANDBY.md` sections 7, 12, 13. Code: `papers/transvrp/code/transvrp/fleet/ga2.py`. Built on `ga1.py` (fleet, demand, training data, clock) and `dual_bound.py` (fleet-information martingale).

## Parameters

- Fleet: R = 20 routes, as G-A1 (default_rng(1)); demand a = 0.3, rho = 0.5; no-recourse breach rate (fleet mean) 0.3716.
- Training: as G-A1 (N = 20000 per route). Test days: N = 2000, seed 7 (demand) and seed (7, 99) for return noise. Tuning days: N = 2000, seed 11 (demand) and (11, 99) for return noise.
- Price grid (lam, and rho for rent): 21 points on [0, 159.8402].
- Start offsets: s_r ~ U[0, 2 Dbar], default_rng(3).
- Variants: one-shot (T = inf); deterministic return (sigma = sigma_F = 0); random return (sigma = 0.3, sigma_F = 0.2). K in [1, 2, 4, 20].
- Pass rule (random return, K = 2): PASS iff FCFS is at least 3% above the best bound AND max(V(price), V(rent)) >= 1.25 V(fcfs), with V(x) = none - x.

## Start offsets and base durations

- Mean planned route duration Dbar = 175.3179 (scaled distance units; the depot-to-depot duration of a route including the return leg).
- Offsets s_r: min 30.0317, median 159.9211, max 335.3015 (= 0.171 to 1.913 Dbar).
- Latest planned finish (max over routes of s_r + duration): 567.7875 = 3.239 Dbar.
- Base duration of a handoff at decision stages (k <= m-1), relative to Dbar: mean 0.738, min 0.083, 10th pct 0.264, median 0.746, 90th pct 1.186, max 1.846.
- Base relative to the latest finish: mean 0.228.

## Sanity checks

- One-shot LP with M = 0 against the top-K clairvoyant of ga1 (`clairvoyant_terms`), maximum absolute day-level difference over all test days:

  - K = 1: 0.00e+00
  - K = 2: 0.00e+00
  - K = 4: 2.27e-13
  - K = 20: 3.41e-13

- Martingale endpoint check, largest |mean(M_m)| / se over routes and the martingale grid: 2.306 (threshold 4).

## Results by variant and K

Mean cost per day (se over test days), handoffs and reuses per day. Tuned parameter = the grid value (lam for price, rho for rent) with the lowest mean cost on the tuning days.

### one-shot (oneshot)

K = 1

| policy | tuned param | mean (se) | handoffs/day | reuses/day | V = none - policy |
|---|---|---|---|---|---|
| none | - | 660.391 (14.769) | 0.000 | 0.000 | 0.000 |
| fcfs | - | 642.582 (14.034) | 0.840 | 0.000 | 17.810 |
| price | 39.9600 (idx 5) | 635.510 (14.170) | 0.598 | 0.000 | 24.882 |
| rent | 23.9760 (idx 3) | 636.538 (14.167) | 0.718 | 0.000 | 23.853 |
| bound M = 0 |  | 606.308 (14.122) | | | |
| bound M (in-sample mu) | mu = 47.9521 (idx 6) | 615.527 (12.428) | | | |
| bound M (parity-split mu) |  | 615.527 (12.428) | | | |

K = 2

| policy | tuned param | mean (se) | handoffs/day | reuses/day | V = none - policy |
|---|---|---|---|---|---|
| none | - | 660.391 (14.769) | 0.000 | 0.000 | 0.000 |
| fcfs | - | 626.480 (13.506) | 1.579 | 0.000 | 33.912 |
| price | 39.9600 (idx 5) | 614.677 (13.689) | 1.026 | 0.000 | 45.715 |
| rent | 23.9760 (idx 3) | 616.003 (13.719) | 1.326 | 0.000 | 44.389 |
| bound M = 0 |  | 568.641 (13.558) | | | |
| bound M (in-sample mu) | mu = 23.9760 (idx 3) | 582.200 (11.877) | | | |
| bound M (parity-split mu) |  | 581.873 (11.807) | | | |

K = 4

| policy | tuned param | mean (se) | handoffs/day | reuses/day | V = none - policy |
|---|---|---|---|---|---|
| none | - | 660.391 (14.769) | 0.000 | 0.000 | 0.000 |
| fcfs | - | 595.149 (12.636) | 2.866 | 0.000 | 65.243 |
| price | 31.9680 (idx 4) | 579.237 (12.809) | 2.044 | 0.000 | 81.154 |
| rent | 23.9760 (idx 3) | 581.621 (12.891) | 2.329 | 0.000 | 78.770 |
| bound M = 0 |  | 509.178 (12.446) | | | |
| bound M (in-sample mu) | mu = 23.9760 (idx 3) | 531.001 (10.720) | | | |
| bound M (parity-split mu) |  | 531.001 (10.720) | | | |

K = 20

| policy | tuned param | mean (se) | handoffs/day | reuses/day | V = none - policy |
|---|---|---|---|---|---|
| none | - | 660.391 (14.769) | 0.000 | 0.000 | 0.000 |
| fcfs | - | 429.041 (7.914) | 7.385 | 0.000 | 231.351 |
| price | 0.0000 (idx 0) | 429.041 (7.914) | 7.385 | 0.000 | 231.351 |
| rent | 0.0000 (idx 0) | 429.041 (7.914) | 7.385 | 0.000 | 231.351 |
| bound M = 0 |  | 325.722 (7.339) | | | |
| bound M (in-sample mu) | mu = 0.0000 (idx 0) | 387.502 (6.683) | | | |
| bound M (parity-split mu) |  | 387.502 (6.683) | | | |

### deterministic return (det)

K = 1

| policy | tuned param | mean (se) | handoffs/day | reuses/day | V = none - policy |
|---|---|---|---|---|---|
| none | - | 660.391 (14.769) | 0.000 | 0.000 | 0.000 |
| fcfs | - | 617.063 (13.322) | 1.868 | 1.028 | 43.328 |
| price | 23.9760 (idx 3) | 610.144 (13.467) | 1.413 | 0.682 | 50.248 |
| rent | 23.9760 (idx 3) | 609.902 (13.522) | 1.452 | 0.734 | 50.490 |
| bound M = 0 |  | 565.855 (13.408) | | | |
| bound M (in-sample mu) | mu = 23.9760 (idx 3) | 582.752 (11.879) | | | |
| bound M (parity-split mu) |  | 582.514 (11.893) | | | |

K = 2

| policy | tuned param | mean (se) | handoffs/day | reuses/day | V = none - policy |
|---|---|---|---|---|---|
| none | - | 660.391 (14.769) | 0.000 | 0.000 | 0.000 |
| fcfs | - | 579.455 (12.234) | 3.208 | 1.657 | 80.937 |
| price | 23.9760 (idx 3) | 573.513 (12.492) | 2.400 | 1.077 | 86.879 |
| rent | 15.9840 (idx 2) | 572.477 (12.473) | 2.703 | 1.317 | 87.915 |
| bound M = 0 |  | 499.855 (12.153) | | | |
| bound M (in-sample mu) | mu = 15.9840 (idx 2) | 530.776 (10.695) | | | |
| bound M (parity-split mu) |  | 530.776 (10.695) | | | |

K = 4

| policy | tuned param | mean (se) | handoffs/day | reuses/day | V = none - policy |
|---|---|---|---|---|---|
| none | - | 660.391 (14.769) | 0.000 | 0.000 | 0.000 |
| fcfs | - | 521.060 (10.614) | 5.054 | 2.322 | 139.331 |
| price | 15.9840 (idx 2) | 517.277 (10.874) | 4.271 | 1.823 | 143.115 |
| rent | 7.9920 (idx 1) | 517.361 (10.799) | 4.648 | 2.075 | 143.030 |
| bound M = 0 |  | 416.771 (10.153) | | | |
| bound M (in-sample mu) | mu = 7.9920 (idx 1) | 462.388 (8.913) | | | |
| bound M (parity-split mu) |  | 462.388 (8.913) | | | |

K = 20

| policy | tuned param | mean (se) | handoffs/day | reuses/day | V = none - policy |
|---|---|---|---|---|---|
| none | - | 660.391 (14.769) | 0.000 | 0.000 | 0.000 |
| fcfs | - | 429.041 (7.914) | 7.385 | 2.330 | 231.351 |
| price | 0.0000 (idx 0) | 429.041 (7.914) | 7.385 | 2.330 | 231.351 |
| rent | 0.0000 (idx 0) | 429.041 (7.914) | 7.385 | 2.330 | 231.351 |
| bound M = 0 |  | 325.722 (7.339) | | | |
| bound M (in-sample mu) | mu = 0.0000 (idx 0) | 387.502 (6.683) | | | |
| bound M (parity-split mu) |  | 387.502 (6.683) | | | |

### random return (rand)

K = 1

| policy | tuned param | mean (se) | handoffs/day | reuses/day | V = none - policy |
|---|---|---|---|---|---|
| none | - | 660.391 (14.769) | 0.000 | 0.000 | 0.000 |
| fcfs | - | 615.122 (13.282) | 1.927 | 1.087 | 45.269 |
| price | 23.9760 (idx 3) | 608.893 (13.450) | 1.464 | 0.732 | 51.499 |
| rent | 23.9760 (idx 3) | 608.417 (13.496) | 1.497 | 0.779 | 51.974 |
| price_det_on_rand | 23.9760 (idx 3, tuned on det) | 608.893 (13.450) | 1.464 | 0.732 | 51.499 |
| rent_det_on_rand | 23.9760 (idx 3, tuned on det) | 608.417 (13.496) | 1.497 | 0.779 | 51.974 |
| bound M = 0 |  | 548.368 (13.121) | | | |
| bound M (in-sample mu) | mu = 23.9760 (idx 3) | 570.899 (11.593) | | | |
| bound M (parity-split mu) |  | 570.899 (11.593) | | | |

K = 2

| policy | tuned param | mean (se) | handoffs/day | reuses/day | V = none - policy |
|---|---|---|---|---|---|
| none | - | 660.391 (14.769) | 0.000 | 0.000 | 0.000 |
| fcfs | - | 576.828 (12.173) | 3.319 | 1.772 | 83.563 |
| price | 15.9840 (idx 2) | 569.834 (12.322) | 2.858 | 1.446 | 90.558 |
| rent | 15.9840 (idx 2) | 568.938 (12.406) | 2.809 | 1.433 | 91.454 |
| price_det_on_rand | 23.9760 (idx 3, tuned on det) | 570.684 (12.454) | 2.482 | 1.169 | 89.707 |
| rent_det_on_rand | 15.9840 (idx 2, tuned on det) | 568.938 (12.406) | 2.809 | 1.433 | 91.454 |
| bound M = 0 |  | 474.111 (11.649) | | | |
| bound M (in-sample mu) | mu = 15.9840 (idx 2) | 511.436 (10.208) | | | |
| bound M (parity-split mu) |  | 511.436 (10.208) | | | |

K = 4

| policy | tuned param | mean (se) | handoffs/day | reuses/day | V = none - policy |
|---|---|---|---|---|---|
| none | - | 660.391 (14.769) | 0.000 | 0.000 | 0.000 |
| fcfs | - | 515.874 (10.505) | 5.189 | 2.483 | 144.517 |
| price | 7.9920 (idx 1) | 512.707 (10.630) | 4.829 | 2.247 | 147.685 |
| rent | 7.9920 (idx 1) | 512.035 (10.699) | 4.767 | 2.222 | 148.356 |
| price_det_on_rand | 15.9840 (idx 2, tuned on det) | 511.678 (10.773) | 4.387 | 1.974 | 148.714 |
| rent_det_on_rand | 7.9920 (idx 1, tuned on det) | 512.035 (10.699) | 4.767 | 2.222 | 148.356 |
| bound M = 0 |  | 387.002 (9.392) | | | |
| bound M (in-sample mu) | mu = 7.9920 (idx 1) | 440.125 (8.302) | | | |
| bound M (parity-split mu) |  | 440.125 (8.302) | | | |

K = 20

| policy | tuned param | mean (se) | handoffs/day | reuses/day | V = none - policy |
|---|---|---|---|---|---|
| none | - | 660.391 (14.769) | 0.000 | 0.000 | 0.000 |
| fcfs | - | 429.041 (7.914) | 7.385 | 2.627 | 231.351 |
| price | 0.0000 (idx 0) | 429.041 (7.914) | 7.385 | 2.627 | 231.351 |
| rent | 0.0000 (idx 0) | 429.041 (7.914) | 7.385 | 2.627 | 231.351 |
| price_det_on_rand | 0.0000 (idx 0, tuned on det) | 429.041 (7.914) | 7.385 | 2.627 | 231.351 |
| rent_det_on_rand | 0.0000 (idx 0, tuned on det) | 429.041 (7.914) | 7.385 | 2.627 | 231.351 |
| bound M = 0 |  | 325.722 (7.339) | | | |
| bound M (in-sample mu) | mu = 0.0000 (idx 0) | 387.502 (6.683) | | | |
| bound M (parity-split mu) |  | 387.502 (6.683) | | | |

## Recourse value, ratios and paired differences

V(x) = mean(none) - mean(x). Ratios V(price)/V(fcfs) and V(rent)/V(fcfs); the standard error of the ratio is by the delta method on the paired daily values. The se of the paired gain (fcfs - policy) is also reported.

| variant | K | V(fcfs) | V(price)/V(fcfs) | V(rent)/V(fcfs) | paired se of (fcfs - price) | paired se of (fcfs - rent) | ratio se (price) | ratio se (rent) |
|---|---|---|---|---|---|---|---|---|
| oneshot | 1 | 17.810 | 1.397 | 1.339 | 0.746 | 0.678 | 0.058 | 0.052 |
| oneshot | 2 | 33.912 | 1.348 | 1.309 | 1.026 | 0.914 | 0.042 | 0.038 |
| oneshot | 4 | 65.243 | 1.244 | 1.207 | 1.239 | 1.168 | 0.025 | 0.023 |
| oneshot | 20 | 231.351 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| det | 1 | 43.328 | 1.160 | 1.165 | 0.897 | 0.999 | 0.025 | 0.028 |
| det | 2 | 80.937 | 1.073 | 1.086 | 1.152 | 1.073 | 0.016 | 0.015 |
| det | 4 | 139.331 | 1.027 | 1.027 | 1.068 | 0.917 | 0.008 | 0.007 |
| det | 20 | 231.351 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| rand | 1 | 45.269 | 1.138 | 1.148 | 0.972 | 1.084 | 0.025 | 0.028 |
| rand | 2 | 83.563 | 1.084 | 1.094 | 0.946 | 1.151 | 0.013 | 0.016 |
| rand | 4 | 144.517 | 1.022 | 1.027 | 0.784 | 0.993 | 0.006 | 0.007 |
| rand | 20 | 231.351 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Gap to the best bound

Best bound = larger of the M = 0 bound and the in-sample best martingale bound (mean over test days). Gap = (policy - best bound) / best bound, %. The parity-split bound is in the last column for FCFS and the best price policy.

| variant | K | best bound | bound source | none | fcfs | price | rent | price_det_on_rand | rent_det_on_rand | fcfs gap, honest bound % |
|---|---|---|---|---|---|---|---|---|---|---|
| oneshot | 1 | 615.527 | M(mu idx 6) | 7.29 | 4.40 | 3.25 | 3.41 | - | - | 4.40 |
| oneshot | 2 | 582.200 | M(mu idx 3) | 13.43 | 7.61 | 5.58 | 5.81 | - | - | 7.67 |
| oneshot | 4 | 531.001 | M(mu idx 3) | 24.37 | 12.08 | 9.08 | 9.53 | - | - | 12.08 |
| oneshot | 20 | 387.502 | M(mu idx 0) | 70.42 | 10.72 | 10.72 | 10.72 | - | - | 10.72 |
| det | 1 | 582.752 | M(mu idx 3) | 13.32 | 5.89 | 4.70 | 4.66 | - | - | 5.93 |
| det | 2 | 530.776 | M(mu idx 2) | 24.42 | 9.17 | 8.05 | 7.86 | - | - | 9.17 |
| det | 4 | 462.388 | M(mu idx 1) | 42.82 | 12.69 | 11.87 | 11.89 | - | - | 12.69 |
| det | 20 | 387.502 | M(mu idx 0) | 70.42 | 10.72 | 10.72 | 10.72 | - | - | 10.72 |
| rand | 1 | 570.899 | M(mu idx 3) | 15.68 | 7.75 | 6.66 | 6.57 | 6.66 | 6.57 | 7.75 |
| rand | 2 | 511.436 | M(mu idx 2) | 29.12 | 12.79 | 11.42 | 11.24 | 11.58 | 11.24 | 12.79 |
| rand | 4 | 440.125 | M(mu idx 1) | 50.05 | 17.21 | 16.49 | 16.34 | 16.26 | 16.34 | 17.21 |
| rand | 20 | 387.502 | M(mu idx 0) | 70.42 | 10.72 | 10.72 | 10.72 | 10.72 | 10.72 | 10.72 |

## Refusals and reuse

Share of days on which at least one handoff wanted by FCFS was refused for lack of a free vehicle; reuse share = reuses / handoffs.

| variant | K | FCFS days with a refusal | FCFS refusals/day | FCFS reuse share | price reuse share | rent reuse share |
|---|---|---|---|---|---|---|
| oneshot | 1 | 0.739 | 11.767 | 0.000 | 0.000 | 0.000 |
| oneshot | 2 | 0.670 | 10.393 | 0.000 | 0.000 | 0.000 |
| oneshot | 4 | 0.567 | 7.899 | 0.000 | 0.000 | 0.000 |
| oneshot | 20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| det | 1 | 0.711 | 10.159 | 0.550 | 0.482 | 0.505 |
| det | 2 | 0.626 | 7.787 | 0.516 | 0.449 | 0.487 |
| det | 4 | 0.503 | 4.336 | 0.460 | 0.427 | 0.446 |
| det | 20 | 0.000 | 0.000 | 0.316 | 0.316 | 0.316 |
| rand | 1 | 0.708 | 9.963 | 0.564 | 0.500 | 0.520 |
| rand | 2 | 0.612 | 7.473 | 0.534 | 0.506 | 0.510 |
| rand | 4 | 0.479 | 4.010 | 0.479 | 0.465 | 0.466 |
| rand | 20 | 0.000 | 0.000 | 0.356 | 0.356 | 0.356 |

## Cost of ignoring return-time randomness (random return variant)

Paired difference = policy tuned on deterministic return, run on random return, minus the policy tuned on random return (same days), with its se.

| K | price: det-tuned minus tuned, mean (se) | lam det / lam rand | rent: det-tuned minus tuned, mean (se) | rho det / rho rand |
|---|---|---|---|---|
| 1 | +0.000 (0.000) | 23.976 / 23.976 | +0.000 (0.000) | 23.976 / 23.976 |
| 2 | +0.851 (0.817) | 23.976 / 15.984 | +0.000 (0.000) | 15.984 / 15.984 |
| 4 | -1.029 (0.865) | 15.984 / 7.992 | +0.000 (0.000) | 7.992 / 7.992 |
| 20 | +0.000 (0.000) | 0.000 / 0.000 | +0.000 (0.000) | 0.000 / 0.000 |

## Pass rule (random return, K = 2)

- FCFS gap to the best bound (M(mu idx 2)): 12.79% (required >= 3.0%): met.
- V(fcfs) = 83.563; V(price) = 90.558; V(rent) = 91.454; max(V(price), V(rent)) / V(fcfs) = 1.094 (required >= 1.25): not met.
- **Result: FAIL.**

## Validity check

A bug is flagged if mean(policy - bound) < -3 se, bound = parity-split martingale bound (and M = 0 bound).

| variant | K | policy | mean(policy - honest) | se | flag | mean(policy - M0) | flag |
|---|---|---|---|---|---|---|---|
| oneshot | 1 | none | +44.864 | 3.965 | ok | +54.084 | ok |
| oneshot | 1 | fcfs | +27.055 | 3.591 | ok | +36.274 | ok |
| oneshot | 1 | price | +19.983 | 3.632 | ok | +29.202 | ok |
| oneshot | 1 | rent | +21.011 | 3.635 | ok | +30.231 | ok |
| oneshot | 2 | none | +78.519 | 4.269 | ok | +91.751 | ok |
| oneshot | 2 | fcfs | +44.607 | 3.503 | ok | +57.839 | ok |
| oneshot | 2 | price | +32.804 | 3.569 | ok | +46.036 | ok |
| oneshot | 2 | rent | +34.130 | 3.584 | ok | +47.362 | ok |
| oneshot | 4 | none | +129.390 | 5.013 | ok | +151.214 | ok |
| oneshot | 4 | fcfs | +64.147 | 3.489 | ok | +85.971 | ok |
| oneshot | 4 | price | +48.236 | 3.537 | ok | +70.059 | ok |
| oneshot | 4 | rent | +50.620 | 3.596 | ok | +72.443 | ok |
| oneshot | 20 | none | +272.889 | 8.525 | ok | +334.669 | ok |
| oneshot | 20 | fcfs | +41.538 | 2.462 | ok | +103.318 | ok |
| oneshot | 20 | price | +41.538 | 2.462 | ok | +103.318 | ok |
| oneshot | 20 | rent | +41.538 | 2.462 | ok | +103.318 | ok |
| det | 1 | none | +77.878 | 4.115 | ok | +94.537 | ok |
| det | 1 | fcfs | +34.550 | 3.255 | ok | +51.209 | ok |
| det | 1 | price | +27.630 | 3.329 | ok | +44.289 | ok |
| det | 1 | rent | +27.388 | 3.345 | ok | +44.047 | ok |
| det | 2 | none | +129.615 | 4.975 | ok | +160.537 | ok |
| det | 2 | fcfs | +48.679 | 3.172 | ok | +79.600 | ok |
| det | 2 | price | +42.737 | 3.328 | ok | +73.658 | ok |
| det | 2 | rent | +41.701 | 3.307 | ok | +72.622 | ok |
| det | 4 | none | +198.003 | 6.442 | ok | +243.621 | ok |
| det | 4 | fcfs | +58.672 | 3.063 | ok | +104.289 | ok |
| det | 4 | price | +54.889 | 3.235 | ok | +100.506 | ok |
| det | 4 | rent | +54.973 | 3.181 | ok | +100.590 | ok |
| det | 20 | none | +272.889 | 8.525 | ok | +334.669 | ok |
| det | 20 | fcfs | +41.538 | 2.462 | ok | +103.318 | ok |
| det | 20 | price | +41.538 | 2.462 | ok | +103.318 | ok |
| det | 20 | rent | +41.538 | 2.462 | ok | +103.318 | ok |
| rand | 1 | none | +89.492 | 4.393 | ok | +112.024 | ok |
| rand | 1 | fcfs | +44.223 | 3.423 | ok | +66.755 | ok |
| rand | 1 | price | +37.993 | 3.517 | ok | +60.525 | ok |
| rand | 1 | rent | +37.518 | 3.533 | ok | +60.050 | ok |
| rand | 2 | none | +148.956 | 5.424 | ok | +186.280 | ok |
| rand | 2 | fcfs | +65.392 | 3.398 | ok | +102.717 | ok |
| rand | 2 | price | +58.398 | 3.488 | ok | +95.722 | ok |
| rand | 2 | rent | +57.502 | 3.553 | ok | +94.826 | ok |
| rand | 4 | none | +220.266 | 7.056 | ok | +273.389 | ok |
| rand | 4 | fcfs | +75.749 | 3.334 | ok | +128.872 | ok |
| rand | 4 | price | +72.582 | 3.432 | ok | +125.704 | ok |
| rand | 4 | rent | +71.910 | 3.473 | ok | +125.033 | ok |
| rand | 20 | none | +272.889 | 8.525 | ok | +334.669 | ok |
| rand | 20 | fcfs | +41.538 | 2.462 | ok | +103.318 | ok |
| rand | 20 | price | +41.538 | 2.462 | ok | +103.318 | ok |
| rand | 20 | rent | +41.538 | 2.462 | ok | +103.318 | ok |

## Judgment calls and deviations

- Event order and martingale: the fleet record is recomputed on the offset event order (`dual_bound.prepare_obs` with the shifted clock); the martingale itself is `dual_bound.martingale`, unchanged. Busy durations are independent of demand, so the fleet-information martingale stays a martingale when vehicle returns are also observed.
- Rent surcharge normalisation: mean of base over all decision stages (k <= m-1) of all routes of the fleet. The surcharge is not billed: cost is H on handoffs, as in G-A1.
- 'Day length' for the base summary is Dbar (mean planned route duration); the latest finish is also reported.
- Return-time noise: one draw per (day, route, stage) for zeta and one per day for Zf, shared by the det and rand variants (pairing); the one-shot variant ignores them.
- Refusal: a handoff wanted by the rule with no free vehicle does not end the route; the route continues and may be offered later.
- The bound uses the in-sample martingale price as the brief asks; the parity-split choice is reported next to it because the in-sample maximum is optimistic.
- Price grid for rent = the same 21 values as for price (rho in [0, lam_max]); rent tuning reuses the same grid.
- Bound LP: variables with gain <= 0 are dropped; busy constraints are only written where they can bind (more active variables than K) and the constraint set is taken at the starts of active variables, which is exact because the busy count only increases at a start. When K is at least the number of routes with an active variable, the LP is exact and solved in closed form (constraints slack).

Runtime: 195.2 s.
