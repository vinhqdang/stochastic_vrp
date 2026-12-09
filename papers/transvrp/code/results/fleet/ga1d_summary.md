# G-A1d summary: coupled penalty bound (hard vehicle limit kept)

Design: `papers/transvrp/ALGORITHM_V3_STANDBY.md` section 11. Code: `papers/transvrp/code/transvrp/fleet/dual_bound.py` (`ab_terms`, `penalty_day`, `penalty_summary`, `main_d`). Same fleet, test days (seed 7, N = 2,000), N_INNER = 256 and fleet-information martingales M_r^mu as G-A1c.

Per day, a_r = min over voluntary stages of (H - M), b_r = Z_term - M_term, and bound(mu, K) = sum_r b_r - (sum of the K largest max(b_r - a_r, 0)). Valid for every mu and every martingale, so the maximum over mu is a valid lower bound on the K-vehicle optimum (up to simulation error). Price grid: 21-point indices 0..12 (mu = 0..95.9).

## Zero-martingale check (M = 0 equals clairvoyant top-K)

| K | this bound | ga1b clairvoyant | abs diff |
|---|---|---|---|
| 1 | 606.307584 | 606.3076 | 4.4e-07 |
| 2 | 568.640749 | 568.6407 | 1.6e-07 |
| 4 | 509.177835 | 509.1778 | 1.6e-07 |
| 20 | 325.722432 | 325.7224 | 3.5e-07 |

Day-level equality with the direct clairvoyant terms is checked in the tests.

## Bound(mu, K) on the grid (mean (se) over 2,000 days)

| mu index | mu | K=1 | K=2 | K=4 | K=20 |
|---|---|---|---|---|---|
| 0 | 0.00 | 610.7861 (12.7540) | 575.9435 (11.9579) | 523.2475 (10.6720) | 386.0371 (6.7137) |
| 1 | 7.99 | 612.9120 (12.6967) | 579.2885 (11.9397) | 527.4595 (10.7004) | 379.5301 (6.5275) |
| 2 | 15.98 | 614.2291 (12.6393) | 581.2540 (11.9120) | 529.7184 (10.7101) | 370.7224 (6.3260) |
| 3 | 23.98 | 614.9100 (12.5721) | 582.0262 (11.8645) | 530.2822 (10.6874) | 361.0764 (6.1171) |
| 4 | 31.97 | 614.9410 (12.5065) | 581.8844 (11.8087) | 529.4289 (10.6387) | 352.0254 (5.9252) |
| 5 | 39.96 | 615.0265 (12.4599) | 581.6731 (11.7637) | 528.4154 (10.5907) | 345.5787 (5.7827) |
| 6 | 47.95 | 615.1032 (12.4370) | 581.4889 (11.7396) | 527.6730 (10.5614) | 342.2163 (5.7086) |
| 7 | 55.94 | 614.9453 (12.4195) | 581.1024 (11.7199) | 526.8763 (10.5356) | 340.3768 (5.6687) |
| 8 | 63.94 | 614.8538 (12.4075) | 580.8409 (11.7050) | 526.3799 (10.5161) | 339.5781 (5.6487) |
| 9 | 71.93 | 614.8399 (12.4029) | 580.7473 (11.6988) | 526.1900 (10.5079) | 339.3321 (5.6427) |
| 10 | 79.92 | 614.8434 (12.3997) | 580.7111 (11.6949) | 526.1182 (10.5032) | 339.2440 (5.6396) |
| 11 | 87.91 | 614.8824 (12.3992) | 580.7452 (11.6942) | 526.1487 (10.5025) | 339.2734 (5.6393) |
| 12 | 95.90 | 614.8828 (12.3992) | 580.7456 (11.6942) | 526.1491 (10.5025) | 339.2737 (5.6392) |

## Selection and parity split

| K | in-sample max (mu idx) | mean (se) | mu chosen on even days | held-out on odd | mu chosen on odd days | held-out on even | honest (average) |
|---|---|---|---|---|---|---|---|
| 1 | 6 | 615.1032 (12.4370) | 6 | 606.2847 | 6 | 623.9216 | 615.1032 |
| 2 | 3 | 582.0262 (11.8645) | 3 | 573.4208 | 3 | 590.6316 | 582.0262 |
| 4 | 3 | 530.2822 (10.6874) | 3 | 522.1452 | 3 | 538.4192 | 530.2822 |
| 20 | 0 | 386.0371 (6.7137) | 0 | 379.4416 | 0 | 392.6325 | 386.0371 |

## Final table (K in 1, 2, 4, 20)

Policy means from ga1b_table.csv; honest bound = parity split (mu chosen on the other half of the days). Paired difference = policy - honest bound, day by day, over all 2,000 days, each day using the mu chosen on the other parity. Gap = (policy - honest)/honest.

| K | none | fcfs | static | resolve | clairvoyant | G-A1c dual M | new in-sample max | new honest (se) | gap fcfs % | gap static % | gap resolve % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 660.3914 | 644.9592 | 633.6743 | 631.7053 | 606.3076 | 578.4972 (12.7590) | 615.1032 (mu 6) | 615.1032 (12.4370) | 4.85 | 3.02 | 2.70 |
| 2 | 660.3914 | 625.8851 | 610.1535 | 608.4416 | 568.6407 | 523.0093 (12.1005) | 582.0262 (mu 3) | 582.0262 (11.8645) | 7.54 | 4.83 | 4.54 |
| 4 | 660.3914 | 584.5451 | 570.7567 | 571.5015 | 509.1778 | 438.5953 (10.7098) | 530.2822 (mu 3) | 530.2822 (10.6874) | 10.23 | 7.63 | 7.77 |
| 20 | 660.3914 | 429.0407 | 429.0407 | 429.0407 | 325.7224 | 386.0371 (6.7137) | 386.0371 (mu 0) | 386.0371 (6.7137) | 11.14 | 11.14 | 11.14 |

Paired differences (policy - honest bound) with se over days:

| K | fcfs | static | resolve |
|---|---|---|---|
| 1 | +29.8561 (3.7631) | +18.5711 (3.7368) | +16.6022 (3.7118) |
| 2 | +43.8589 (3.4842) | +28.1273 (3.4912) | +26.4154 (3.4304) |
| 4 | +54.2629 (3.4415) | +40.4745 (3.5180) | +41.2192 (3.3985) |
| 20 | +43.0036 (2.5528) | +43.0036 (2.5528) | +43.0036 (2.5528) |

## Validity check

A bug is flagged if a feasible policy's mean cost is below the honest bound by more than 3 paired standard errors (mean(policy - bound) < -3 se).

| K | policy | mean(policy - honest) | se | flag |
|---|---|---|---|---|
| 1 | fcfs | +29.8561 | 3.7631 | ok |
| 1 | static | +18.5711 | 3.7368 | ok |
| 1 | resolve | +16.6022 | 3.7118 | ok |
| 2 | fcfs | +43.8589 | 3.4842 | ok |
| 2 | static | +28.1273 | 3.4912 | ok |
| 2 | resolve | +26.4154 | 3.4304 | ok |
| 4 | fcfs | +54.2629 | 3.4415 | ok |
| 4 | static | +40.4745 | 3.5180 | ok |
| 4 | resolve | +41.2192 | 3.3985 | ok |
| 20 | fcfs | +43.0036 | 2.5528 | ok |
| 20 | static | +43.0036 | 2.5528 | ok |
| 20 | resolve | +43.0036 | 2.5528 | ok |

Runtime: 136.0 s.
