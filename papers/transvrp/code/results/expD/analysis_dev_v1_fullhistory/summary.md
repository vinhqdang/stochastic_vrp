# EXPERIMENT D analysis, split `dev`

Positive point = first arm cheaper (% of summed cost). CI95 from 10,000 instance-and-7-day-block bootstrap draws (seed 20261208). p = two-sided sign p; Holm over the 4 sources within each family.

## QD1: Boost-F3 vs BATON (margin 0.25)

| source | n inst (excl.) | point | CI95 | p raw | p Holm | class |
|---|---|---|---|---|---|---|
| hz | 20 (0) | 1.474 | [-0.020, 3.452] | 0.0526 | 0.2104 | inconclusive |
| cq | 20 (0) | -0.021 | [-1.709, 1.483] | 0.9560 | 1.0000 | inconclusive |
| sh | 20 (0) | 1.851 | [-0.045, 4.263] | 0.0542 | 0.2104 | inconclusive |
| divvy | 20 (0) | -0.007 | [-2.546, 1.954] | 0.9396 | 1.0000 | inconclusive |

## QD2: BATON vs THR (margin 0.7)

| source | n inst (excl.) | point | CI95 | p raw | p Holm | class |
|---|---|---|---|---|---|---|
| hz | 20 (0) | 1.011 | [-1.172, 3.677] | 0.2690 | 0.8070 | inconclusive |
| cq | 20 (0) | 0.393 | [-0.765, 1.281] | 0.5778 | 1.0000 | inconclusive |
| sh | 20 (0) | 4.255 | [2.060, 6.216] | 0.0000 | 0.0000 | gain |
| divvy | 20 (0) | 0.148 | [-1.035, 1.536] | 0.7602 | 1.0000 | inconclusive |

## Secondary (no Holm)

| kind | source | contrast / arm | value | CI95 | p raw |
|---|---|---|---|---|---|
| contrast | hz | boost_f0 vs baton | -0.635 | [-1.687, -0.073] | 0.0324 |
| contrast | hz | boost_f3 vs thr | 2.506 | [0.066, 5.624] | 0.0464 |
| gap_closed | hz | baton | -0.278 |  |  |
| gap_closed | hz | thr | -0.348 |  |  |
| gap_closed | hz | boost_f0 | -0.295 |  |  |
| gap_closed | hz | boost_f3 | -0.241 |  |  |
| contrast | cq | boost_f0 vs baton | 0.062 | [-0.570, 0.604] | 0.8814 |
| contrast | cq | boost_f3 vs thr | 0.380 | [-1.500, 1.872] | 0.6854 |
| gap_closed | cq | baton | 0.181 |  |  |
| gap_closed | cq | thr | 0.168 |  |  |
| gap_closed | cq | boost_f0 | 0.182 |  |  |
| gap_closed | cq | boost_f3 | 0.181 |  |  |
| contrast | sh | boost_f0 vs baton | -0.040 | [-0.794, 1.000] | 0.7950 |
| contrast | sh | boost_f3 vs thr | 6.029 | [3.524, 8.941] | 0.0002 |
| gap_closed | sh | baton | -0.010 |  |  |
| gap_closed | sh | thr | -0.129 |  |  |
| gap_closed | sh | boost_f0 | -0.009 |  |  |
| gap_closed | sh | boost_f3 | 0.040 |  |  |
| contrast | divvy | boost_f0 vs baton | 0.080 | [-0.543, 0.675] | 0.8108 |
| contrast | divvy | boost_f3 vs thr | 0.182 | [-1.907, 2.176] | 0.7736 |
| gap_closed | divvy | baton | 0.449 |  |  |
| gap_closed | divvy | thr | 0.453 |  |  |
| gap_closed | divvy | boost_f0 | 0.450 |  |  |
| gap_closed | divvy | boost_f3 | 0.464 |  |  |

## QD3: fitted copula correlation (mean over route-mappings)

| source | jobs | rho_d | rho_p | rho_pd |
|---|---|---|---|---|
| hz | 310 | 0.1601 | 0.1437 | 0.0396 |
| cq | 310 | 0.0725 | 0.0612 | -0.0055 |
| sh | 310 | 0.1518 | 0.1282 | -0.0375 |
| divvy | 310 | 0.5207 | 0.5316 | 0.5481 |

## Gates (section 6)

| gate | result |
|---|---|
| G1 pipeline | PASS |
| G2 generator | PASS |
| G3 sanity | FAIL |

## G1 pipeline

- finite costs: yes (non-finite values: 0)
- missing (job, arm) combinations: 0
- oracle-vs-arm comparisons (job means): 6200
- violations (oracle mean > arm mean + 1e-09): 0
- worst excess of oracle over an arm: 0.000e+00

## G2 generator (mean net load at the last stop, pooled over route-mappings)

| source | gen W_m | hist W_m | rel. diff | pass (<= 5%) | mean rho_d | mean rho_p | mean rho_pd |
|---|---|---|---|---|---|---|---|
| hz | 41633.4 | 41237.3 | 0.96% | PASS | 0.1601 | 0.1437 | 0.0396 |
| cq | 37945.7 | 37945.6 | 0.00% | PASS | 0.0725 | 0.0612 | -0.0055 |
| sh | 42394.3 | 42137.2 | 0.61% | PASS | 0.1518 | 0.1282 | -0.0375 |
| divvy | 41217.5 | 41237.3 | 0.05% | PASS | 0.5207 | 0.5316 | 0.5481 |

## G3 sanity (pooled total cost, baton_eq vs none)

| source | baton total | none total | pass |
|---|---|---|---|
| hz | 168604.1698 | 152672.6645 | FAIL |
| cq | 253363.5151 | 273665.3125 | PASS |
| sh | 142195.5006 | 141609.3327 | FAIL |
| divvy | 189034.1745 | 240130.9471 | PASS |

