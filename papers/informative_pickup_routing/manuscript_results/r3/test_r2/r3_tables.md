# R3 tables (SMOKE TEST on R2 cells: h20 family = R2 base/p75/p90/uncap, H=60)

File status (csv files present / with .done, of 12 expected per variant):

| variant | files | done | of |
|---|---|---|---|
| h20 | 12 | 0 | 12 |
| h20p75 | 12 | 12 | 12 |
| h20p90 | 12 | 12 | 12 |
| h20unc | 12 | 12 | 12 |
| b60 | 12 | 0 | 12 |
| b60p75 | 12 | 12 | 12 |
| b60p90 | 12 | 12 | 12 |
| b60unc | 12 | 12 | 12 |

## R3-a: H = 20 headline at p50 (all days; changed-cell gain distribution)

| city | base_cells | cert_share | skipped_share | unfinished_share | improvable_share_of_uncert | changed | changed_share_of_base | overflow_freq | share_small<0.1 | n_big>1 | big_win_share | big_loss_share | mean_win | mean_loss | median | trim10 | mean | mean_lo | mean_hi | top5_share | ratio_of_sums_% | ros_lo | ros_hi | fitted_regret_mean | share_gain_pos | realised_over_fitted | gain_per_base_cell | gpc_lo | gpc_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jilin | 2810 | 0.312 | 0.023 | 0.002 | 0.880 | 1700 | 0.605 | 0.409 | 0.522 | 677 | 0.532 | 0.468 | 28.365 | -32.178 | -0.020 | 0.083 | -0.014 | -1.478 | 1.467 | -183.108 | -0.017 | -1.886 | 1.833 | 2.396 | 0.309 | -0.006 | -0.008 | -0.888 | 0.879 |
| Yantai | 2886 | 0.170 | 0.228 | 0.015 | 0.689 | 1651 | 0.572 | 0.387 | 0.348 | 674 | 0.561 | 0.439 | 33.447 | -26.718 | -0.059 | 1.826 | 2.805 | 1.267 | 4.331 | 1.090 | 2.107 | 0.960 | 3.216 | 2.809 | 0.273 | 0.999 | 1.604 | 0.716 | 2.490 |
| Shanghai | 2730 | 0.172 | 0.182 | 0.202 | 0.648 | 1465 | 0.537 | 0.458 | 0.415 | 637 | 0.502 | 0.498 | 32.973 | -23.867 | -0.043 | 1.379 | 1.999 | 0.056 | 4.027 | 1.451 | 0.532 | 0.015 | 1.070 | 2.346 | 0.279 | 0.852 | 1.072 | 0.030 | 2.211 |
| Hangzhou | 2814 | 0.186 | 0.216 | 0.152 | 0.611 | 1400 | 0.498 | 0.444 | 0.420 | 570 | 0.558 | 0.442 | 32.554 | -28.723 | -0.038 | 1.518 | 2.187 | 0.104 | 4.334 | 1.329 | 0.734 | 0.036 | 1.455 | 2.144 | 0.290 | 1.020 | 1.088 | 0.054 | 2.154 |
| Chongqing | 2266 | 0.118 | 0.437 | 0.018 | 0.455 | 910 | 0.402 | 0.436 | 0.434 | 342 | 0.658 | 0.342 | 31.754 | -32.127 | -0.026 | 2.824 | 3.681 | 1.801 | 5.594 | 0.827 | 2.680 | 1.319 | 4.026 | 2.990 | 0.324 | 1.231 | 1.478 | 0.716 | 2.237 |
| Pooled | 13506 | 0.195 | 0.209 | 0.079 | 0.655 | 7126 | 0.528 | 0.426 | 0.428 | 2900 | 0.552 | 0.448 | 31.794 | -28.231 | -0.035 | 1.518 | 1.957 | 1.217 | 2.762 | 1.486 | 0.964 | 0.598 | 1.352 | 2.508 | 0.293 | 0.780 | 1.033 | 0.635 | 1.464 |

### paired H20 minus H60 at p50 on common cells (cost units per base cell; percentage points of prior cost)

| comparison | city | n_cells | diff_cost | lo | hi | p | diff_pct_points | pp_lo | pp_hi |
|---|---|---|---|---|---|---|---|---|---|
| H20 minus H60 (p50), common cells | Jilin | 2810 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| H20 minus H60 (p50), common cells | Yantai | 2886 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| H20 minus H60 (p50), common cells | Shanghai | 2730 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| H20 minus H60 (p50), common cells | Hangzhou | 2814 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| H20 minus H60 (p50), common cells | Chongqing | 2266 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| H20 minus H60 (p50), common cells | Pooled | 13506 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |

### gain per base cell of each horizon on those cells

| city | base_cells | gain_per_base_cell | lo | hi | ratio_of_sums_% | ros_lo | ros_hi | p_two_sided | mean_prior_cost | horizon |
|---|---|---|---|---|---|---|---|---|---|---|
| Jilin | 2810 | -0.008 | -0.888 | 0.879 | -0.012 | -1.304 | 1.263 | 0.975 | 69.418 | 60 |
| Yantai | 2886 | 1.604 | 0.716 | 2.490 | 1.043 | 0.463 | 1.602 | 0.001 | 153.826 | 60 |
| Shanghai | 2730 | 1.072 | 0.030 | 2.211 | 0.287 | 0.008 | 0.585 | 0.046 | 374.321 | 60 |
| Hangzhou | 2814 | 1.088 | 0.054 | 2.154 | 0.390 | 0.020 | 0.776 | 0.042 | 279.100 | 60 |
| Chongqing | 2266 | 1.478 | 0.716 | 2.237 | 0.756 | 0.366 | 1.151 | 0.001 | 195.588 | 60 |
| Pooled | 13506 | 1.033 | 0.635 | 1.464 | 0.483 | 0.296 | 0.683 | 0.001 | 213.941 | 60 |
| Jilin | 2810 | -0.008 | -0.888 | 0.879 | -0.012 | -1.304 | 1.263 | 0.975 | 69.418 | 20 |
| Yantai | 2886 | 1.604 | 0.716 | 2.490 | 1.043 | 0.463 | 1.602 | 0.001 | 153.826 | 20 |
| Shanghai | 2730 | 1.072 | 0.030 | 2.211 | 0.287 | 0.008 | 0.585 | 0.046 | 374.321 | 20 |
| Hangzhou | 2814 | 1.088 | 0.054 | 2.154 | 0.390 | 0.020 | 0.776 | 0.042 | 279.100 | 20 |
| Chongqing | 2266 | 1.478 | 0.716 | 2.237 | 0.756 | 0.366 | 1.151 | 0.001 | 195.588 | 20 |
| Pooled | 13506 | 1.033 | 0.635 | 1.464 | 0.483 | 0.296 | 0.683 | 0.001 | 213.941 | 20 |

## R3-b (H = 20): capacity family

Levels present: p50, p75, p90, uncap; missing: p30 (h20p30), p40 (h20p40).

Common cells across present levels: 6744 rows.


### per level (common cells)

| level | base_cells | overflow_freq | certified_share | skipped_share | unfinished_share | gain_per_base_cell | lo | hi | ratio_of_sums_% | ros_lo | ros_hi | mean_prior_cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p50 | 6730 | 0.426 | 0.190 | 0.210 | 0.079 | 0.771 | 0.196 | 1.336 | 0.361 | 0.095 | 0.615 | 213.463 |
| p75 | 6730 | 0.213 | 0.168 | 0.099 | 0.102 | 1.448 | 0.742 | 2.125 | 1.261 | 0.639 | 1.830 | 114.877 |
| p90 | 6730 | 0.088 | 0.392 | 0.001 | 0.073 | 0.161 | -0.218 | 0.576 | 0.285 | -0.397 | 0.990 | 56.269 |
| uncap | 6730 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 7.847 |

### adjacent-level paired contrasts (gain per base cell; cost units and % points of prior cost)

| contrast | city | n_cells | diff_cost | lo | hi | p | diff_pct_points | pp_lo | pp_hi |
|---|---|---|---|---|---|---|---|---|---|
| p75 minus p50 | Pooled | 6730 | 0.677 | -0.150 | 1.536 | 0.114 | 0.899 | 0.266 | 1.527 |
| p90 minus p75 | Pooled | 6730 | -1.288 | -2.041 | -0.486 | 0.003 | -0.975 | -1.847 | -0.098 |
| uncap minus p90 | Pooled | 6730 | -0.161 | -0.576 | 0.218 | 0.392 | -0.285 | -0.990 | 0.397 |

(per-city contrasts are in the CSV)


### common searched cells (not skipped at any level; 5290 cells)

| level | base_cells | overflow_freq | certified_share | skipped_share | unfinished_share | gain_per_base_cell | lo | hi | ratio_of_sums_% | ros_lo | ros_hi | mean_prior_cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p50 | 5290 | 0.425 | 0.241 | 0.000 | 0.097 | 0.996 | 0.257 | 1.720 | 0.575 | 0.152 | 0.972 | 173.181 |
| p75 | 5290 | 0.212 | 0.213 | 0.000 | 0.077 | 1.517 | 0.698 | 2.284 | 1.659 | 0.784 | 2.444 | 91.434 |
| p90 | 5290 | 0.088 | 0.471 | 0.000 | 0.024 | -0.062 | -0.491 | 0.378 | -0.136 | -1.078 | 0.833 | 45.311 |
| uncap | 5290 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 6.235 |

### per city and level (two-sided bootstrap p for gain != 0; Holm across the cities within a level)

| level | city | base_cells | gain_per_base_cell | lo | hi | ratio_of_sums_% | p_two_sided | holm_p |
|---|---|---|---|---|---|---|---|---|
| p50 | Jilin | 1398 | 0.379 | -0.737 | 1.462 | 0.536 | 0.491 | 1.000 |
| p50 | Yantai | 1434 | 2.000 | 1.020 | 3.051 | 1.331 | 0.001 | 0.005 |
| p50 | Shanghai | 1370 | 0.414 | -1.098 | 1.975 | 0.111 | 0.590 | 1.000 |
| p50 | Hangzhou | 1400 | -0.115 | -1.440 | 1.068 | -0.041 | 0.851 | 1.000 |
| p50 | Chongqing | 1128 | 1.230 | 0.140 | 2.350 | 0.626 | 0.030 | 0.120 |
| p75 | Jilin | 1398 | 1.672 | 0.402 | 2.959 | 4.590 | 0.007 | 0.035 |
| p75 | Yantai | 1434 | 1.494 | 0.020 | 3.012 | 1.750 | 0.050 | 0.150 |
| p75 | Shanghai | 1370 | 1.371 | -0.118 | 2.716 | 0.774 | 0.067 | 0.150 |
| p75 | Hangzhou | 1400 | 1.831 | 0.334 | 3.352 | 1.104 | 0.016 | 0.064 |
| p75 | Chongqing | 1128 | 0.732 | -1.195 | 2.699 | 0.661 | 0.446 | 0.446 |
| p90 | Jilin | 1398 | 0.793 | 0.014 | 1.675 | 4.271 | 0.045 | 0.225 |
| p90 | Yantai | 1434 | -0.341 | -0.951 | 0.324 | -0.791 | 0.314 | 1.000 |
| p90 | Shanghai | 1370 | -0.059 | -0.969 | 0.936 | -0.079 | 0.897 | 1.000 |
| p90 | Hangzhou | 1400 | 0.370 | -0.765 | 1.540 | 0.421 | 0.547 | 1.000 |
| p90 | Chongqing | 1128 | 0.021 | -1.145 | 1.178 | 0.037 | 0.935 | 1.000 |
| uncap | Jilin | 1398 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| uncap | Yantai | 1434 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| uncap | Shanghai | 1370 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| uncap | Hangzhou | 1400 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| uncap | Chongqing | 1128 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |

Level at which each city's gain per base cell peaks:

| city | level | gain_per_base_cell |
|---|---|---|
| Chongqing | p50 | 1.230 |
| Chongqing | p75 | 0.732 |
| Chongqing | p90 | 0.021 |
| Chongqing | uncap | 0.000 |
| Hangzhou | p50 | -0.115 |
| Hangzhou | p75 | 1.831 |
| Hangzhou | p90 | 0.370 |
| Hangzhou | uncap | 0.000 |
| Jilin | p50 | 0.379 |
| Jilin | p75 | 1.672 |
| Jilin | p90 | 0.793 |
| Jilin | uncap | 0.000 |
| Shanghai | p50 | 0.414 |
| Shanghai | p75 | 1.371 |
| Shanghai | p90 | -0.059 |
| Shanghai | uncap | 0.000 |
| Yantai | p50 | 2.000 |
| Yantai | p75 | 1.494 |
| Yantai | p90 | -0.341 |
| Yantai | uncap | 0.000 |

## R3-b (H = 60): capacity family

Levels present: p50, p75, p90, uncap; missing: p30 (p30), p40 (p40).

Common cells across present levels: 6744 rows.


### per level (common cells)

| level | base_cells | overflow_freq | certified_share | skipped_share | unfinished_share | gain_per_base_cell | lo | hi | ratio_of_sums_% | ros_lo | ros_hi | mean_prior_cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p50 | 6730 | 0.426 | 0.190 | 0.210 | 0.079 | 0.771 | 0.196 | 1.336 | 0.361 | 0.095 | 0.615 | 213.463 |
| p75 | 6730 | 0.213 | 0.168 | 0.099 | 0.102 | 1.448 | 0.742 | 2.125 | 1.261 | 0.639 | 1.830 | 114.877 |
| p90 | 6730 | 0.088 | 0.392 | 0.001 | 0.073 | 0.161 | -0.218 | 0.576 | 0.285 | -0.397 | 0.990 | 56.269 |
| uncap | 6730 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 7.847 |

### adjacent-level paired contrasts (gain per base cell; cost units and % points of prior cost)

| contrast | city | n_cells | diff_cost | lo | hi | p | diff_pct_points | pp_lo | pp_hi |
|---|---|---|---|---|---|---|---|---|---|
| p75 minus p50 | Pooled | 6730 | 0.677 | -0.150 | 1.536 | 0.114 | 0.899 | 0.266 | 1.527 |
| p90 minus p75 | Pooled | 6730 | -1.288 | -2.041 | -0.486 | 0.003 | -0.975 | -1.847 | -0.098 |
| uncap minus p90 | Pooled | 6730 | -0.161 | -0.576 | 0.218 | 0.392 | -0.285 | -0.990 | 0.397 |

(per-city contrasts are in the CSV)


### common searched cells (not skipped at any level; 5290 cells)

| level | base_cells | overflow_freq | certified_share | skipped_share | unfinished_share | gain_per_base_cell | lo | hi | ratio_of_sums_% | ros_lo | ros_hi | mean_prior_cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p50 | 5290 | 0.425 | 0.241 | 0.000 | 0.097 | 0.996 | 0.257 | 1.720 | 0.575 | 0.152 | 0.972 | 173.181 |
| p75 | 5290 | 0.212 | 0.213 | 0.000 | 0.077 | 1.517 | 0.698 | 2.284 | 1.659 | 0.784 | 2.444 | 91.434 |
| p90 | 5290 | 0.088 | 0.471 | 0.000 | 0.024 | -0.062 | -0.491 | 0.378 | -0.136 | -1.078 | 0.833 | 45.311 |
| uncap | 5290 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 6.235 |

### per city and level (two-sided bootstrap p for gain != 0; Holm across the cities within a level)

| level | city | base_cells | gain_per_base_cell | lo | hi | ratio_of_sums_% | p_two_sided | holm_p |
|---|---|---|---|---|---|---|---|---|
| p50 | Jilin | 1398 | 0.379 | -0.737 | 1.462 | 0.536 | 0.491 | 1.000 |
| p50 | Yantai | 1434 | 2.000 | 1.020 | 3.051 | 1.331 | 0.001 | 0.005 |
| p50 | Shanghai | 1370 | 0.414 | -1.098 | 1.975 | 0.111 | 0.590 | 1.000 |
| p50 | Hangzhou | 1400 | -0.115 | -1.440 | 1.068 | -0.041 | 0.851 | 1.000 |
| p50 | Chongqing | 1128 | 1.230 | 0.140 | 2.350 | 0.626 | 0.030 | 0.120 |
| p75 | Jilin | 1398 | 1.672 | 0.402 | 2.959 | 4.590 | 0.007 | 0.035 |
| p75 | Yantai | 1434 | 1.494 | 0.020 | 3.012 | 1.750 | 0.050 | 0.150 |
| p75 | Shanghai | 1370 | 1.371 | -0.118 | 2.716 | 0.774 | 0.067 | 0.150 |
| p75 | Hangzhou | 1400 | 1.831 | 0.334 | 3.352 | 1.104 | 0.016 | 0.064 |
| p75 | Chongqing | 1128 | 0.732 | -1.195 | 2.699 | 0.661 | 0.446 | 0.446 |
| p90 | Jilin | 1398 | 0.793 | 0.014 | 1.675 | 4.271 | 0.045 | 0.225 |
| p90 | Yantai | 1434 | -0.341 | -0.951 | 0.324 | -0.791 | 0.314 | 1.000 |
| p90 | Shanghai | 1370 | -0.059 | -0.969 | 0.936 | -0.079 | 0.897 | 1.000 |
| p90 | Hangzhou | 1400 | 0.370 | -0.765 | 1.540 | 0.421 | 0.547 | 1.000 |
| p90 | Chongqing | 1128 | 0.021 | -1.145 | 1.178 | 0.037 | 0.935 | 1.000 |
| uncap | Jilin | 1398 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| uncap | Yantai | 1434 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| uncap | Shanghai | 1370 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| uncap | Hangzhou | 1400 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| uncap | Chongqing | 1128 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |

Level at which each city's gain per base cell peaks:

| city | level | gain_per_base_cell |
|---|---|---|
| Chongqing | p50 | 1.230 |
| Chongqing | p75 | 0.732 |
| Chongqing | p90 | 0.021 |
| Chongqing | uncap | 0.000 |
| Hangzhou | p50 | -0.115 |
| Hangzhou | p75 | 1.831 |
| Hangzhou | p90 | 0.370 |
| Hangzhou | uncap | 0.000 |
| Jilin | p50 | 0.379 |
| Jilin | p75 | 1.672 |
| Jilin | p90 | 0.793 |
| Jilin | uncap | 0.000 |
| Shanghai | p50 | 0.414 |
| Shanghai | p75 | 1.371 |
| Shanghai | p90 | -0.059 |
| Shanghai | uncap | 0.000 |
| Yantai | p50 | 2.000 |
| Yantai | p75 | 1.494 |
| Yantai | p90 | -0.341 |
| Yantai | uncap | 0.000 |

## R3-c: no edd columns available in the headline cells (run with the R3 code)


## R2-d: out-of-sample decision rule (chronological split of snapshot days)

Snapshot days 08-01..10-31 (92 distinct dates); tuning = first 55 (08-01..09-24), test = remaining 37 (09-25..10-31).

tuning grid (gain per base cell of the tuning days, tau = quantile of fitted regret among changed tuning cells)

| scope | quantile | tau | tuning_gain_per_base_cell |
|---|---|---|---|
| pooled | 0 | 0.000 | 1.034 |
| pooled | 50 | 1.782 | 0.798 |
| pooled | 60 | 2.384 | 0.750 |
| pooled | 70 | 3.088 | 0.606 |
| pooled | 80 | 4.066 | 0.429 |
| pooled | 90 | 5.631 | 0.172 |
| Jilin | 0 | 0.000 | 0.084 |
| Jilin | 50 | 1.722 | 0.209 |
| Jilin | 60 | 2.204 | 0.070 |
| Jilin | 70 | 2.974 | 0.276 |
| Jilin | 80 | 4.171 | -0.011 |
| Jilin | 90 | 5.811 | -0.193 |
| Yantai | 0 | 0.000 | 1.543 |
| Yantai | 50 | 1.925 | 1.133 |
| Yantai | 60 | 2.625 | 1.034 |
| Yantai | 70 | 3.322 | 0.645 |
| Yantai | 80 | 4.243 | 0.567 |
| Yantai | 90 | 5.967 | 0.312 |
| Shanghai | 0 | 0.000 | 1.090 |
| Shanghai | 50 | 1.899 | 0.424 |
| Shanghai | 60 | 2.365 | 0.427 |
| Shanghai | 70 | 2.983 | 0.388 |
| Shanghai | 80 | 3.735 | 0.250 |
| Shanghai | 90 | 4.793 | 0.218 |
| Hangzhou | 0 | 0.000 | 0.909 |
| Hangzhou | 50 | 1.492 | 1.133 |
| Hangzhou | 60 | 2.142 | 1.075 |
| Hangzhou | 70 | 2.727 | 0.787 |
| Hangzhou | 80 | 3.446 | 0.554 |
| Hangzhou | 90 | 5.065 | 0.372 |
| Chongqing | 0 | 0.000 | 1.671 |
| Chongqing | 50 | 2.022 | 1.155 |
| Chongqing | 60 | 2.681 | 1.069 |
| Chongqing | 70 | 3.594 | 0.789 |
| Chongqing | 80 | 4.832 | 0.616 |
| Chongqing | 90 | 7.267 | 0.368 |

chosen pooled tau = 0.000 (quantile 0); per-city tau: Jilin 2.974 (q70), Yantai 0.000 (q0), Shanghai 0.000 (q0), Hangzhou 1.492 (q50), Chongqing 0.000 (q0)


### test days: rule versus always-change versus never-change (gain per base cell)

| scope | city | test_base_cells | tau | rule_per_cell | rule_lo | rule_hi | always_change_per_cell | always_change_lo | always_change_hi | never_per_cell | never_lo | never_hi | rule_minus_always | diff_lo | diff_hi | rule_changes | always_changes | rule_%ofprior | always_%ofprior |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pooled tau | Jilin | 1126 | 0.000 | -0.146 | -1.787 | 1.423 | -0.146 | -1.787 | 1.423 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 650 | 650 | -0.209 | -0.209 |
| pooled tau | Yantai | 1166 | 0.000 | 1.696 | 0.314 | 3.280 | 1.696 | 0.314 | 3.280 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 744 | 744 | 1.051 | 1.051 |
| pooled tau | Shanghai | 1072 | 0.000 | 1.046 | -0.944 | 3.156 | 1.046 | -0.944 | 3.156 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 633 | 633 | 0.296 | 0.296 |
| pooled tau | Hangzhou | 1114 | 0.000 | 1.362 | -0.746 | 3.584 | 1.362 | -0.746 | 3.584 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 668 | 668 | 0.507 | 0.507 |
| pooled tau | Chongqing | 942 | 0.000 | 1.208 | -0.014 | 2.462 | 1.208 | -0.014 | 2.462 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 429 | 429 | 0.602 | 0.602 |
| pooled tau | Pooled | 5420 | 0.000 | 1.031 | 0.270 | 1.795 | 1.031 | 0.270 | 1.795 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 3124 | 3124 | 0.493 | 0.493 |
| per-city tau | Jilin | 1126 | 2.974 | 0.128 | -1.068 | 1.200 | -0.146 | -1.787 | 1.423 | 0.000 | 0.000 | 0.000 | 0.275 | -0.891 | 1.511 | 196 | 650 | 0.184 | -0.209 |
| per-city tau | Yantai | 1166 | 0.000 | 1.696 | 0.314 | 3.280 | 1.696 | 0.314 | 3.280 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 744 | 744 | 1.051 | 1.051 |
| per-city tau | Shanghai | 1072 | 0.000 | 1.046 | -0.944 | 3.156 | 1.046 | -0.944 | 3.156 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 632 | 633 | 0.296 | 0.296 |
| per-city tau | Hangzhou | 1114 | 1.492 | 1.244 | -0.558 | 3.249 | 1.362 | -0.746 | 3.584 | 0.000 | 0.000 | 0.000 | -0.118 | -0.865 | 0.735 | 381 | 668 | 0.463 | 0.507 |
| per-city tau | Chongqing | 942 | 0.000 | 1.208 | -0.014 | 2.462 | 1.208 | -0.014 | 2.462 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 429 | 429 | 0.602 | 0.602 |
| per-city tau | Pooled | 5420 |  | 1.064 | 0.364 | 1.736 | 1.031 | 0.270 | 1.795 | 0.000 | 0.000 | 0.000 | 0.033 | -0.269 | 0.346 | 2382 | 3124 | 0.509 | 0.493 |

### realised-gain statistics of the changes the pooled-tau rule selects on the test days

| n | share_small<0.1 | n_big>1 | big_win_share | big_loss_share | mean_win | mean_loss | median | trim10 | mean | mean_lo | mean_hi | top5_share | ratio_of_sums_% | ros_lo | ros_hi | fitted_regret_mean | share_gain_pos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3158.000 | 0.424 | 1310.000 | 0.535 | 0.465 | 32.539 | -28.064 | -0.038 | 1.438 | 1.770 | 0.457 | 3.062 | 1.671 | 0.858 | 0.225 | 1.460 | 2.571 | 0.282 |

### aligned empirical joint law as certificate (change to the joint-law optimum iff joint regret > tau)

| quantile | tau | tuning_gain_per_base_cell |
|---|---|---|
| 0.000 | 0.000 | 1.250 |
| 50.000 | 2.246 | 1.158 |
| 60.000 | 2.956 | 1.012 |
| 70.000 | 3.744 | 0.927 |
| 80.000 | 4.921 | 0.656 |
| 90.000 | 6.702 | 0.382 |

chosen joint-law tau = 0.000 (quantile 0)



| days | city | base_cells | joint_certified_share | joint_exact_share | joint_always_per_cell | joint_always_lo | joint_always_hi | joint_tau_per_cell | joint_tau_lo | joint_tau_hi | product_always_per_cell | product_always_lo | product_always_hi | joint_minus_product | jp_lo | jp_hi | joint_changes | product_changes | joint_changed_loss_share | joint_changed_mean_gain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test days | Jilin | 1126 | 0.396 | 0.964 | -0.091 | -1.765 | 1.500 | -0.091 | -1.765 | 1.500 | -0.146 | -1.787 | 1.423 | 0.055 | -0.340 | 0.501 | 657 | 650 | 0.672 | -0.150 |
| test days | Yantai | 1166 | 0.195 | 0.743 | 1.390 | -0.604 | 3.408 | 1.390 | -0.604 | 3.408 | 1.696 | 0.314 | 3.280 | -0.306 | -1.655 | 1.046 | 936 | 744 | 0.708 | 1.726 |
| test days | Shanghai | 1072 | 0.191 | 0.626 | 0.886 | -1.478 | 3.179 | 0.886 | -1.478 | 3.179 | 1.046 | -0.944 | 3.156 | -0.160 | -1.159 | 0.869 | 863 | 633 | 0.716 | 1.096 |
| test days | Hangzhou | 1114 | 0.194 | 0.611 | 1.564 | -0.892 | 4.421 | 1.564 | -0.892 | 4.421 | 1.362 | -0.746 | 3.584 | 0.202 | -0.726 | 1.362 | 898 | 668 | 0.702 | 1.940 |
| test days | Chongqing | 942 | 0.160 | 0.515 | 2.412 | 0.409 | 4.402 | 2.412 | 0.409 | 4.402 | 1.208 | -0.014 | 2.462 | 1.204 | -0.527 | 2.938 | 786 | 429 | 0.679 | 2.872 |
| test days | Pooled | 5420 | 0.230 | 0.699 | 1.196 | 0.339 | 2.113 | 1.196 | 0.339 | 2.113 | 1.031 | 0.270 | 1.795 | 0.165 | -0.335 | 0.728 | 4140 | 3124 | 0.697 | 1.553 |
| all days | Jilin | 2810 | 0.373 | 0.947 | 0.107 | -0.816 | 1.032 | 0.107 | -0.816 | 1.032 | -0.008 | -0.888 | 0.879 | 0.115 | -0.175 | 0.398 | 1698 | 1637 | 0.656 | 0.170 |
| all days | Yantai | 2886 | 0.194 | 0.684 | 1.653 | 0.513 | 2.848 | 1.653 | 0.513 | 2.848 | 1.604 | 0.716 | 2.490 | 0.049 | -0.764 | 0.823 | 2320 | 1645 | 0.704 | 2.050 |
| all days | Shanghai | 2730 | 0.192 | 0.579 | 1.411 | 0.148 | 2.703 | 1.411 | 0.148 | 2.703 | 1.072 | 0.030 | 2.211 | 0.339 | -0.461 | 1.131 | 2203 | 1462 | 0.705 | 1.746 |
| all days | Hangzhou | 2814 | 0.209 | 0.547 | 0.880 | -0.730 | 2.553 | 0.880 | -0.730 | 2.553 | 1.088 | 0.054 | 2.154 | -0.208 | -1.190 | 0.856 | 2225 | 1400 | 0.695 | 1.113 |
| all days | Chongqing | 2266 | 0.161 | 0.477 | 2.291 | 0.959 | 3.580 | 2.291 | 0.959 | 3.580 | 1.478 | 0.716 | 2.237 | 0.813 | -0.303 | 1.870 | 1889 | 900 | 0.693 | 2.730 |
| all days | Pooled | 13506 | 0.228 | 0.654 | 1.229 | 0.712 | 1.758 | 1.229 | 0.712 | 1.758 | 1.033 | 0.635 | 1.464 | 0.196 | -0.168 | 0.590 | 10335 | 7044 | 0.692 | 1.592 |
