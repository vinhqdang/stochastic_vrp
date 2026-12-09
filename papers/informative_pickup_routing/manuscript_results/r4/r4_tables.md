# R4 tables (round-4 internal review N1-N7)

Inputs: manuscript_results/r3/e4 (only files with a .done marker). Day-cluster bootstrap 2000 resamples seed 0; gain per base cell with never-change = 0.


## R4-a (N1): H = 20 capacity family on all days (even + odd files)

Even-index days from the even-day variant files: 46; they coincide with positions 0,2,4,... of the sorted p50 date list: True.

Coverage per level (12 files per even/odd variant expected; only .done files count; p50 = h20 = all days):

| level | even_files_done | odd_files_done | days | days_even | days_odd | base_cells | cities_odd |
|---|---|---|---|---|---|---|---|
| p30 | 12 | 12 | 92 | 46 | 46 | 13506 | Chongqing,Hangzhou,Jilin,Shanghai,Yantai |
| p40 | 12 | 12 | 92 | 46 | 46 | 13506 | Chongqing,Hangzhou,Jilin,Shanghai,Yantai |
| p50 | 12 | 0 | 92 | 46 | 46 | 13506 | all (h20 covers all days) |
| p75 | 12 | 12 | 92 | 46 | 46 | 13506 | Chongqing,Hangzhou,Jilin,Shanghai,Yantai |
| p90 | 12 | 12 | 92 | 46 | 46 | 13506 | Chongqing,Hangzhou,Jilin,Shanghai,Yantai |
| uncap | 12 | 12 | 92 | 46 | 46 | 13506 | Chongqing,Hangzhou,Jilin,Shanghai,Yantai |

Levels present: p30, p40, p50, p75, p90, uncap; missing: none.


### p50 (h20) split by day parity: gain per base cell, each half with its own day-cluster CI (no pairing between halves)

| days | n_days | city | base_cells | gain_per_base_cell | lo | hi | ratio_of_sums_% | ros_lo | ros_hi | p_two_sided |
|---|---|---|---|---|---|---|---|---|---|---|
| even days | 46 | Jilin | 1398 | 0.347 | -1.067 | 1.771 | 0.641 | -1.932 | 3.298 | 0.661 |
| even days | 46 | Yantai | 1434 | 1.343 | 0.199 | 2.480 | 1.067 | 0.157 | 1.978 | 0.027 |
| even days | 46 | Shanghai | 1370 | 0.259 | -0.585 | 1.107 | 0.087 | -0.194 | 0.375 | 0.543 |
| even days | 46 | Hangzhou | 1400 | 0.044 | -0.990 | 1.094 | 0.021 | -0.473 | 0.501 | 0.929 |
| even days | 46 | Chongqing | 1128 | -0.841 | -2.140 | 0.458 | -0.535 | -1.352 | 0.299 | 0.192 |
| even days | 46 | Pooled | 6730 | 0.279 | -0.211 | 0.756 | 0.164 | -0.125 | 0.446 | 0.264 |
| odd days | 46 | Jilin | 1412 | 1.825 | 0.590 | 3.131 | 3.342 | 1.128 | 5.485 | 0.003 |
| odd days | 46 | Yantai | 1452 | 2.505 | 1.450 | 3.557 | 1.869 | 1.082 | 2.696 | 0.001 |
| odd days | 46 | Shanghai | 1360 | 0.624 | -0.342 | 1.612 | 0.211 | -0.114 | 0.546 | 0.202 |
| odd days | 46 | Hangzhou | 1414 | 0.925 | -0.466 | 2.439 | 0.448 | -0.226 | 1.174 | 0.212 |
| odd days | 46 | Chongqing | 1138 | -0.183 | -1.323 | 0.959 | -0.115 | -0.838 | 0.609 | 0.769 |
| odd days | 46 | Pooled | 6776 | 1.204 | 0.767 | 1.665 | 0.712 | 0.445 | 0.995 | 0.001 |
| all days | 92 | Jilin | 2810 | 1.090 | 0.116 | 2.120 | 2.003 | 0.219 | 3.871 | 0.026 |
| all days | 92 | Yantai | 2886 | 1.927 | 1.114 | 2.732 | 1.484 | 0.870 | 2.097 | 0.001 |
| all days | 92 | Shanghai | 2730 | 0.441 | -0.200 | 1.110 | 0.148 | -0.068 | 0.376 | 0.165 |
| all days | 92 | Hangzhou | 2814 | 0.487 | -0.421 | 1.425 | 0.230 | -0.203 | 0.672 | 0.290 |
| all days | 92 | Chongqing | 2266 | -0.511 | -1.325 | 0.360 | -0.323 | -0.841 | 0.226 | 0.243 |
| all days | 92 | Pooled | 13506 | 0.743 | 0.413 | 1.112 | 0.438 | 0.242 | 0.662 | 0.001 |

Pooled even minus odd (independent bootstraps of the two halves): -0.925 [-1.611, -0.296] (even 0.279, odd 1.204); two-sided bootstrap p = 0.009.


Common cells across present levels: 13524 rows; days 92.


### per level, common cells (gain per base cell, pooled)

| level | base_cells | overflow_freq | certified_share | skipped_share | unfinished_share | gain_per_base_cell | lo | hi | ratio_of_sums_% | ros_lo | ros_hi | mean_prior_cost | days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p30 | 13506 | 0.444 | 0.198 | 0.295 | 0.055 | 0.798 | 0.470 | 1.152 | 0.393 | 0.233 | 0.568 | 203.332 | 92 |
| p40 | 13506 | 0.412 | 0.188 | 0.290 | 0.057 | 0.720 | 0.391 | 1.076 | 0.378 | 0.204 | 0.569 | 190.286 | 92 |
| p50 | 13506 | 0.358 | 0.167 | 0.280 | 0.057 | 0.743 | 0.413 | 1.112 | 0.438 | 0.242 | 0.662 | 169.773 | 92 |
| p75 | 13506 | 0.181 | 0.156 | 0.173 | 0.079 | 0.976 | 0.562 | 1.398 | 1.029 | 0.591 | 1.461 | 94.872 | 92 |
| p90 | 13506 | 0.077 | 0.289 | 0.017 | 0.116 | 0.426 | 0.086 | 0.746 | 0.855 | 0.170 | 1.471 | 49.761 | 92 |
| uncap | 13506 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 7.825 | 92 |

### adjacent-level paired contrasts, pooled (5 adjacent contrasts; unadjusted p and Holm across them)

| contrast | city | n_cells | diff_cost | lo | hi | p_unadj | diff_pct_points | pp_lo | pp_hi | holm_p_across_adjacent |
|---|---|---|---|---|---|---|---|---|---|---|
| p40 minus p30 | Pooled | 13506 | -0.078 | -0.232 | 0.081 | 0.357 | -0.014 | -0.096 | 0.068 | 1.000 |
| p50 minus p40 | Pooled | 13506 | 0.024 | -0.207 | 0.261 | 0.806 | 0.060 | -0.075 | 0.198 | 1.000 |
| p75 minus p50 | Pooled | 13506 | 0.233 | -0.257 | 0.729 | 0.358 | 0.591 | 0.148 | 1.025 | 1.000 |
| p90 minus p75 | Pooled | 13506 | -0.551 | -0.972 | -0.140 | 0.015 | -0.174 | -0.823 | 0.462 | 0.075 |
| uncap minus p90 | Pooled | 13506 | -0.426 | -0.746 | -0.086 | 0.016 | -0.855 | -1.471 | -0.170 | 0.075 |

### common searched cells (not skipped at any present level; 9483 cells)

| level | base_cells | overflow_freq | certified_share | skipped_share | unfinished_share | gain_per_base_cell | lo | hi | ratio_of_sums_% | ros_lo | ros_hi | mean_prior_cost | days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p30 | 9483 | 0.448 | 0.282 | 0.000 | 0.076 | 1.116 | 0.649 | 1.621 | 0.814 | 0.479 | 1.182 | 137.112 | 92 |
| p40 | 9483 | 0.415 | 0.268 | 0.000 | 0.076 | 0.977 | 0.525 | 1.474 | 0.764 | 0.410 | 1.154 | 127.837 | 92 |
| p50 | 9483 | 0.358 | 0.238 | 0.000 | 0.070 | 0.965 | 0.503 | 1.483 | 0.856 | 0.440 | 1.305 | 112.789 | 92 |
| p75 | 9483 | 0.179 | 0.220 | 0.000 | 0.044 | 1.059 | 0.579 | 1.526 | 1.657 | 0.888 | 2.368 | 63.891 | 92 |
| p90 | 9483 | 0.075 | 0.388 | 0.000 | 0.023 | 0.420 | 0.100 | 0.717 | 1.237 | 0.297 | 2.068 | 33.957 | 92 |
| uncap | 9483 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 5.666 | 92 |

### per city x level (two-sided bootstrap p for gain != 0; Holm across the cities within a level)

| level | city | base_cells | gain_per_base_cell | lo | hi | ratio_of_sums_% | p_two_sided | holm_p |
|---|---|---|---|---|---|---|---|---|
| p30 | Jilin | 2810 | 1.180 | 0.197 | 2.218 | 1.908 | 0.021 | 0.084 |
| p30 | Yantai | 2886 | 2.073 | 1.237 | 2.869 | 1.313 | 0.001 | 0.005 |
| p30 | Shanghai | 2730 | 0.249 | -0.334 | 0.840 | 0.082 | 0.396 | 0.900 |
| p30 | Hangzhou | 2814 | 0.415 | -0.338 | 1.128 | 0.139 | 0.300 | 0.900 |
| p30 | Chongqing | 2266 | -0.162 | -0.894 | 0.580 | -0.082 | 0.693 | 0.900 |
| p40 | Jilin | 2810 | 1.186 | 0.153 | 2.252 | 2.016 | 0.024 | 0.096 |
| p40 | Yantai | 2886 | 2.044 | 1.197 | 2.834 | 1.365 | 0.001 | 0.005 |
| p40 | Shanghai | 2730 | 0.143 | -0.450 | 0.754 | 0.047 | 0.609 | 1.000 |
| p40 | Hangzhou | 2814 | 0.286 | -0.524 | 1.076 | 0.109 | 0.457 | 1.000 |
| p40 | Chongqing | 2266 | -0.310 | -1.032 | 0.417 | -0.172 | 0.420 | 1.000 |
| p50 | Jilin | 2810 | 1.090 | 0.116 | 2.120 | 2.003 | 0.026 | 0.104 |
| p50 | Yantai | 2886 | 1.927 | 1.114 | 2.732 | 1.484 | 0.001 | 0.005 |
| p50 | Shanghai | 2730 | 0.441 | -0.200 | 1.110 | 0.148 | 0.165 | 0.495 |
| p50 | Hangzhou | 2814 | 0.487 | -0.421 | 1.425 | 0.230 | 0.290 | 0.495 |
| p50 | Chongqing | 2266 | -0.511 | -1.325 | 0.360 | -0.323 | 0.243 | 0.495 |
| p75 | Jilin | 2810 | 1.186 | 0.448 | 2.002 | 3.837 | 0.001 | 0.005 |
| p75 | Yantai | 2886 | 1.175 | 0.318 | 2.024 | 1.729 | 0.003 | 0.012 |
| p75 | Shanghai | 2730 | 0.832 | 0.042 | 1.703 | 0.513 | 0.039 | 0.078 |
| p75 | Hangzhou | 2814 | 1.166 | 0.288 | 2.049 | 0.903 | 0.014 | 0.042 |
| p75 | Chongqing | 2266 | 0.401 | -0.660 | 1.455 | 0.472 | 0.485 | 0.485 |
| p90 | Jilin | 2810 | 0.207 | -0.392 | 0.751 | 1.333 | 0.495 | 0.846 |
| p90 | Yantai | 2886 | 0.313 | -0.255 | 0.853 | 0.850 | 0.286 | 0.846 |
| p90 | Shanghai | 2730 | 0.417 | -0.374 | 1.259 | 0.531 | 0.282 | 0.846 |
| p90 | Hangzhou | 2814 | 0.594 | -0.118 | 1.323 | 0.838 | 0.114 | 0.570 |
| p90 | Chongqing | 2266 | 0.641 | -0.236 | 1.567 | 1.340 | 0.159 | 0.636 |
| uncap | Jilin | 2810 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| uncap | Yantai | 2886 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| uncap | Shanghai | 2730 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| uncap | Hangzhou | 2814 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| uncap | Chongqing | 2266 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |

## R4-b (N4): concentration of the H = 20 p50 headline (all days)

Changed cells (changed_mask): distribution of realised gain; shares of the net gain carried by the top / bottom x% of changed cells (bottom shares are the (negative) share of net gain carried by the x% most negative cells; shares exceed 1 when the rest nets to a loss):

| city | changed_cells | median | share_positive | share_negative | net_gain | top1%_share | top5%_share | top10%_share | bottom1%_share | bottom5%_share | bottom10%_share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Jilin | 1918 | -0.029 | 0.255 | 0.709 | 3061.816 | 0.501 | 1.575 | 2.780 | 0.340 | 1.356 | 2.271 |
| Yantai | 1736 | -0.051 | 0.302 | 0.694 | 5562.445 | 0.206 | 0.847 | 1.514 | 0.190 | 0.768 | 1.168 |
| Shanghai | 864 | -0.039 | 0.266 | 0.734 | 1203.540 | 0.476 | 1.869 | 3.269 | 0.438 | 1.755 | 2.618 |
| Hangzhou | 1357 | -0.052 | 0.238 | 0.759 | 1370.076 | 0.691 | 2.739 | 4.917 | 0.629 | 2.651 | 4.040 |
| Chongqing | 924 | -0.042 | 0.231 | 0.755 | -1157.447 | -0.492 | -2.140 | -3.430 | -0.604 | -2.254 | -3.901 |
| Pooled | 6799 | -0.039 | 0.262 | 0.724 | 10040.430 | 0.460 | 1.852 | 3.185 | 0.402 | 1.686 | 2.707 |

### winsorised and trimmed gain per base cell (pooled first; winsorising thresholds from the full sample of per-cell gains, zeros for unchanged base cells included; day-cluster bootstrap CI)

| city | variant | cells | gain_per_base_cell | lo | hi | ratio_of_sums_% | ros_lo | ros_hi |
|---|---|---|---|---|---|---|---|---|
| Pooled | full | 13506 | 0.743 | 0.413 | 1.112 | 0.438 | 0.242 | 0.662 |
| Pooled | winsorised 1/99 pct | 13506 | 0.701 | 0.389 | 1.049 | 0.413 | 0.228 | 0.618 |
| Pooled | winsorised 5/95 pct | 13506 | 1.652 | 1.441 | 1.896 | 0.973 | 0.848 | 1.118 |
| Pooled | drop 10 largest gains | 13496 | 0.671 | 0.359 | 1.028 | 0.395 | 0.210 | 0.603 |
| Pooled | drop 10 smallest gains (symmetry check) | 13496 | 0.810 | 0.479 | 1.183 | 0.477 | 0.279 | 0.700 |
| Pooled | drop 10 largest and 10 smallest | 13486 | 0.738 | 0.417 | 1.096 | 0.435 | 0.244 | 0.644 |
| Pooled | drop 50 largest gains | 13456 | 0.473 | 0.168 | 0.802 | 0.279 | 0.099 | 0.473 |
| Pooled | drop 50 smallest gains (symmetry check) | 13456 | 0.977 | 0.644 | 1.335 | 0.575 | 0.374 | 0.788 |
| Pooled | drop 50 largest and 50 smallest | 13406 | 0.706 | 0.397 | 1.033 | 0.416 | 0.235 | 0.610 |
| Pooled | drop 100 largest gains | 13406 | 0.280 | -0.026 | 0.594 | 0.165 | -0.015 | 0.352 |
| Pooled | drop 100 smallest gains (symmetry check) | 13406 | 1.174 | 0.853 | 1.531 | 0.690 | 0.499 | 0.901 |
| Pooled | drop 100 largest and 100 smallest | 13306 | 0.710 | 0.416 | 1.018 | 0.419 | 0.243 | 0.599 |

(per-city rows are in r4b_trimmed.csv)


## R4-c (N3): city comparison on searched cells and informativeness

Gain per base cell on non-skipped base cells (certified or searched; unchanged = 0; denominator = non-skipped base cells), Holm across the five cities:

| city | base_cells | gain_per_base_cell | lo | hi | ratio_of_sums_% | ros_lo | ros_hi | p_two_sided | mean_prior_cost | holm_p_across_cities |
|---|---|---|---|---|---|---|---|---|---|---|
| Jilin | 2767 | 1.107 | 0.117 | 2.153 | 2.091 | 0.229 | 4.017 | 0.026 | 52.930 | 0.104 |
| Yantai | 2260 | 2.461 | 1.431 | 3.465 | 2.477 | 1.458 | 3.480 | 0.001 | 99.347 | 0.005 |
| Shanghai | 1350 | 0.892 | -0.400 | 2.266 | 0.470 | -0.214 | 1.197 | 0.165 | 189.573 | 0.495 |
| Hangzhou | 2087 | 0.656 | -0.571 | 1.902 | 0.353 | -0.310 | 1.018 | 0.290 | 185.965 | 0.495 |
| Chongqing | 1254 | -0.923 | -2.396 | 0.658 | -1.024 | -2.691 | 0.737 | 0.243 | 90.103 | 0.495 |
| Pooled | 9718 | 1.033 | 0.568 | 1.544 | 0.890 | 0.487 | 1.335 | 0.001 | 116.074 |  |

### per-city skip share and informativeness measures (searched = exact search attempted; changed = changed_mask)

| city | base_cells | skip_share | certified_share | searched_share | plan_change_share_of_base | plan_change_share_of_searched | mean_fitted_regret_changed | mean_fitted_regret_searched | realised_over_fitted_changed | mean_realised_gain_changed | gain_per_base_cell_all | gain_per_base_cell_nonskipped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jilin | 2810 | 0.015 | 0.255 | 0.730 | 0.683 | 0.935 | 2.586 | 2.418 | 0.617 | 1.596 | 1.090 | 1.107 |
| Yantai | 2886 | 0.217 | 0.153 | 0.630 | 0.602 | 0.954 | 3.356 | 3.202 | 0.955 | 3.204 | 1.927 | 2.461 |
| Shanghai | 2730 | 0.505 | 0.142 | 0.352 | 0.316 | 0.898 | 2.370 | 2.129 | 0.588 | 1.393 | 0.441 | 0.892 |
| Hangzhou | 2814 | 0.258 | 0.168 | 0.574 | 0.482 | 0.840 | 2.274 | 1.910 | 0.444 | 1.010 | 0.487 | 0.656 |
| Chongqing | 2266 | 0.447 | 0.108 | 0.446 | 0.408 | 0.915 | 3.171 | 2.901 | -0.395 | -1.253 | -0.511 | -0.923 |
| Pooled | 13506 | 0.280 | 0.167 | 0.552 | 0.503 | 0.912 | 2.772 | 2.528 | 0.533 | 1.477 | 0.743 | 1.033 |

### Spearman rank correlation across the cities (descriptive; n = 5, rho can only take multiples of 0.1)

| gain_measure | measure | spearman_rho | n_cities |
|---|---|---|---|
| gain_per_base_cell_all | skip_share | -0.800 | 5 |
| gain_per_base_cell_all | mean_fitted_regret_changed | 0.300 | 5 |
| gain_per_base_cell_all | mean_fitted_regret_searched | 0.300 | 5 |
| gain_per_base_cell_all | realised_over_fitted_changed | 0.900 | 5 |
| gain_per_base_cell_all | plan_change_share_of_base | 0.800 | 5 |
| gain_per_base_cell_all | plan_change_share_of_searched | 0.600 | 5 |
| gain_per_base_cell_nonskipped | skip_share | -0.600 | 5 |
| gain_per_base_cell_nonskipped | mean_fitted_regret_changed | 0.400 | 5 |
| gain_per_base_cell_nonskipped | mean_fitted_regret_searched | 0.400 | 5 |
| gain_per_base_cell_nonskipped | realised_over_fitted_changed | 1.000 | 5 |
| gain_per_base_cell_nonskipped | plan_change_share_of_base | 0.600 | 5 |
| gain_per_base_cell_nonskipped | plan_change_share_of_searched | 0.700 | 5 |

## R4-d (N6): recorded-order comparator

Share of multi-option routes whose recorded first pickup is not in the menu (rec_missing; run_r2_snapshots.py: rec_known = multi-option routes with a recorded first pickup in the menu, rec_missing = the rest; a missing route is filled with the prior-mean choice in the comparator):

| city | base_cells | multi_option_routes | recorded_first_pickup_in_menu | recorded_missing | route_share_missing | cells_with_any_missing_share | cells_all_known | cells_all_known_share | rec_differs_share_all | rec_differs_share_strict |
|---|---|---|---|---|---|---|---|---|---|---|
| Jilin | 2810 | 9680 | 7998 | 1682 | 0.174 | 0.456 | 1528 | 0.544 | 0.778 | 0.835 |
| Yantai | 2886 | 21092 | 16686 | 4406 | 0.209 | 0.722 | 802 | 0.278 | 0.887 | 0.857 |
| Shanghai | 2730 | 27178 | 21498 | 5680 | 0.209 | 0.801 | 544 | 0.199 | 0.908 | 0.798 |
| Hangzhou | 2814 | 27638 | 21454 | 6184 | 0.224 | 0.819 | 510 | 0.181 | 0.882 | 0.729 |
| Chongqing | 2266 | 19138 | 15810 | 3328 | 0.174 | 0.695 | 692 | 0.305 | 0.930 | 0.903 |
| Pooled | 13506 | 104726 | 83446 | 21280 | 0.203 | 0.698 | 4076 | 0.302 | 0.875 | 0.833 |

### decomposition (saving per base cell of moving from the first plan to the second; steps compose), pooled

| subset | city | step | base_cells | saving_per_base_cell | lo | hi | %_of_prior_cost | pct_lo | pct_hi | p_two_sided |
|---|---|---|---|---|---|---|---|---|---|---|
| filled (all base cells) | Pooled | recorded -> prior | 13506 | 0.544 | 0.009 | 1.053 | 0.321 | 0.006 | 0.627 | 0.049 |
| filled (all base cells) | Pooled | prior -> searched | 13506 | 0.743 | 0.413 | 1.112 | 0.438 | 0.242 | 0.662 | 0.001 |
| filled (all base cells) | Pooled | recorded -> searched | 13506 | 1.288 | 0.718 | 1.876 | 0.758 | 0.422 | 1.110 | 0.001 |
| filled (all base cells) | Pooled | EDD -> prior | 13506 | 0.408 | -0.113 | 0.907 | 0.240 | -0.067 | 0.538 | 0.135 |
| filled (all base cells) | Pooled | EDD -> searched | 13506 | 1.152 | 0.592 | 1.743 | 0.678 | 0.348 | 1.035 | 0.001 |
| strict (recorded fully known) | Pooled | recorded -> prior | 4076 | 1.194 | 0.271 | 2.057 | 1.552 | 0.339 | 2.678 | 0.010 |
| strict (recorded fully known) | Pooled | prior -> searched | 4076 | 0.931 | 0.224 | 1.630 | 1.211 | 0.290 | 2.118 | 0.014 |
| strict (recorded fully known) | Pooled | recorded -> searched | 4076 | 2.125 | 1.337 | 2.856 | 2.763 | 1.709 | 3.766 | 0.001 |
| strict (recorded fully known) | Pooled | EDD -> prior | 4076 | 0.618 | -0.205 | 1.402 | 0.803 | -0.271 | 1.868 | 0.148 |
| strict (recorded fully known) | Pooled | EDD -> searched | 4076 | 1.549 | 0.831 | 2.215 | 2.014 | 1.054 | 2.938 | 0.001 |

(per-city rows in r4d_decomposition.csv; the strict subset keeps only base cells whose multi-option routes all have a recorded first pickup in the menu, so no route is filled with the prior choice)


## R4-e (N7): certificate validation at H = 20, p50

Tolerance TOL = 1e-09 (r1_lib.TOL, as in the H = 60 count 'certified and joint regret > TOL': 19 of 2,628, 16 of 2,609 on exact cells). Cells: base cells with a joint-law regret (cells with standbys).

| city | base_cells_with_joint | certified | certified_share | contradicted(joint_regret>TOL) | share_of_certified | certified_with_joint_exact | contradicted_among_exact | share_among_exact | share_contradicted_with_joint_exact | mean_joint_regret_contradicted | max_joint_regret_contradicted | mean_joint_regret_all_certified |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jilin | 2810 | 716 | 0.25480 | 5 | 0.00698 | 716 | 5 | 0.00698 | 1.00000 | 0.15904 | 0.34044 | 0.00111 |
| Yantai | 2886 | 441 | 0.15281 | 6 | 0.01361 | 441 | 6 | 0.01361 | 1.00000 | 0.16956 | 0.55622 | 0.00231 |
| Shanghai | 2730 | 388 | 0.14212 | 0 | 0.00000 | 388 | 0 | 0.00000 |  |  |  | 0.00000 |
| Hangzhou | 2814 | 472 | 0.16773 | 3 | 0.00636 | 467 | 3 | 0.00642 | 1.00000 | 0.01888 | 0.02756 | 0.00012 |
| Chongqing | 2266 | 244 | 0.10768 | 4 | 0.01639 | 242 | 3 | 0.01240 | 0.75000 | 0.18927 | 0.37835 | 0.00310 |
| Pooled | 13506 | 2261 | 0.16741 | 18 | 0.00796 | 2254 | 17 | 0.00754 | 0.94444 | 0.14591 | 0.55622 | 0.00116 |

For context: uncertified base cells with zero joint regret: 383 of 11245.

