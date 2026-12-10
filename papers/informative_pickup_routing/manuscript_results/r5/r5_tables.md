# R5 tables (round-5 internal review M1, M2, M5, M6, S1)

Inputs: manuscript_results/r3/e4 (only files with a .done marker; H = 20). Bootstrap: 10,000 resamples of the 92 days (day-cluster) or of blocks of consecutive days (wk7/wk14 = non-overlapping 7/14-day blocks, mov7/mov14 = overlapping moving blocks), seed 0; statistic = ratio of sums; gain per base cell with never-change = 0. Levels present: p30, p40, p50, p75, p90, uncap; common cells 13506; days 92.


## R5-a (M2): day-level analysis of the H = 20 p50 headline

92 snapshot days, 08-01 to 10-31; consecutive calendar days: True (so blocks of 7 / 14 are calendar weeks / fortnights). The source omits the year, so true weekdays are unknown (run_lade_replay.YEAR is a placeholder); 'phase' below is (day index mod 7), i.e. a day-of-week proxy relative to 08-01.

### distribution of the daily gain per base cell (pooled over cities, one value per day; and per city-day)

| series | n | mean | sd | q0 | q5 | q10 | q25 | q50 | q75 | q90 | q95 | q100 | share_negative | n_negative |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pooled day | 92 | 0.736 | 1.719 | -4.345 | -1.817 | -1.434 | -0.432 | 0.836 | 1.873 | 2.826 | 3.212 | 4.653 | 0.337 | 31 |
| Jilin city-day | 92 | 1.115 | 4.880 | -10.490 | -6.639 | -4.876 | -1.754 | 0.760 | 3.756 | 6.896 | 10.041 | 15.034 | 0.435 | 40 |
| Yantai city-day | 92 | 1.893 | 3.991 | -11.238 | -5.299 | -2.609 | -0.001 | 2.175 | 3.758 | 5.575 | 7.921 | 13.700 | 0.250 | 23 |
| Shanghai city-day | 92 | 0.498 | 3.252 | -9.284 | -5.412 | -3.475 | -0.852 | 0.102 | 2.784 | 4.768 | 5.629 | 7.125 | 0.467 | 43 |
| Hangzhou city-day | 92 | 0.455 | 4.583 | -12.037 | -6.629 | -4.826 | -2.283 | -0.027 | 3.257 | 6.478 | 8.972 | 13.796 | 0.533 | 49 |
| Chongqing city-day | 92 | -0.611 | 4.379 | -15.086 | -7.382 | -5.438 | -3.557 | -0.015 | 1.980 | 4.503 | 6.610 | 9.895 | 0.609 | 56 |
| all city-days | 460 | 0.670 | 4.316 | -15.086 | -6.445 | -4.930 | -1.508 | 0.365 | 3.196 | 5.773 | 7.780 | 15.034 | 0.459 | 211 |

Histogram data: r5a_hist_pooled_days.csv (0.5-unit bins), r5a_hist_city_days.csv (1-unit bins).


### autocorrelation of the daily gain per cell (pooled: shuffle null from 5,000 permutations; cities: +-1.96/sqrt(T) band)

| series | lag | acf | null_lo | null_hi | perm_p |
|---|---|---|---|---|---|
| pooled day | 1 | -0.225 | -0.206 | 0.186 | 0.027 |
| pooled day | 2 | 0.147 | -0.211 | 0.182 | 0.149 |
| pooled day | 3 | -0.185 | -0.205 | 0.189 | 0.068 |
| pooled day | 4 | 0.247 | -0.203 | 0.184 | 0.012 |
| pooled day | 5 | -0.029 | -0.205 | 0.182 | 0.772 |
| pooled day | 6 | 0.057 | -0.214 | 0.187 | 0.566 |
| pooled day | 7 | -0.216 | -0.207 | 0.185 | 0.031 |
| Jilin | 1 | -0.025 | -0.204 | 0.204 |  |
| Yantai | 1 | -0.007 | -0.204 | 0.204 |  |
| Shanghai | 1 | 0.272 | -0.204 | 0.204 |  |
| Hangzhou | 1 | 0.004 | -0.204 | 0.204 |  |
| Chongqing | 1 | -0.134 | -0.204 | 0.204 |  |

Spread of block means against what independent days would give (ratio near 1: no dependence between days within a block):

| block_days | n_blocks | sd_block_means | sd_if_independent_days | ratio |
|---|---|---|---|---|
| 7.000 | 13.000 | 0.645 | 0.650 | 0.993 |
| 14.000 | 6.000 | 0.387 | 0.459 | 0.842 |

### means by day-of-week phase (index mod 7); permutation test of equal phase means: p = 0.741

| phase_mod7 | n_days | gain_per_cell | lo | hi | mean_of_daily |
|---|---|---|---|---|---|
| 0.000 | 14.000 | 1.197 | 0.398 | 1.945 | 1.191 |
| 1.000 | 13.000 | 0.897 | -0.238 | 1.997 | 0.880 |
| 2.000 | 13.000 | 0.967 | 0.086 | 1.845 | 0.957 |
| 3.000 | 13.000 | 0.580 | -0.032 | 1.209 | 0.571 |
| 4.000 | 13.000 | 0.802 | 0.111 | 1.515 | 0.814 |
| 5.000 | 13.000 | 0.040 | -1.005 | 1.063 | 0.030 |
| 6.000 | 13.000 | 0.690 | -0.400 | 1.702 | 0.670 |

### permutation tests of the even/odd split (observed even minus odd = -0.925; even 0.279, odd 1.204)

| test | p_two_sided | null_sd |
|---|---|---|
| random 46/46 split of the 92 days (100,000 draws) | 0.0087 | 0.3563 |
| swap labels within adjacent day pairs (2k,2k+1), 100,000 draws | 0.0163 | 0.3916 |

### even versus odd days: search-status shares and changed-cell measures (independent day bootstraps of the halves, 4,000 resamples; 'mean ...' rows are per changed cell, last row per base cell)

| measure | even | even_lo | even_hi | odd | odd_lo | odd_hi | even_minus_odd | diff_lo | diff_hi | p |
|---|---|---|---|---|---|---|---|---|---|---|
| share skipped | 0.278 | 0.257 | 0.300 | 0.283 | 0.261 | 0.305 | -0.005 | -0.020 | 0.009 | 0.459 |
| share exact_unfinished | 0.061 | 0.054 | 0.068 | 0.053 | 0.046 | 0.060 | 0.008 | -0.002 | 0.018 | 0.114 |
| share exact_complete | 0.496 | 0.473 | 0.519 | 0.494 | 0.472 | 0.517 | 0.002 | -0.017 | 0.020 | 0.850 |
| share certified | 0.165 | 0.155 | 0.176 | 0.169 | 0.157 | 0.182 | -0.004 | -0.019 | 0.012 | 0.629 |
| share plan changed (of base cells) | 0.501 | 0.478 | 0.524 | 0.505 | 0.482 | 0.529 | -0.004 | -0.024 | 0.015 | 0.688 |
| share of changed cells with gain>0 | 0.241 | 0.221 | 0.261 | 0.282 | 0.263 | 0.302 | -0.042 | -0.070 | -0.012 | 0.005 |
| share of changed cells with gain<0 | 0.746 | 0.723 | 0.768 | 0.703 | 0.682 | 0.724 | 0.043 | 0.009 | 0.075 | 0.013 |
| changed with |gain|>10 (of base cells) | 0.152 | 0.140 | 0.163 | 0.161 | 0.147 | 0.175 | -0.009 | -0.025 | 0.007 | 0.259 |
| mean gain of changed cells | 0.557 | -0.431 | 1.541 | 2.384 | 1.479 | 3.237 | -1.827 | -3.293 | -0.407 | 0.006 |
| mean fitted regret of changed cells | 2.860 | 2.736 | 2.984 | 2.685 | 2.573 | 2.793 | 0.175 | 0.009 | 0.343 | 0.037 |
| mean prior cost of base cells | 170.265 | 164.356 | 176.458 | 169.285 | 162.620 | 175.707 | 0.980 | -5.585 | 7.642 | 0.763 |

### headline (pooled H = 20, p50, 13,506 cells) under different bootstraps (10,000 resamples)

| bootstrap | gain_per_cell | lo | hi | excludes_zero | p_two_sided | pct_of_cost | pct_lo | pct_hi | ci_width |
|---|---|---|---|---|---|---|---|---|---|
| day-cluster (existing) | 0.743 | 0.391 | 1.092 | True | 0.000 | 0.438 | 0.230 | 0.647 | 0.701 |
| weekly blocks, 7 days | 0.743 | 0.412 | 1.090 | True | 0.000 | 0.438 | 0.238 | 0.658 | 0.679 |
| blocks of 14 days | 0.743 | 0.424 | 1.173 | True | 0.000 | 0.438 | 0.241 | 0.723 | 0.750 |
| moving blocks, 7 days | 0.743 | 0.393 | 1.013 | True | 0.000 | 0.438 | 0.228 | 0.607 | 0.620 |
| moving blocks, 14 days | 0.743 | 0.389 | 0.899 | True | 0.000 | 0.438 | 0.225 | 0.541 | 0.510 |

### headline by city under day-cluster, weekly-block and moving-block (7) bootstraps

| city | bootstrap | gain_per_cell | lo | hi | p |
|---|---|---|---|---|---|
| Jilin | day | 1.090 | 0.135 | 2.061 | 0.025 |
| Jilin | wk7 | 1.090 | 0.068 | 2.131 | 0.037 |
| Jilin | mov7 | 1.090 | -0.055 | 1.888 | 0.064 |
| Yantai | day | 1.927 | 1.111 | 2.731 | 0.000 |
| Yantai | wk7 | 1.927 | 1.268 | 2.560 | 0.000 |
| Yantai | mov7 | 1.927 | 1.090 | 2.626 | 0.000 |
| Shanghai | day | 0.441 | -0.220 | 1.092 | 0.185 |
| Shanghai | wk7 | 0.441 | -0.376 | 1.298 | 0.307 |
| Shanghai | mov7 | 0.441 | -0.383 | 1.344 | 0.279 |
| Hangzhou | day | 0.487 | -0.431 | 1.397 | 0.297 |
| Hangzhou | wk7 | 0.487 | -0.190 | 1.145 | 0.148 |
| Hangzhou | mov7 | 0.487 | -0.420 | 1.141 | 0.335 |
| Chongqing | day | -0.511 | -1.379 | 0.326 | 0.237 |
| Chongqing | wk7 | -0.511 | -1.246 | 0.212 | 0.172 |
| Chongqing | mov7 | -0.511 | -1.143 | 0.307 | 0.259 |
| Pooled | day | 0.743 | 0.391 | 1.092 | 0.000 |
| Pooled | wk7 | 0.743 | 0.412 | 1.090 | 0.000 |
| Pooled | mov7 | 0.743 | 0.393 | 1.013 | 0.000 |

### capacity levels (pooled) under day-cluster and block bootstraps

| level | bootstrap | gain | lo | hi | excludes_zero | pct | pct_lo | pct_hi |
|---|---|---|---|---|---|---|---|---|
| p30 | day | 0.798 | 0.462 | 1.137 | True | 0.393 | 0.228 | 0.560 |
| p30 | wk7 | 0.798 | 0.501 | 1.113 | True | 0.393 | 0.243 | 0.554 |
| p30 | wk14 | 0.798 | 0.610 | 1.039 | True | 0.393 | 0.294 | 0.533 |
| p30 | mov7 | 0.798 | 0.497 | 1.093 | True | 0.393 | 0.242 | 0.543 |
| p40 | day | 0.720 | 0.389 | 1.060 | True | 0.378 | 0.204 | 0.558 |
| p40 | wk7 | 0.720 | 0.380 | 1.055 | True | 0.378 | 0.198 | 0.561 |
| p40 | wk14 | 0.720 | 0.520 | 0.993 | True | 0.378 | 0.267 | 0.547 |
| p40 | mov7 | 0.720 | 0.383 | 1.027 | True | 0.378 | 0.200 | 0.543 |
| p50 | day | 0.743 | 0.391 | 1.092 | True | 0.438 | 0.230 | 0.647 |
| p50 | wk7 | 0.743 | 0.412 | 1.090 | True | 0.438 | 0.238 | 0.658 |
| p50 | wk14 | 0.743 | 0.424 | 1.173 | True | 0.438 | 0.241 | 0.723 |
| p50 | mov7 | 0.743 | 0.393 | 1.013 | True | 0.438 | 0.228 | 0.607 |
| p75 | day | 0.976 | 0.547 | 1.396 | True | 1.029 | 0.579 | 1.463 |
| p75 | wk7 | 0.976 | 0.561 | 1.328 | True | 1.029 | 0.587 | 1.414 |
| p75 | wk14 | 0.976 | 0.501 | 1.341 | True | 1.029 | 0.528 | 1.448 |
| p75 | mov7 | 0.976 | 0.596 | 1.437 | True | 1.029 | 0.625 | 1.500 |
| p90 | day | 0.426 | 0.094 | 0.764 | True | 0.855 | 0.189 | 1.525 |
| p90 | wk7 | 0.426 | -0.013 | 0.876 | False | 0.855 | -0.028 | 1.732 |
| p90 | wk14 | 0.426 | -0.077 | 0.899 | False | 0.855 | -0.151 | 1.808 |
| p90 | mov7 | 0.426 | -0.028 | 0.920 | False | 0.855 | -0.055 | 1.802 |

### main capacity contrasts (pooled, matched cells) under day-cluster and block bootstraps

| contrast | bootstrap | diff_cost | lo | hi | p | excludes_zero | diff_pp | pp_lo | pp_hi |
|---|---|---|---|---|---|---|---|---|---|
| p75 minus p50 | day | 0.233 | -0.274 | 0.737 | 0.365 | False | 0.591 | 0.136 | 1.038 |
| p75 minus p50 | wk7 | 0.233 | -0.272 | 0.740 | 0.383 | False | 0.591 | 0.137 | 1.019 |
| p75 minus p50 | wk14 | 0.233 | -0.330 | 0.728 | 0.402 | False | 0.591 | 0.074 | 1.011 |
| p75 minus p50 | mov7 | 0.233 | -0.145 | 0.833 | 0.189 | False | 0.591 | 0.209 | 1.114 |
| p90 minus p75 | day | -0.551 | -0.958 | -0.123 | 0.012 | True | -0.174 | -0.790 | 0.466 |
| p90 minus p75 | wk7 | -0.551 | -0.918 | -0.154 | 0.008 | True | -0.174 | -0.892 | 0.559 |
| p90 minus p75 | wk14 | -0.551 | -0.776 | -0.362 | 0.000 | True | -0.174 | -0.785 | 0.415 |
| p90 minus p75 | mov7 | -0.551 | -0.953 | -0.213 | 0.002 | True | -0.174 | -0.926 | 0.520 |
| uncap minus p90 | day | -0.426 | -0.764 | -0.094 | 0.013 | True | -0.855 | -1.525 | -0.189 |
| uncap minus p90 | wk7 | -0.426 | -0.876 | 0.013 | 0.059 | False | -0.855 | -1.732 | 0.028 |
| uncap minus p90 | wk14 | -0.426 | -0.899 | 0.077 | 0.098 | False | -0.855 | -1.808 | 0.151 |
| uncap minus p90 | mov7 | -0.426 | -0.920 | 0.028 | 0.063 | False | -0.855 | -1.802 | 0.055 |
| p40 minus p30 | day | -0.078 | -0.232 | 0.079 | 0.327 | False | -0.014 | -0.094 | 0.067 |
| p40 minus p30 | wk7 | -0.078 | -0.252 | 0.081 | 0.348 | False | -0.014 | -0.105 | 0.070 |
| p40 minus p30 | wk14 | -0.078 | -0.214 | 0.031 | 0.212 | False | -0.014 | -0.084 | 0.046 |
| p40 minus p30 | mov7 | -0.078 | -0.238 | 0.047 | 0.211 | False | -0.014 | -0.098 | 0.052 |
| p50 minus p40 | day | 0.024 | -0.213 | 0.258 | 0.855 | False | 0.060 | -0.074 | 0.193 |
| p50 minus p40 | wk7 | 0.024 | -0.166 | 0.194 | 0.754 | False | 0.060 | -0.048 | 0.164 |
| p50 minus p40 | wk14 | 0.024 | -0.188 | 0.227 | 0.766 | False | 0.060 | -0.068 | 0.198 |
| p50 minus p40 | mov7 | 0.024 | -0.231 | 0.225 | 0.976 | False | 0.060 | -0.085 | 0.171 |

## R5-b (M1): the capacity family in both units; which cities fall from p75 to p90; Holm over all contrasts

Overflow frequency by level (pooled): p30 0.444, p40 0.412, p50 0.358, p75 0.181, p90 0.077, uncap 0.000


### gain per cell, cost units, day-cluster 95% CI (rows: city; uncap = 0 for all)

| city | p30 | p40 | p50 | p75 | p90 |
|---|---|---|---|---|---|
| Jilin | 1.18 [0.23, 2.16] | 1.19 [0.20, 2.18] | 1.09 [0.13, 2.06] | 1.19 [0.38, 1.98] | 0.21 [-0.35, 0.75] |
| Yantai | 2.07 [1.23, 2.89] | 2.04 [1.20, 2.87] | 1.93 [1.11, 2.73] | 1.18 [0.32, 2.00] | 0.31 [-0.25, 0.87] |
| Shanghai | 0.25 [-0.34, 0.84] | 0.14 [-0.44, 0.72] | 0.44 [-0.22, 1.09] | 0.83 [0.01, 1.68] | 0.42 [-0.36, 1.24] |
| Hangzhou | 0.41 [-0.31, 1.16] | 0.29 [-0.48, 1.04] | 0.49 [-0.43, 1.40] | 1.17 [0.27, 2.07] | 0.59 [-0.15, 1.35] |
| Chongqing | -0.16 [-0.90, 0.56] | -0.31 [-1.06, 0.41] | -0.51 [-1.38, 0.33] | 0.40 [-0.68, 1.49] | 0.64 [-0.27, 1.53] |
| Pooled | 0.80 [0.46, 1.14] | 0.72 [0.39, 1.06] | 0.74 [0.39, 1.09] | 0.98 [0.55, 1.40] | 0.43 [0.09, 0.76] |

### same, % of prior-mean plan cost (ratio of sums)

| city | p30 | p40 | p50 | p75 | p90 |
|---|---|---|---|---|---|
| Jilin | 1.91 [0.38, 3.47] | 2.02 [0.35, 3.65] | 2.00 [0.25, 3.74] | 3.84 [1.27, 6.31] | 1.33 [-2.30, 4.76] |
| Yantai | 1.31 [0.78, 1.83] | 1.36 [0.80, 1.92] | 1.48 [0.85, 2.10] | 1.73 [0.47, 2.93] | 0.85 [-0.68, 2.34] |
| Shanghai | 0.08 [-0.11, 0.28] | 0.05 [-0.14, 0.24] | 0.15 [-0.07, 0.37] | 0.51 [0.01, 1.04] | 0.53 [-0.47, 1.56] |
| Hangzhou | 0.14 [-0.10, 0.39] | 0.11 [-0.18, 0.40] | 0.23 [-0.20, 0.66] | 0.90 [0.21, 1.59] | 0.84 [-0.22, 1.90] |
| Chongqing | -0.08 [-0.45, 0.28] | -0.17 [-0.59, 0.23] | -0.32 [-0.87, 0.21] | 0.47 [-0.81, 1.74] | 1.34 [-0.57, 3.17] |
| Pooled | 0.39 [0.23, 0.56] | 0.38 [0.20, 0.56] | 0.44 [0.23, 0.65] | 1.03 [0.58, 1.46] | 0.86 [0.19, 1.53] |

### mean prior cost per base cell (the denominator of the percentage)

| city | p30 | p40 | p50 | p75 | p90 |
|---|---|---|---|---|---|
| Jilin | 61.9 | 58.8 | 54.4 | 30.9 | 15.5 |
| Yantai | 157.9 | 149.8 | 129.9 | 68.0 | 36.8 |
| Shanghai | 303.3 | 301.7 | 297.2 | 162.1 | 78.4 |
| Hangzhou | 298.3 | 262.8 | 211.5 | 129.1 | 71.0 |
| Chongqing | 198.1 | 180.7 | 158.3 | 84.9 | 47.9 |
| Pooled | 203.3 | 190.3 | 169.8 | 94.9 | 49.8 |

### p90 minus p75: pooled and per city, both units, day-cluster and weekly-block 95% CIs (positive = gain higher at p90)

| city | diff_cost | p_day | wk7_CI | p_wk7 | diff_pp | wk7_pp_CI | falls_in_cost | rises_in_cost | sign_cost | sign_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| Jilin | -0.98 [-1.73, -0.25] | 0.010 | [-1.58, -0.40] | 0.001 | -2.50 [-5.84, 0.71] | [-4.95, 0.35] | True | False | down | down |
| Yantai | -0.86 [-1.60, -0.14] | 0.019 | [-1.45, -0.30] | 0.003 | -0.88 [-2.26, 0.47] | [-2.06, 0.42] | True | False | down | down |
| Shanghai | -0.42 [-1.54, 0.72] | 0.484 | [-1.49, 0.59] | 0.441 | 0.02 [-1.09, 1.15] | [-1.18, 1.08] | False | False | down | up |
| Hangzhou | -0.57 [-1.53, 0.43] | 0.253 | [-1.34, 0.45] | 0.228 | -0.07 [-1.12, 1.01] | [-0.94, 1.07] | False | False | down | down |
| Chongqing | 0.24 [-0.87, 1.35] | 0.656 | [-0.85, 1.44] | 0.700 | 0.87 [-0.94, 2.64] | [-0.90, 2.86] | False | False | up | up |
| Pooled | -0.55 [-0.96, -0.12] | 0.012 | [-0.92, -0.15] | 0.008 | -0.17 [-0.79, 0.47] | [-0.89, 0.56] | True | False | down | down |

(falls_in_cost / rises_in_cost = day-cluster CI entirely below / above zero.)


### all adjacent contrasts per city (cost units, day-cluster CI, unadjusted p; Holm families below)

| city | contrast | diff_cost [CI] | p_day | wk7 CI | diff_pp [CI] | holm_F4_day |
|---|---|---|---|---|---|---|
| Jilin | p40 minus p30 | 0.01 [-0.36, 0.37] | 0.982 | [-0.29, 0.32] | 0.11 [-0.50, 0.71] | 1.000 |
| Jilin | p50 minus p40 | -0.10 [-0.39, 0.21] | 0.528 | [-0.35, 0.17] | -0.01 [-0.55, 0.54] | 1.000 |
| Jilin | p75 minus p50 | 0.10 [-0.89, 1.10] | 0.869 | [-0.82, 1.13] | 1.83 [-0.64, 4.34] | 1.000 |
| Jilin | p90 minus p75 | -0.98 [-1.73, -0.25] | 0.010 | [-1.58, -0.40] | -2.50 [-5.84, 0.71] | 0.312 |
| Jilin | uncap minus p90 | -0.21 [-0.75, 0.35] | 0.473 | [-0.73, 0.30] | -1.33 [-4.76, 2.30] | 1.000 |
| Yantai | p40 minus p30 | -0.03 [-0.26, 0.19] | 0.791 | [-0.17, 0.12] | 0.05 [-0.09, 0.19] | 1.000 |
| Yantai | p50 minus p40 | -0.12 [-0.57, 0.33] | 0.628 | [-0.48, 0.22] | 0.12 [-0.21, 0.43] | 1.000 |
| Yantai | p75 minus p50 | -0.75 [-1.69, 0.19] | 0.118 | [-1.49, 0.08] | 0.25 [-0.93, 1.39] | 1.000 |
| Yantai | p90 minus p75 | -0.86 [-1.60, -0.14] | 0.019 | [-1.45, -0.30] | -0.88 [-2.26, 0.47] | 0.502 |
| Yantai | uncap minus p90 | -0.31 [-0.87, 0.25] | 0.288 | [-0.95, 0.25] | -0.85 [-2.34, 0.68] | 1.000 |
| Shanghai | p40 minus p30 | -0.11 [-0.28, 0.07] | 0.232 | [-0.31, 0.07] | -0.03 [-0.09, 0.02] | 1.000 |
| Shanghai | p50 minus p40 | 0.30 [-0.04, 0.65] | 0.083 | [-0.10, 0.71] | 0.10 [-0.01, 0.22] | 1.000 |
| Shanghai | p75 minus p50 | 0.39 [-0.45, 1.27] | 0.361 | [-0.46, 1.29] | 0.37 [-0.10, 0.86] | 1.000 |
| Shanghai | p90 minus p75 | -0.42 [-1.54, 0.72] | 0.484 | [-1.49, 0.59] | 0.02 [-1.09, 1.15] | 1.000 |
| Shanghai | uncap minus p90 | -0.42 [-1.24, 0.36] | 0.303 | [-1.32, 0.49] | -0.53 [-1.56, 0.47] | 1.000 |
| Hangzhou | p40 minus p30 | -0.13 [-0.66, 0.41] | 0.651 | [-0.75, 0.46] | -0.03 [-0.23, 0.17] | 1.000 |
| Hangzhou | p50 minus p40 | 0.20 [-0.60, 1.01] | 0.647 | [-0.19, 0.62] | 0.12 [-0.25, 0.49] | 1.000 |
| Hangzhou | p75 minus p50 | 0.68 [-0.69, 2.00] | 0.314 | [-0.36, 1.67] | 0.67 [-0.19, 1.50] | 1.000 |
| Hangzhou | p90 minus p75 | -0.57 [-1.53, 0.43] | 0.253 | [-1.34, 0.45] | -0.07 [-1.12, 1.01] | 1.000 |
| Hangzhou | uncap minus p90 | -0.59 [-1.35, 0.15] | 0.119 | [-1.23, -0.05] | -0.84 [-1.90, 0.22] | 1.000 |
| Chongqing | p40 minus p30 | -0.15 [-0.46, 0.12] | 0.325 | [-0.46, 0.11] | -0.09 [-0.26, 0.06] | 1.000 |
| Chongqing | p50 minus p40 | -0.20 [-0.68, 0.28] | 0.427 | [-0.63, 0.23] | -0.15 [-0.46, 0.16] | 1.000 |
| Chongqing | p75 minus p50 | 0.91 [-0.24, 2.08] | 0.121 | [0.07, 1.74] | 0.79 [-0.43, 2.02] | 1.000 |
| Chongqing | p90 minus p75 | 0.24 [-0.87, 1.35] | 0.656 | [-0.85, 1.44] | 0.87 [-0.94, 2.64] | 1.000 |
| Chongqing | uncap minus p90 | -0.64 [-1.53, 0.27] | 0.163 | [-1.61, 0.26] | -1.34 [-3.17, 0.57] | 1.000 |
| Pooled | p40 minus p30 | -0.08 [-0.23, 0.08] | 0.327 | [-0.25, 0.08] | -0.01 [-0.09, 0.07] | 1.000 |
| Pooled | p50 minus p40 | 0.02 [-0.21, 0.26] | 0.855 | [-0.17, 0.19] | 0.06 [-0.07, 0.19] | 1.000 |
| Pooled | p75 minus p50 | 0.23 [-0.27, 0.74] | 0.365 | [-0.27, 0.74] | 0.59 [0.14, 1.04] | 1.000 |
| Pooled | p90 minus p75 | -0.55 [-0.96, -0.12] | 0.012 | [-0.92, -0.15] | -0.17 [-0.79, 0.47] | 0.342 |
| Pooled | uncap minus p90 | -0.43 [-0.76, -0.09] | 0.013 | [-0.88, 0.01] | -0.86 [-1.53, -0.19] | 0.353 |

### Holm over families of capacity contrasts (unadjusted p from 10,000-resample bootstraps, resolution about 2e-4)

| family | bootstrap | tests | n_holm_sig_0.05 | min_holm_p | holm_p90-p75_pooled | holm_uncap-p90_pooled | holm_p75-p50_pooled |
|---|---|---|---|---|---|---|---|
| F1: 5 pooled adjacent contrasts (paper's Table 6) | day | 5 | 0 | 0.0590 | 0.0590 | 0.0590 | 0.9803 |
| F2: 4 pooled adjacent contrasts, excluding the by-construction uncap-minus-p90 | day | 4 | 1 | 0.0472 | 0.0472 |  | 0.9803 |
| F4: all 30 adjacent contrasts (pooled + 5 cities) | day | 30 | 0 | 0.3120 | 0.3422 | 0.3528 | 1.0000 |
| F5: F4 plus 30 level-vs-zero tests (pooled + 5 cities x 5 levels) | day | 60 | 0 | 0.5303 | 0.5899 | 0.6173 | 1.0000 |
| F1: 5 pooled adjacent contrasts (paper's Table 6) | wk7 | 5 | 1 | 0.0390 | 0.0390 | 0.2352 | 1.0000 |
| F2: 4 pooled adjacent contrasts, excluding the by-construction uncap-minus-p90 | wk7 | 4 | 1 | 0.0312 | 0.0312 |  | 1.0000 |
| F4: all 30 adjacent contrasts (pooled + 5 cities) | wk7 | 30 | 1 | 0.0180 | 0.2184 | 1.0000 | 1.0000 |
| F5: F4 plus 30 level-vs-zero tests (pooled + 5 cities x 5 levels) | wk7 | 60 | 1 | 0.0306 | 0.3744 | 1.0000 | 1.0000 |

Paper's existing Table 6 Holm (2,000 resamples, day-cluster): p40 minus p30: 1.000; p50 minus p40: 1.000; p75 minus p50: 1.000; p90 minus p75: 0.075; uncap minus p90: 0.075


Adjacent contrasts significant at Holm 0.05 over the 30 (day-cluster):

none


Level-vs-zero tests significant at Holm 0.05 within F5 (day-cluster):

| city | level | gain | p_day | holm_F5_day |
|---|---|---|---|---|
| Yantai | p30 | 2.0734 | 0.0002 | 0.0120 |
| Yantai | p40 | 2.0437 | 0.0002 | 0.0120 |
| Yantai | p50 | 1.9274 | 0.0002 | 0.0120 |
| Pooled | p30 | 0.7983 | 0.0002 | 0.0120 |
| Pooled | p40 | 0.7199 | 0.0002 | 0.0120 |
| Pooled | p50 | 0.7434 | 0.0002 | 0.0120 |
| Pooled | p75 | 0.9763 | 0.0004 | 0.0216 |

## R5-c (M5): tail anatomy of changed cells (H = 20, p50, all days)

Changed cells: 6799 of 13506 base cells; net gain 10040.4; mean per changed cell 1.477; mean per base cell 0.743.

### large wins versus large losses by threshold on |gain| (changed cells)

| city | threshold | n_big | n_wins | n_losses | win_share | mean_win | mean_loss | sum_wins | sum_losses | net_of_big | net_of_rest(|g|<=thr) | total_net | big_net_share_of_total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pooled | 1 | 2261 | 1316 | 945 | 0.582 | 30.537 | -31.547 | 40186.388 | -29811.711 | 10374.677 | -334.247 | 10040.430 | 1.033 |
| Pooled | 10 | 2112 | 1225 | 887 | 0.580 | 32.688 | -33.430 | 40042.558 | -29652.407 | 10390.152 | -349.722 | 10040.430 | 1.035 |
| Pooled | 30 | 1264 | 707 | 557 | 0.559 | 46.689 | -45.413 | 33009.202 | -25294.832 | 7714.370 | 2326.059 | 10040.430 | 0.768 |

(per city in r5c_thresholds.csv)


### deciles of the absolute change |g| (decile 10 = the largest 10% of changes): wins, losses, net, share of total net gain

| decile_of_|g| | |g|_min | |g|_max | n | n_wins | n_losses | sum_wins | sum_losses | net | share_of_net_gain |
|---|---|---|---|---|---|---|---|---|---|
| 1.000 | 0.000 | 0.008 | 680.000 | 119.000 | 469.000 | 0.385 | -1.628 | -1.243 | -0.000 |
| 2.000 | 0.008 | 0.023 | 680.000 | 115.000 | 565.000 | 1.762 | -8.723 | -6.961 | -0.001 |
| 3.000 | 0.023 | 0.044 | 680.000 | 62.000 | 618.000 | 1.962 | -20.361 | -18.399 | -0.002 |
| 4.000 | 0.044 | 0.070 | 680.000 | 43.000 | 637.000 | 2.401 | -35.823 | -33.422 | -0.003 |
| 5.000 | 0.070 | 0.114 | 680.000 | 44.000 | 636.000 | 3.837 | -56.736 | -52.898 | -0.005 |
| 6.000 | 0.114 | 0.210 | 680.000 | 49.000 | 631.000 | 7.040 | -96.134 | -89.094 | -0.009 |
| 7.000 | 0.210 | 11.559 | 680.000 | 161.000 | 519.000 | 551.327 | -700.220 | -148.893 | -0.015 |
| 8.000 | 11.560 | 13.436 | 680.000 | 433.000 | 247.000 | 5631.065 | -3100.550 | 2530.515 | 0.252 |
| 9.000 | 13.459 | 39.992 | 680.000 | 354.000 | 326.000 | 12770.839 | -11685.499 | 1085.340 | 0.108 |
| 10.000 | 39.992 | 117.204 | 679.000 | 402.000 | 277.000 | 21245.519 | -14470.035 | 6775.484 | 0.675 |

### deciles of the signed gain (decile 1 = most negative): sum and share of total net gain

| decile_of_g(signed) | g_min | g_max | n | sum | share_of_net_gain |
|---|---|---|---|---|---|
| 1.000 | -104.890 | -13.183 | 680.000 | -27177.750 | -2.707 |
| 2.000 | -13.180 | -0.211 | 680.000 | -2776.660 | -0.277 |
| 3.000 | -0.211 | -0.109 | 680.000 | -102.486 | -0.010 |
| 4.000 | -0.109 | -0.066 | 680.000 | -57.968 | -0.006 |
| 5.000 | -0.066 | -0.039 | 680.000 | -35.403 | -0.004 |
| 6.000 | -0.039 | -0.018 | 680.000 | -18.989 | -0.002 |
| 7.000 | -0.018 | -0.002 | 680.000 | -6.310 | -0.001 |
| 8.000 | -0.002 | 0.179 | 680.000 | 15.479 | 0.002 |
| 9.000 | 0.184 | 38.285 | 680.000 | 8259.822 | 0.823 |
| 10.000 | 38.286 | 117.204 | 679.000 | 31940.694 | 3.181 |

### quantiles of the per-cell gain (all base cells with unchanged = 0; and changed cells only)

| q | all_base_cells_g | changed_cells_g |
|---|---|---|
| 0.000 | -104.890 | -104.890 |
| 1.000 | -51.589 | -51.919 |
| 2.500 | -38.785 | -50.899 |
| 5.000 | -13.188 | -38.779 |
| 10.000 | -0.215 | -13.181 |
| 25.000 | -0.040 | -0.145 |
| 50.000 | 0.000 | -0.039 |
| 75.000 | 0.000 | 0.005 |
| 90.000 | 0.204 | 38.284 |
| 95.000 | 38.292 | 50.065 |
| 97.500 | 50.070 | 51.657 |
| 99.000 | 51.740 | 52.211 |
| 100.000 | 117.204 | 117.204 |

5/95 winsorising thresholds: -13.19 and 38.29. Cells below the lower threshold: 676, their mean -40.13 (mass pushed up to the threshold 18209.6, i.e. +1.348 per cell); cells above the upper threshold: 676, their mean 47.08 (mass cut 5940.5, i.e. -0.440 per cell). Net effect on the mean +0.908 (mean 0.743 -> 1.652). The 95th percentile (38.3) lies at the lower edge of the cluster of large wins (changed-cell quantiles 90/95/99: 38.3/50.1/52.2), so the upper clip trims each win by about 8.8 on average, whereas the 5th percentile (-13.2) lies inside the loss mass (mean loss below it -40.1, min -104.9), so the lower clip lifts each large loss by about 26.9 on average. Clipping at equal tail probabilities is therefore asymmetric in mass (18210 added back versus 5941 removed): an artefact of the clip, not a sign that the typical cell gains 1.65.


Scale of changed cells: MAD-based sigma = 0.12; 1.345 sigma = 0.16; median changed g = -0.039.


### symmetric robust estimators of the per-cell gain (day-cluster 95% CI; wk7 = weekly-block CI)

| estimator | estimate | lo | hi | wk7_lo | wk7_hi | p_day | note |
|---|---|---|---|---|---|---|---|
| mean (all base cells) | 0.743 | 0.391 | 1.092 | 0.412 | 1.090 | 0.000 |  |
| symmetric trim: drop base cells with |g| > q99 of |g| (= 52.02) | 0.567 | 0.267 | 0.861 | 0.288 | 0.871 | 0.000 | 136 cells dropped; threshold fixed |
| symmetric trim: drop base cells with |g| > q95 of |g| (= 40.00) | 0.264 | 0.057 | 0.467 | 0.111 | 0.413 | 0.013 | 676 cells dropped; threshold fixed |
| symmetric trim: drop base cells with |g| > q90 of |g| (= 13.48) | 0.182 | 0.091 | 0.274 | 0.071 | 0.305 | 0.000 | 1351 cells dropped; threshold fixed |
| symmetric trim: drop |g| > q99 of |g| among changed cells (= 53.14) | 0.596 | 0.291 | 0.898 | 0.302 | 0.900 | 0.000 | 68 cells dropped |
| symmetric trim: drop |g| > q95 of |g| among changed cells (= 51.58) | 0.451 | 0.197 | 0.699 | 0.247 | 0.653 | 0.001 | 340 cells dropped |
| symmetric trim: drop |g| > q90 of |g| among changed cells (= 39.99) | 0.251 | 0.046 | 0.455 | 0.101 | 0.400 | 0.015 | 680 cells dropped |
| symmetric winsorising: clip g to [-1, 1] | 0.003 | -0.007 | 0.012 | -0.004 | 0.010 | 0.572 | 2261 cells clipped; estimates the mean of the clipped variable |
| symmetric winsorising: clip g to [-5, 5] | 0.102 | 0.055 | 0.148 | 0.063 | 0.143 | 0.000 | 2122 cells clipped; estimates the mean of the clipped variable |
| symmetric winsorising: clip g to [-10, 10] | 0.224 | 0.131 | 0.317 | 0.144 | 0.307 | 0.000 | 2112 cells clipped; estimates the mean of the clipped variable |
| symmetric winsorising: clip g to [-30, 30] | 0.505 | 0.280 | 0.725 | 0.307 | 0.716 | 0.000 | 1264 cells clipped; estimates the mean of the clipped variable |
| symmetric winsorising: clip g to [-50, 50] | 0.687 | 0.362 | 1.008 | 0.380 | 1.011 | 0.000 | 596 cells clipped; estimates the mean of the clipped variable |
| symmetric winsorising: clip g to [-100, 100] | 0.741 | 0.390 | 1.088 | 0.410 | 1.088 | 0.000 | 7 cells clipped; estimates the mean of the clipped variable |
| rank-symmetric trimming 1% each tail of per-cell g (-51.6, 51.7) | 0.714 | 0.435 | 0.984 | 0.464 | 0.976 | 0.000 | 272 dropped |
| rank-symmetric trimming 2% each tail of per-cell g (-40.1, 51.3) | 0.703 | 0.462 | 0.942 | 0.503 | 0.901 | 0.000 | 541 dropped |
| rank-symmetric trimming 5% each tail of per-cell g (-13.2, 38.3) | 0.439 | 0.336 | 0.542 | 0.335 | 0.563 | 0.000 | 1352 dropped |
| Huber M-estimate of the per-cell location, c = 1.00 | 0.003 | -0.007 | 0.014 | -0.006 | 0.012 | 0.604 | 800 resamples; location, not mean (distribution is skewed) |
| Huber M-estimate of the per-cell location, c = 5.00 | 0.121 | 0.068 | 0.178 | 0.072 | 0.171 | 0.002 | 800 resamples; location, not mean (distribution is skewed) |
| Huber M-estimate of the per-cell location, c = 10.00 | 0.266 | 0.159 | 0.381 | 0.167 | 0.370 | 0.002 | 800 resamples; location, not mean (distribution is skewed) |
| Huber M-estimate of the per-cell location, c = 0.16 | -0.019 | -0.021 | -0.016 | -0.021 | -0.017 | 0.002 | 800 resamples; location, not mean (distribution is skewed) |
| Huber M-estimate of the per-cell location, c = 30.00 | 0.558 | 0.318 | 0.799 | 0.336 | 0.804 | 0.002 | 800 resamples; location, not mean (distribution is skewed) |

## R5-d (M6): city contributions and leave-one-city-out (H = 20, p50, all days)

Pooled net gain 10040.4 over 13506 base cells.

### city shares of the pooled net gain (day-cluster CI of the share)

| city | cells | cell_share | net_gain | share_of_pooled_net | share_lo | share_hi | share_wk7_lo | share_wk7_hi | gain_per_cell |
|---|---|---|---|---|---|---|---|---|---|
| Jilin | 2810 | 0.208 | 3061.816 | 0.305 | 0.047 | 0.554 | 0.027 | 0.464 | 1.090 |
| Yantai | 2886 | 0.214 | 5562.445 | 0.554 | 0.330 | 0.972 | 0.350 | 0.970 | 1.927 |
| Shanghai | 2730 | 0.202 | 1203.540 | 0.120 | -0.070 | 0.322 | -0.108 | 0.422 | 0.441 |
| Hangzhou | 2814 | 0.208 | 1370.076 | 0.136 | -0.174 | 0.350 | -0.077 | 0.280 | 0.487 |
| Chongqing | 2266 | 0.168 | -1157.447 | -0.115 | -0.436 | 0.067 | -0.406 | 0.045 | -0.511 |

### pooled gain per cell without cities (leave-one-city-out), day-cluster and weekly-block CIs

| subset | cities | cells | gain_day | lo_day | hi_day | p_day | gain_wk7 | lo_wk7 | hi_wk7 | p_wk7 | pct | pct_lo | pct_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all five | 5 | 13506 | 0.743 | 0.391 | 1.092 | 0.000 | 0.743 | 0.412 | 1.090 | 0.000 | 0.438 | 0.230 | 0.647 |
| excluding Yantai | 4 | 10620 | 0.422 | 0.018 | 0.847 | 0.041 | 0.422 | 0.017 | 0.816 | 0.042 | 0.233 | 0.010 | 0.469 |
| excluding Jilin | 4 | 10696 | 0.652 | 0.276 | 1.015 | 0.001 | 0.652 | 0.385 | 0.904 | 0.000 | 0.326 | 0.137 | 0.510 |
| excluding Yantai and Jilin | 3 | 7810 | 0.181 | -0.260 | 0.616 | 0.430 | 0.181 | -0.221 | 0.546 | 0.368 | 0.080 | -0.115 | 0.273 |
| excluding Shanghai | 4 | 10776 | 0.820 | 0.387 | 1.242 | 0.000 | 0.820 | 0.359 | 1.332 | 0.000 | 0.596 | 0.283 | 0.903 |
| excluding Hangzhou | 4 | 10692 | 0.811 | 0.443 | 1.181 | 0.000 | 0.811 | 0.471 | 1.146 | 0.000 | 0.511 | 0.278 | 0.746 |
| excluding Chongqing | 4 | 11240 | 0.996 | 0.589 | 1.400 | 0.000 | 0.996 | 0.613 | 1.402 | 0.000 | 0.579 | 0.342 | 0.817 |
| Yantai only | 1 | 2886 | 1.927 | 1.111 | 2.731 | 0.000 | 1.927 | 1.268 | 2.560 | 0.000 | 1.484 | 0.854 | 2.101 |
| Jilin only | 1 | 2810 | 1.090 | 0.135 | 2.061 | 0.025 | 1.090 | 0.068 | 2.131 | 0.037 | 2.003 | 0.255 | 3.743 |

### the same four subsets at p75 and p90

| level | subset | cells | gain | lo | hi | p |
|---|---|---|---|---|---|---|
| p75 | all five | 13506 | 0.976 | 0.547 | 1.396 | 0.000 |
| p75 | excluding Yantai | 10620 | 0.922 | 0.439 | 1.396 | 0.001 |
| p75 | excluding Jilin | 10696 | 0.921 | 0.451 | 1.376 | 0.001 |
| p75 | excluding Yantai and Jilin | 7810 | 0.827 | 0.271 | 1.371 | 0.003 |
| p90 | all five | 13506 | 0.426 | 0.094 | 0.764 | 0.013 |
| p90 | excluding Yantai | 10620 | 0.456 | 0.071 | 0.852 | 0.021 |
| p90 | excluding Jilin | 10696 | 0.483 | 0.085 | 0.881 | 0.016 |
| p90 | excluding Yantai and Jilin | 7810 | 0.546 | 0.048 | 1.056 | 0.032 |

## R5-e (S1): performance of the screen (H = 20, p50, all days)

Columns inspected: row_bound, box_bound, combined_bound, exact_regret, exact_status, exact_seconds (no column holds the screen's own computation time). Statuses: exact_complete 6689, skipped 3788, certified 2261, exact_unfinished 768.

exact_seconds recorded: certified cells 0 of 2261, skipped cells 0 of 3788, searched cells 7457 of 7457. The wall-clock time of the screen (row/box/combined bounds, certification test) is NOT recorded in the cell files, so screen time against exact-search time cannot be reported from existing data; certified cells have no time at all.

Certified combined_bound values: max 0 (certified means the combined bound is at most TOL = 1e-09): 2261 of 2261 certified cells have combined_bound <= TOL.

### certified / skipped / searched shares

| city | base_cells | certified_share | skipped_share | unfinished_share | exact_complete_share | of_nonskipped_certified |
|---|---|---|---|---|---|---|
| Jilin | 2810 | 0.255 | 0.015 | 0.006 | 0.724 | 0.259 |
| Yantai | 2886 | 0.153 | 0.217 | 0.018 | 0.613 | 0.195 |
| Shanghai | 2730 | 0.142 | 0.505 | 0.062 | 0.290 | 0.287 |
| Hangzhou | 2814 | 0.168 | 0.258 | 0.171 | 0.403 | 0.226 |
| Chongqing | 2266 | 0.108 | 0.447 | 0.023 | 0.423 | 0.195 |
| Pooled | 13506 | 0.167 | 0.280 | 0.057 | 0.495 | 0.233 |

Pooled certified share 0.167 [0.160, 0.176] (day-cluster).


Exactly solved cells (exact_complete): 6689; of these exact_regret > TOL: 6353, exact_regret <= TOL (fitted plan already optimal although the bound did not certify): 336.

Bound validity check (combined_bound >= exact_regret on exactly solved cells): violations 0.


### tightness: ratio combined_bound / exact_regret on exactly solved cells with positive regret (ratio >= 1)

| city | n | geo_mean_ratio | mean_ratio | q5 | q10 | q25 | q50 | q75 | q90 | q95 | q99 | within_10% | within_50% | within_2x | within_5x | exact(ratio<=1+1e-9) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jilin | 1903 | 1.282 | 27.224 | 1.000 | 1.000 | 1.000 | 1.010 | 1.196 | 1.883 | 2.891 | 37.813 | 0.697 | 0.847 | 0.909 | 0.974 | 0.198 |
| Yantai | 1692 | 1.648 | 3.901 | 1.000 | 1.000 | 1.083 | 1.433 | 1.983 | 3.055 | 4.564 | 18.984 | 0.267 | 0.549 | 0.758 | 0.956 | 0.127 |
| Shanghai | 772 | 1.337 | 2.765 | 1.000 | 1.000 | 1.001 | 1.083 | 1.416 | 2.157 | 3.292 | 12.922 | 0.522 | 0.777 | 0.880 | 0.972 | 0.224 |
| Hangzhou | 1090 | 2.515 | 29.739 | 1.000 | 1.000 | 1.306 | 1.850 | 3.361 | 7.931 | 15.701 | 453.297 | 0.171 | 0.340 | 0.546 | 0.839 | 0.136 |
| Chongqing | 896 | 2.207 | 119.945 | 1.000 | 1.003 | 1.154 | 1.575 | 2.462 | 6.091 | 17.219 | 449.568 | 0.208 | 0.465 | 0.652 | 0.877 | 0.070 |
| Pooled | 6353 | 1.670 | 31.549 | 1.000 | 1.000 | 1.004 | 1.259 | 1.927 | 3.560 | 6.418 | 128.148 | 0.402 | 0.618 | 0.766 | 0.932 | 0.153 |

Exactly solved cells with zero regret but a positive bound: 336 of 336 (ratio undefined); their mean combined_bound 1.191 (versus mean 4.397 on positive-regret cells).


### which bound is tight (exactly solved cells)

| combined_is_min(row,box) | median_row/regret(pos) | median_box/regret(pos) | median_combined/regret(pos) |
|---|---|---|---|
| 0.265 | 2.061 | 1.503 | 1.259 |

Median bound as % of prior cost 3.69, median fitted regret 2.39.


### realised gain per non-skipped cell by combined-bound bin (unchanged = 0; descriptive, no CI)

| bin | cells | mean_gain | mean_bound | share_searched |
|---|---|---|---|---|
| (-1.0, 1e-09] | 2261 | 0.000 | 0.000 | 0.000 |
| (1e-09, 0.1] | 422 | -0.012 | 0.016 | 1.000 |
| (0.1, 0.5] | 456 | -0.059 | 0.301 | 1.000 |
| (0.5, 1.0] | 535 | -0.111 | 0.739 | 1.000 |
| (1.0, 2.0] | 1086 | -1.155 | 1.472 | 1.000 |
| (2.0, 5.0] | 2419 | 1.223 | 3.369 | 1.000 |
| (5.0, 10.0] | 1791 | 3.322 | 7.106 | 1.000 |
| (10.0, 1000000000.0] | 748 | 3.311 | 13.679 | 1.000 |

### exact search time (exact_seconds, recorded for searched cells only)

| city | searched_cells | total_seconds | mean_s | median_s | p90_s | max_s | unfinished | unfinished_mean_s |
|---|---|---|---|---|---|---|---|---|
| Jilin | 2051 | 107.1158 | 0.0522 | 0.0036 | 0.0438 | 2.0054 | 16 | 2.0017 |
| Yantai | 1819 | 319.7430 | 0.1758 | 0.0229 | 0.4484 | 2.0071 | 51 | 2.0017 |
| Shanghai | 962 | 527.9535 | 0.5488 | 0.1075 | 2.0018 | 2.0100 | 169 | 2.0025 |
| Hangzhou | 1615 | 1382.9983 | 0.8563 | 0.4214 | 2.0031 | 3.6598 | 481 | 2.0103 |
| Chongqing | 1010 | 236.6219 | 0.2343 | 0.0265 | 0.7366 | 2.0071 | 51 | 2.0023 |
| Pooled | 7457 | 2574.4325 | 0.3452 | 0.0221 | 2.0005 | 3.6598 | 768 | 2.0073 |

### estimated exact-search time that certification avoided (certified cells priced at the mean exact_seconds of searched cells in the same (city, multioption) stratum, multioption capped at 8; fallback multioption-only; `mo only` and `median` columns are sensitivity)

| city | certified_cells | mean_multioption_certified | mean_multioption_searched | searched_seconds_actual | est_seconds_certified_city_x_mo | est_seconds_certified_mo_only | est_seconds_certified_median_by_mo | est_share_saved(city x mo) | est_share_saved(mo only) |
|---|---|---|---|---|---|---|---|---|---|
| Jilin | 716 | 1.873 | 3.853 | 107.116 | 1.503 | 1.661 | 1.202 | 0.014 | 0.015 |
| Yantai | 441 | 2.086 | 6.280 | 319.743 | 2.393 | 3.181 | 1.733 | 0.007 | 0.010 |
| Shanghai | 388 | 1.835 | 7.347 | 527.953 | 2.989 | 3.139 | 1.598 | 0.006 | 0.006 |
| Hangzhou | 472 | 1.428 | 10.266 | 1382.998 | 12.260 | 10.095 | 4.872 | 0.009 | 0.007 |
| Chongqing | 244 | 1.725 | 6.005 | 236.622 | 2.184 | 2.177 | 1.128 | 0.009 | 0.009 |
| Pooled | 2261 | 1.799 | 6.576 | 2574.433 | 21.329 | 20.253 | 10.533 | 0.008 | 0.008 |

Skipped cells (3788, 28.0% of base cells) are skipped because the menu product exceeds 16,384; their search time is unknown and larger than that of searched cells, so the saving attributable to the size skip is not estimable from these files.

Per-cell exact search maximum 3.660 s (time limit appears to be 2 s: unfinished cells stop there). Total searched seconds pooled 2574.4; mean 0.3452 s per searched cell, median 0.0221 s: the exact search is already cheap at H = 20, so the compute saved by the screen is small in absolute terms here (the saving is in the long tail of the larger menus).

