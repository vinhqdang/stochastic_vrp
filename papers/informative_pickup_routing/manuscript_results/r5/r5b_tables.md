# R5b tables: sensitivity (M3), skipped cells (S1/S2), screen timing

Default run: 12 files done, 13524 rows, 13506 base cells, 92 days (08-01..10-31).  skm: 12 files, 11245 rows; cert: 12 files, 2279 rows.  Bootstrap: 10,000 resamples, seed 0, day-cluster unless 'wk7'.


## Sanity: skm / cert vs default file

| file | rows | matched_to_default | unmatched | default_status_not_expected | mismatch_prior_cost | mismatch_multioption | mismatch_routes | mismatch_combined_bound | mismatch_components | mismatch_prior_plan | mismatch_capacity |
|---|---|---|---|---|---|---|---|---|---|---|---|
| skm | 11245 | 11245 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cert | 2279 | 2279 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

| default_rows | default_certified | default_uncertified(searched+skipped) | default_other | skm_rows | cert_rows | rows_in_both_skm_and_cert | default_certified_without_cert_row | default_uncertified_without_skm_row |
|---|---|---|---|---|---|---|---|---|
| 13524 | 2279 | 11245 | 0 | 11245 | 2279 | 0 | 0 | 0 |

Row counts per city: Jilin: default 2824, skm 2094, cert 730; Yantai: default 2886, skm 2445, cert 441; Shanghai: default 2732, skm 2342, cert 390; Hangzhou: default 2814, skm 2342, cert 472; Chongqing: default 2268, skm 2022, cert 246.

Status columns inside the files: {'skm': 11245, 'skm_other_status': 0, 'cert_not_certified': 0}.


## A. Sensitivity of the headline to assumed inputs (M3)

Default run: 12 city/part files done. A variant is used only when all of the same city/part files are done in `manuscript_results/r5/e4/`.

| variant | changed_input | csv_files | done | needed | used |
|---|---|---|---|---|---|
| feelo | transfer fee 2.5 (default 5) | 4 | 0 | 12 | SKIPPED (incomplete) |
| feehi | transfer fee 10 | 12 | 12 | 12 | yes |
| spd15 | speed 15 km/h (default 25) | 0 | 0 | 12 | SKIPPED (incomplete) |
| spd40 | speed 40 km/h | 0 | 0 | 12 | SKIPPED (incomplete) |
| resp4 | response 4 min (default 8) | 0 | 0 | 12 | SKIPPED (incomplete) |
| resp15 | response 15 min | 0 | 0 | 12 | SKIPPED (incomplete) |

Variants used: feehi; skipped as incomplete: feelo, spd15, spd40, resp4, resp15.

Headline per variant: gain per base cell (cost units) and % of prior cost, each variant on its own base cells; day-cluster CI (10,000 resamples, seed 0), wk7 = 7-day block CI of the % statistic.  Contrast = variant minus default on cells that are base in both (join on KEY), in cost units per matched cell and in percentage points of prior cost.  Status = certified / searched (exact search run) / skipped (graph product > 16384); 'status changed' counts cells present in both files (base or not) whose status differs.

| variant | city | base cells | gain/cell [CI] | % prior [CI day] | wk7 CI | cert/searched/skipped % | matched base | contrast gain/cell [CI] | contrast pp [CI] | p | wk7 pp CI | status changed (n, %) | Holm p (pooled) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | Jilin | 2810 | 1.090 [0.135, 2.061] | 2.003 [0.255, 3.743] | [0.127, 3.911] | 25.5/73.0/1.5 |  |  |  |  |  |  |  |
| default | Yantai | 2886 | 1.927 [1.111, 2.731] | 1.484 [0.854, 2.101] | [0.979, 1.992] | 15.3/63.0/21.7 |  |  |  |  |  |  |  |
| default | Shanghai | 2730 | 0.441 [-0.220, 1.092] | 0.148 [-0.074, 0.370] | [-0.130, 0.434] | 14.2/35.2/50.5 |  |  |  |  |  |  |  |
| default | Hangzhou | 2814 | 0.487 [-0.431, 1.397] | 0.230 [-0.205, 0.660] | [-0.088, 0.558] | 16.8/57.4/25.8 |  |  |  |  |  |  |  |
| default | Chongqing | 2266 | -0.511 [-1.379, 0.326] | -0.323 [-0.873, 0.206] | [-0.778, 0.135] | 10.8/44.6/44.7 |  |  |  |  |  |  |  |
| default | Pooled | 13506 | 0.743 [0.391, 1.092] | 0.438 [0.230, 0.647] | [0.238, 0.658] | 16.7/55.2/28.0 |  |  |  |  |  |  |  |
| feehi | Jilin | 2810 | 1.438 [0.534, 2.349] | 2.428 [0.919, 3.912] | [0.393, 4.627] | 25.7/73.4/0.9 | 2810.000 | 0.348 [-0.308, 1.027] | 0.425 [-0.734, 1.621] | 0.4802 | [-0.620, 1.362] | 327 (11.6%) |  |
| feehi | Yantai | 2886 | 1.948 [1.146, 2.759] | 1.434 [0.842, 2.046] | [0.855, 2.002] | 12.7/68.3/19.0 | 2886.000 | 0.020 [-0.622, 0.675] | -0.050 [-0.526, 0.439] | 0.8495 | [-0.528, 0.391] | 321 (11.1%) |  |
| feehi | Shanghai | 2730 | 0.782 [0.039, 1.513] | 0.253 [0.013, 0.489] | [0.055, 0.468] | 15.5/45.1/39.4 | 2730.000 | 0.341 [-0.278, 0.988] | 0.104 [-0.098, 0.317] | 0.3304 | [-0.126, 0.330] | 461 (16.9%) |  |
| feehi | Hangzhou | 2814 | 1.562 [0.682, 2.426] | 0.703 [0.305, 1.095] | [0.302, 1.123] | 18.1/66.3/15.6 | 2814.000 | 1.075 [0.333, 1.829] | 0.473 [0.129, 0.825] | 0.0060 | [0.272, 0.677] | 436 (15.5%) |  |
| feehi | Chongqing | 2266 | 0.487 [-0.506, 1.478] | 0.287 [-0.300, 0.872] | [-0.177, 0.759] | 9.7/50.6/39.7 | 2266.000 | 0.998 [0.190, 1.825] | 0.609 [0.123, 1.104] | 0.0140 | [0.315, 0.860] | 190 (8.4%) |  |
| feehi | Pooled | 13506 | 1.280 [0.884, 1.679] | 0.717 [0.492, 0.939] | [0.439, 0.998] | 16.6/61.3/22.1 | 13506.000 | 0.537 [0.202, 0.869] | 0.279 [0.089, 0.466] | 0.0032 | [0.140, 0.410] | 1735 (12.8%) | 0.0032 |


## B. Cells the exact search skips (S1/S2)

`skm` rows (all uncertified cells, no exact search) joined to the default h20 rows on KEY; default status decides searched vs skipped. Realised gains are holdout gains of the plan (prior cost minus plan cost) per base cell, 0 when the plan is not used. Exact-search gain = `g_searched` of the default file (holdout_gain where changed_mask, else 0).

Joined skm base cells: skipped 3788, searched 7457.

### B1. Skipped cells: LP proposal and paired sample certificate (per skipped base cell)

| city | skipped_cells | lp_status | lp_sec_median | lp_sec_p90 | lp_sec_total | lp_changes_plan_share | lp_gain_per_cell | lp_pct | lp_share_negative | pc_status | pc_adopt_rate | pc_adopted | pc_gain_on_adopted_mean | pc_adopted_share_negative | pc_gain_per_cell | pc_pct | graph_product_median | graph_product_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jilin | 43 | ok:43 | 0.007 | 0.010 | 0.319 | 1.000 | -3.123 | -2.103 | 0.791 | ok:43 | 0.372 | 16 | 3.791 | 0.562 | 1.411 | 0.950 | 36864.000 | 248832 |
| Yantai | 626 | ok:626 | 0.007 | 0.012 | 5.162 | 0.994 | 7.743 | 3.222 | 0.628 | ok:626 | 0.634 | 397 | 9.198 | 0.594 | 5.833 | 2.428 | 248832.000 | 82556485632 |
| Shanghai | 1380 | ok:1380 | 0.007 | 0.012 | 11.294 | 0.998 | 1.149 | 0.286 | 0.716 | ok:1380 | 0.638 | 881 | 1.803 | 0.701 | 1.151 | 0.286 | 279936.000 | 2176782336 |
| Hangzhou | 727 | ok:727 | 0.007 | 0.012 | 5.868 | 0.994 | -0.234 | -0.082 | 0.755 | ok:727 | 0.589 | 428 | -0.245 | 0.741 | -0.144 | -0.051 | 124416.000 | 10319560704 |
| Chongqing | 1012 | ok:1012 | 0.007 | 0.012 | 8.236 | 0.988 | 1.234 | 0.508 | 0.688 | ok:1012 | 0.614 | 621 | 2.642 | 0.649 | 1.621 | 0.668 | 186624.000 | 272097792 |
| Pooled | 3788 | ok:3788 | 0.007 | 0.012 | 30.878 | 0.994 | 1.948 | 0.633 | 0.702 | ok:3788 | 0.619 | 2343 | 2.918 | 0.676 | 1.805 | 0.587 | 186624.000 | 82556485632 |

CIs (day-cluster, seed 0, 10,000 resamples) for the pooled and per-city rows:

| city | skipped | LP gain/cell | LP % prior [day] | LP wk7 | pc gain/cell | pc % prior [day] | pc wk7 |
|---|---|---|---|---|---|---|---|
| Jilin | 43 | -3.123 [-13.299, 7.945] | -2.103 [-10.017, 5.346] | [-7.66, 7.29] | 1.411 [-4.515, 7.995] | 0.950 [-3.295, 5.545] | [-1.83, 6.85] |
| Yantai | 626 | 7.743 [4.393, 10.891] | 3.222 [1.827, 4.562] | [2.01, 4.46] | 5.833 [3.075, 8.386] | 2.428 [1.270, 3.535] | [1.42, 3.40] |
| Shanghai | 1380 | 1.149 [-1.347, 3.679] | 0.286 [-0.338, 0.908] | [-0.17, 0.68] | 1.151 [-0.790, 3.089] | 0.286 [-0.196, 0.760] | [-0.03, 0.57] |
| Hangzhou | 727 | -0.234 [-2.954, 2.347] | -0.082 [-1.039, 0.829] | [-1.02, 0.92] | -0.144 [-2.029, 1.736] | -0.051 [-0.705, 0.623] | [-0.58, 0.50] |
| Chongqing | 1012 | 1.234 [-1.437, 4.012] | 0.508 [-0.599, 1.653] | [-0.53, 1.48] | 1.621 [-0.551, 3.868] | 0.668 [-0.231, 1.581] | [-0.28, 1.46] |
| Pooled | 3788 | 1.948 [0.687, 3.180] | 0.633 [0.226, 1.026] | [0.28, 0.99] | 1.805 [0.782, 2.804] | 0.587 [0.257, 0.907] | [0.33, 0.81] |

### B2. Retained-plan counts (sk_ps_*)

`sk_ps_plans` / `sk_ps_status` are empty in every h20skm file: the chain ran without `--simultaneous` (the run_r5_chain.sh note says it is opt-in), so the retained-plan count and the simultaneous paired search were NOT computed.  The only size information available is `graph_product` (screen graph product, > 16384 = skipped); distribution below.  Rerun skm with `--simultaneous` for S1.

| group | cells | gp_median | gp_p90 | gp_max |
|---|---|---|---|---|
| skipped | 3788 | 186624.000 | 20478873.600 | 82556485632 |
| searched | 7457 | 288.000 | 7776.000 | 16384 |

### B3. Searched cells: LP plan and paired-certificate adoption vs the exact search (per searched base cell)

| city | searched | exact gain/cell [CI] | LP gain/cell [CI] | pc gain/cell [CI] | LP - exact [CI] | p | pc - exact [CI] | p  | LP/exact | pc/exact | pc adopt | adopted neg. | exact changes | LP changes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Jilin | 2051 | 1.493 [0.188, 2.816] | 1.530 [0.212, 2.870] | 1.666 [0.588, 2.708] | 0.037 [-0.075, 0.161] | 0.5401 | 0.173 [-0.458, 0.798] | 0.5797 | 1.02 | 1.12 | 0.63 | 0.68 | 0.90 | 0.94 |
| Yantai | 1819 | 3.058 [1.751, 4.356] | 2.789 [1.469, 4.099] | 2.150 [0.909, 3.382] | -0.269 [-0.560, 0.004] | 0.0538 | -0.908 [-1.537, -0.289] | 0.0036 | 0.91 | 0.70 | 0.66 | 0.68 | 0.95 | 0.96 |
| Shanghai | 962 | 1.251 [-0.634, 3.106] | 1.110 [-0.904, 3.099] | 1.186 [-0.521, 2.870] | -0.141 [-0.696, 0.399] | 0.6121 | -0.065 [-0.889, 0.771] | 0.8783 | 0.89 | 0.95 | 0.72 | 0.72 | 0.90 | 0.98 |
| Hangzhou | 1615 | 0.848 [-0.744, 2.434] | 0.620 [-1.142, 2.362] | 1.055 [-0.433, 2.550] | -0.228 [-0.853, 0.379] | 0.4632 | 0.207 [-0.777, 1.131] | 0.6843 | 0.73 | 1.24 | 0.59 | 0.73 | 0.84 | 0.97 |
| Chongqing | 1010 | -1.146 [-3.091, 0.732] | -1.049 [-2.942, 0.750] | -0.082 [-1.826, 1.607] | 0.097 [-0.368, 0.511] | 0.6377 | 1.064 [0.188, 1.974] | 0.0174 | 0.92 | 0.07 | 0.65 | 0.74 | 0.90 | 0.92 |
| Pooled | 7457 | 1.346 [0.706, 1.977] | 1.237 [0.545, 1.938] | 1.353 [0.760, 1.930] | -0.110 [-0.303, 0.087] | 0.2678 | 0.007 [-0.332, 0.332] | 0.9613 | 0.92 | 1.00 | 0.64 | 0.71 | 0.90 | 0.95 |

pp contrasts (percentage points of prior cost, LP/pc minus exact, [day CI]): Jilin: LP 0.064 [-0.129, 0.273], pc 0.296 [-0.766, 1.384]; Yantai: LP -0.238 [-0.499, 0.004], pc -0.803 [-1.371, -0.256]; Shanghai: LP -0.060 [-0.294, 0.168], pc -0.027 [-0.378, 0.323]; Hangzhou: LP -0.100 [-0.378, 0.163], pc 0.091 [-0.340, 0.495]; Chongqing: LP 0.092 [-0.352, 0.484], pc 1.012 [0.181, 1.902]; Pooled: LP -0.080 [-0.222, 0.063], pc 0.005 [-0.240, 0.240]

### B4. Headline if the skipped cells were handled by the LP plan / by the paired-certificate rule

Default base cells: 13506; skipped base cells in default: 3788; of these without a skm row: 0 (they contribute 0 under both alternatives).

| city | base | skipped | default gain/cell | default % [wk7] | +LP gain/cell | +LP % [wk7] | +pc gain/cell | +pc % [wk7] | LP-default [CI] | pc-default [CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| Jilin | 2810 | 43 | 1.090 [0.135, 2.061] | 2.00 [0.25, 3.74] (0.13, 3.91) | 1.042 [0.071, 2.025] | 1.92 [0.13, 3.67] (-0.13, 3.91) | 1.111 [0.147, 2.091] | 2.04 [0.27, 3.78] (0.10, 3.98) | -0.048 [-0.223, 0.108] | 0.022 [-0.072, 0.112] |
| Yantai | 2886 | 626 | 1.927 [1.111, 2.731] | 1.48 [0.85, 2.10] (0.98, 1.99) | 3.607 [2.450, 4.716] | 2.78 [1.90, 3.62] (1.97, 3.59) | 3.193 [2.115, 4.247] | 2.46 [1.63, 3.25] (1.70, 3.20) | 1.679 [0.923, 2.419] | 1.265 [0.646, 1.889] |
| Shanghai | 2730 | 1380 | 0.441 [-0.220, 1.092] | 0.15 [-0.07, 0.37] (-0.13, 0.43) | 1.022 [-0.411, 2.455] | 0.34 [-0.14, 0.82] (-0.15, 0.80) | 1.023 [-0.195, 2.216] | 0.34 [-0.07, 0.74] (-0.09, 0.76) | 0.581 [-0.689, 1.860] | 0.582 [-0.398, 1.557] |
| Hangzhou | 2814 | 727 | 0.487 [-0.431, 1.397] | 0.23 [-0.20, 0.66] (-0.09, 0.56) | 0.426 [-0.720, 1.572] | 0.20 [-0.34, 0.75] (-0.27, 0.69) | 0.450 [-0.567, 1.508] | 0.21 [-0.27, 0.72] (-0.14, 0.60) | -0.061 [-0.757, 0.613] | -0.037 [-0.520, 0.457] |
| Chongqing | 2266 | 1012 | -0.511 [-1.379, 0.326] | -0.32 [-0.87, 0.21] (-0.78, 0.14) | 0.041 [-1.444, 1.488] | 0.03 [-0.92, 0.93] (-0.85, 0.88) | 0.213 [-1.012, 1.419] | 0.13 [-0.65, 0.89] (-0.59, 0.85) | 0.551 [-0.642, 1.802] | 0.724 [-0.247, 1.728] |
| Pooled | 13506 | 3788 | 0.743 [0.391, 1.092] | 0.44 [0.23, 0.65] (0.24, 0.66) | 1.290 [0.809, 1.763] | 0.76 [0.48, 1.03] (0.43, 1.08) | 1.250 [0.807, 1.677] | 0.74 [0.48, 0.99] (0.46, 1.00) | 0.546 [0.194, 0.885] | 0.506 [0.220, 0.785] |


## C. Screen timing and certified cells

### C1. screen_seconds by status

| status | cells | screen_median_s | screen_p90_s | screen_total_s | screen_mean_s |
|---|---|---|---|---|---|
| certified (cert file) | 2279 | 0.0010 | 0.0264 | 52.9678 | 0.0232 |
| searched (skm file) | 7457 | 0.1135 | 1.3839 | 4297.3803 | 0.5763 |
| skipped (skm file) | 3788 | 3.5567 | 19.3606 | 30257.7877 | 7.9878 |
| all screens | 13524 | 0.1871 | 6.7169 | 34608.1359 | 2.5590 |

### C2. Certified cells: exact search time avoided vs screen time; fitted-regret check (TOL = 1e-9)

`cert_exact_seconds` = wall time of the exact search that the screen made unnecessary (2 s budget per cell); screen time is the same cells' `screen_seconds`.  Last columns: screen time over uncertified (skm) cells and the exact-search time actually spent on searched cells in the default file.

| city | certified_cells | screen_total_s_certified | cert_exact_total_s | ratio_exact_to_screen | screen_total_s_uncertified | default_exact_search_total_s_searched | regret_max | regret_min | regret_violations_gt_TOL | regret_nan |
|---|---|---|---|---|---|---|---|---|---|---|
| Jilin | 730 | 12.9648 | 1.3457 | 0.1038 | 479.8637 | 107.1158 | 0.0000 | 0.0000 | 0 | 0 |
| Yantai | 441 | 5.8958 | 3.5674 | 0.6051 | 2753.7275 | 319.7430 | 0.0000 | 0.0000 | 0 | 0 |
| Shanghai | 390 | 10.9431 | 1.0205 | 0.0933 | 18219.9578 | 527.9535 | 0.0000 | 0.0000 | 0 | 0 |
| Hangzhou | 472 | 17.4148 | 4.7918 | 0.2752 | 4918.7063 | 1382.9983 | 0.0000 | 0.0000 | 0 | 0 |
| Chongqing | 246 | 5.7494 | 2.5285 | 0.4398 | 8182.9128 | 236.6219 | 0.0000 | 0.0000 | 0 | 0 |
| Pooled | 2279 | 52.9678 | 13.2539 | 0.2502 | 34555.1680 | 2574.4325 | 0.0000 | 0.0000 | 0 | 0 |

Violations of cert_exact_regret <= TOL on certified cells: 0 of 2279 (NaN: 0; max 0.000e+00; min 0.000e+00).

### C3. graph_product by status

| status | cells | gp_min | gp_p25 | gp_median | gp_p75 | gp_p90 | gp_max | share_gt_16384 | gp_le_100_share |
|---|---|---|---|---|---|---|---|---|---|
| certified | 2279 | 1 | 2.000 | 3.000 | 8.000 | 24.000 | 7776 | 0.000 | 0.972 |
| searched | 7457 | 2 | 27.000 | 288.000 | 2592.000 | 7776.000 | 16384 | 0.000 | 0.384 |
| skipped | 3788 | 17496 | 46656.000 | 186624.000 | 1492992.000 | 20478873.600 | 82556485632 | 1.000 | 0.000 |
