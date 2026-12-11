# R6 tables: sensitivity (M2), splits by design (M2), operating curve (S2), pipeline time budget (M1)

Default run: 12 files done, 13524 rows, 13506 base cells, 92 days (08-01..10-31).  skm: 11245 rows; cert: 2279 rows.  Bootstrap: 10,000 resamples, seed 0, day-cluster unless stated.


## Sanity: skm / cert rows vs default file (join on KEY)

| file | rows | matched_to_default | unmatched | dup_keys | default_status_not_expected | mismatch_prior_cost | mismatch_multioption | mismatch_routes | mismatch_combined_bound | mismatch_components | mismatch_prior_plan | mismatch_capacity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| skm | 11245 | 11245 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cert | 2279 | 2279 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Default rows 13524 (duplicate KEYs: 0); rows in both skm and cert: 0; default uncertified without skm row: 0; default certified without cert row: 0.


## A. Sensitivity of the headline to assumed inputs (R5 and R6 variants)

| variant | changed_input | source | csv_files | done | needed | used |
|---|---|---|---|---|---|---|
| feelo | transfer fee 2.5 (default 5) | r5 | 12 | 12 | 12 | yes |
| feehi | transfer fee 10 | r5 | 12 | 12 | 12 | yes |
| spd15 | speed 15 km/h (default 25) | r5 | 12 | 12 | 12 | yes |
| spd40 | speed 40 km/h | r5 | 12 | 12 | 12 | yes |
| resp4 | response 4 min (default 8) | r5 | 12 | 12 | 12 | yes |
| resp15 | response 15 min | r5 | 12 | 12 | 12 | yes |
| bayrnd | bays at random places (default: next to first stops) | r6 | 8 | 6 | 12 | SKIPPED (incomplete) |
| emghi | emergency unloading fee 80 (default 50) | r6 | 0 | 0 | 12 | SKIPPED (incomplete) |
| kmhi | price per km 0.20 (default 0.10) | r6 | 0 | 0 | 12 | SKIPPED (incomplete) |
| emglo | emergency unloading fee 20 (default 50) | r6 | 0 | 0 | 12 | SKIPPED (incomplete) |

Variants used: feelo, feehi, spd15, spd40, resp4, resp15; skipped as incomplete: bayrnd, emghi, kmhi, emglo.

Per variant and city: gain per base cell (cost units; never-change = 0) and % of prior cost, day-cluster CI (10,000 resamples, seed 0), wk7 = 7-day block CI of the % statistic.  Contrast = variant minus default on cells that are base in both (join on KEY), in cost units per matched cell and in percentage points of prior cost (each cell's own prior cost; cost-scale variants change prior cost by design); status changed = cells present in both files whose certified/searched/skipped status differs.

| variant | city | base cells | gain/cell [CI] | % prior [CI day] | wk7 CI | cert/searched/skipped % | matched base | contrast gain/cell [CI] | contrast pp [CI] | p | wk7 pp CI | status changed (n, %) | Holm p (pooled) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | Jilin | 2810 | 1.090 [0.135, 2.061] | 2.003 [0.255, 3.743] | [0.127, 3.911] | 25.5/73.0/1.5 |  |  |  |  |  |  |  |
| default | Yantai | 2886 | 1.927 [1.111, 2.731] | 1.484 [0.854, 2.101] | [0.979, 1.992] | 15.3/63.0/21.7 |  |  |  |  |  |  |  |
| default | Shanghai | 2730 | 0.441 [-0.220, 1.092] | 0.148 [-0.074, 0.370] | [-0.130, 0.434] | 14.2/35.2/50.5 |  |  |  |  |  |  |  |
| default | Hangzhou | 2814 | 0.487 [-0.431, 1.397] | 0.230 [-0.205, 0.660] | [-0.088, 0.558] | 16.8/57.4/25.8 |  |  |  |  |  |  |  |
| default | Chongqing | 2266 | -0.511 [-1.379, 0.326] | -0.323 [-0.873, 0.206] | [-0.778, 0.135] | 10.8/44.6/44.7 |  |  |  |  |  |  |  |
| default | Pooled | 13506 | 0.743 [0.391, 1.092] | 0.438 [0.230, 0.647] | [0.238, 0.658] | 16.7/55.2/28.0 |  |  |  |  |  |  |  |
| feelo | Jilin | 2810 | 0.643 [-0.270, 1.560] | 1.271 [-0.536, 3.022] | [-0.263, 3.141] | 29.0/69.3/1.8 | 2810.000 | -0.447 [-1.072, 0.169] | -0.732 [-1.887, 0.430] | 0.2226 | [-1.568, 0.133] | 263 (9.3%) |  |
| feelo | Yantai | 2886 | 1.409 [0.671, 2.142] | 1.136 [0.542, 1.736] | [0.659, 1.638] | 17.8/59.9/22.3 | 2886.000 | -0.519 [-1.007, -0.021] | -0.347 [-0.729, 0.040] | 0.0782 | [-0.661, -0.044] | 146 (5.1%) |  |
| feelo | Shanghai | 2730 | 0.173 [-0.385, 0.742] | 0.060 [-0.133, 0.257] | [-0.094, 0.242] | 14.4/31.7/53.8 | 2730.000 | -0.268 [-0.751, 0.231] | -0.089 [-0.253, 0.080] | 0.2958 | [-0.270, 0.107] | 202 (7.4%) |  |
| feelo | Hangzhou | 2814 | 0.415 [-0.447, 1.257] | 0.202 [-0.220, 0.611] | [-0.192, 0.549] | 17.8/53.8/28.4 | 2814.000 | -0.072 [-0.562, 0.406] | -0.028 [-0.262, 0.198] | 0.8181 | [-0.225, 0.144] | 161 (5.7%) |  |
| feelo | Chongqing | 2266 | -0.255 [-1.058, 0.502] | -0.168 [-0.693, 0.330] | [-0.600, 0.257] | 10.9/42.9/46.2 | 2266.000 | 0.256 [-0.154, 0.669] | 0.155 [-0.108, 0.416] | 0.2512 | [-0.066, 0.354] | 79 (3.5%) |  |
| feelo | Pooled | 13506 | 0.513 [0.178, 0.846] | 0.314 [0.108, 0.515] | [0.126, 0.542] | 18.3/52.0/29.7 | 13506.000 | -0.230 [-0.454, 0.000] | -0.124 [-0.260, 0.011] | 0.0724 | [-0.204, -0.044] | 851 (6.3%) | 0.3620 |
| feehi | Jilin | 2810 | 1.438 [0.534, 2.349] | 2.428 [0.919, 3.912] | [0.393, 4.627] | 25.7/73.4/0.9 | 2810.000 | 0.348 [-0.308, 1.027] | 0.425 [-0.734, 1.621] | 0.4802 | [-0.620, 1.362] | 327 (11.6%) |  |
| feehi | Yantai | 2886 | 1.948 [1.146, 2.759] | 1.434 [0.842, 2.046] | [0.855, 2.002] | 12.7/68.3/19.0 | 2886.000 | 0.020 [-0.622, 0.675] | -0.050 [-0.526, 0.439] | 0.8495 | [-0.528, 0.391] | 321 (11.1%) |  |
| feehi | Shanghai | 2730 | 0.782 [0.039, 1.513] | 0.253 [0.013, 0.489] | [0.055, 0.468] | 15.5/45.1/39.4 | 2730.000 | 0.341 [-0.278, 0.988] | 0.104 [-0.098, 0.317] | 0.3304 | [-0.126, 0.330] | 461 (16.9%) |  |
| feehi | Hangzhou | 2814 | 1.562 [0.682, 2.426] | 0.703 [0.305, 1.095] | [0.302, 1.123] | 18.1/66.3/15.6 | 2814.000 | 1.075 [0.333, 1.829] | 0.473 [0.129, 0.825] | 0.0060 | [0.272, 0.677] | 436 (15.5%) |  |
| feehi | Chongqing | 2266 | 0.487 [-0.506, 1.478] | 0.287 [-0.300, 0.872] | [-0.177, 0.759] | 9.7/50.6/39.7 | 2266.000 | 0.998 [0.190, 1.825] | 0.609 [0.123, 1.104] | 0.0140 | [0.315, 0.860] | 190 (8.4%) |  |
| feehi | Pooled | 13506 | 1.280 [0.884, 1.679] | 0.717 [0.492, 0.939] | [0.439, 0.998] | 16.6/61.3/22.1 | 13506.000 | 0.537 [0.202, 0.869] | 0.279 [0.089, 0.466] | 0.0032 | [0.140, 0.410] | 1735 (12.8%) | 0.0192 |
| spd15 | Jilin | 2810 | 0.927 [-0.063, 1.937] | 1.699 [-0.114, 3.500] | [-0.421, 3.932] | 25.5/73.8/0.7 | 2810.000 | -0.162 [-0.449, 0.140] | -0.304 [-0.829, 0.245] | 0.2672 | [-0.829, 0.262] | 85 (3.0%) |  |
| spd15 | Yantai | 2882 | 2.252 [1.289, 3.155] | 1.703 [0.972, 2.391] | [0.907, 2.444] | 19.7/73.8/6.6 | 2882.000 | 0.322 [-0.536, 1.110] | 0.220 [-0.421, 0.819] | 0.4788 | [-0.380, 0.769] | 591 (20.5%) |  |
| spd15 | Shanghai | 2712 | 0.621 [-0.145, 1.396] | 0.206 [-0.048, 0.464] | [-0.083, 0.487] | 14.6/45.1/40.3 | 2712.000 | 0.177 [-0.304, 0.657] | 0.058 [-0.103, 0.218] | 0.4660 | [-0.082, 0.197] | 317 (11.7%) |  |
| spd15 | Hangzhou | 2808 | 0.292 [-0.564, 1.163] | 0.138 [-0.268, 0.548] | [-0.185, 0.466] | 18.8/67.3/13.8 | 2808.000 | -0.205 [-1.017, 0.600] | -0.097 [-0.480, 0.283] | 0.6237 | [-0.404, 0.204] | 415 (14.8%) |  |
| spd15 | Chongqing | 2262 | -0.482 [-1.417, 0.423] | -0.300 [-0.887, 0.261] | [-0.902, 0.313] | 10.7/66.2/23.0 | 2262.000 | 0.030 [-0.601, 0.670] | 0.023 [-0.375, 0.420] | 0.9073 | [-0.344, 0.388] | 520 (23.0%) |  |
| spd15 | Pooled | 13474 | 0.780 [0.439, 1.126] | 0.455 [0.256, 0.659] | [0.230, 0.710] | 18.2/65.4/16.4 | 13474.000 | 0.033 [-0.269, 0.325] | 0.016 [-0.161, 0.187] | 0.8489 | [-0.081, 0.118] | 1928 (14.3%) | 1.0000 |
| spd40 | Jilin | 2810 | 1.284 [0.304, 2.269] | 2.369 [0.579, 4.115] | [0.709, 4.216] | 25.3/72.9/1.9 | 2810.000 | 0.194 [-0.005, 0.415] | 0.366 [0.001, 0.759] | 0.0494 | [-0.047, 0.873] | 41 (1.5%) |  |
| spd40 | Yantai | 2886 | 1.708 [0.881, 2.533] | 1.325 [0.683, 1.963] | [0.795, 1.784] | 14.7/58.9/26.4 | 2886.000 | -0.219 [-0.652, 0.236] | -0.159 [-0.489, 0.190] | 0.3594 | [-0.560, 0.230] | 208 (7.2%) |  |
| spd40 | Shanghai | 2730 | 0.445 [-0.155, 1.051] | 0.150 [-0.052, 0.355] | [-0.090, 0.399] | 14.2/34.2/51.5 | 2730.000 | 0.004 [-0.141, 0.153] | 0.001 [-0.048, 0.052] | 0.9603 | [-0.046, 0.057] | 41 (1.5%) |  |
| spd40 | Hangzhou | 2814 | 0.004 [-0.598, 0.591] | 0.002 [-0.286, 0.281] | [-0.223, 0.241] | 16.8/34.9/48.3 | 2814.000 | -0.483 [-1.159, 0.182] | -0.229 [-0.550, 0.086] | 0.1614 | [-0.466, 0.010] | 646 (23.0%) |  |
| spd40 | Chongqing | 2266 | -0.434 [-1.267, 0.353] | -0.274 [-0.799, 0.225] | [-0.770, 0.238] | 10.5/44.0/45.5 | 2266.000 | 0.077 [-0.245, 0.342] | 0.048 [-0.157, 0.215] | 0.5721 | [-0.162, 0.209] | 33 (1.5%) |  |
| spd40 | Pooled | 13506 | 0.650 [0.344, 0.954] | 0.384 [0.204, 0.566] | [0.250, 0.538] | 16.5/49.3/34.1 | 13506.000 | -0.093 [-0.287, 0.097] | -0.054 [-0.169, 0.058] | 0.3490 | [-0.154, 0.044] | 969 (7.2%) | 1.0000 |
| resp4 | Jilin | 2810 | 0.945 [0.012, 1.877] | 1.686 [0.021, 3.342] | [-0.545, 3.773] | 29.5/70.5/0.0 | 2810.000 | -0.144 [-0.603, 0.320] | -0.317 [-1.121, 0.531] | 0.4532 | [-0.987, 0.421] | 208 (7.4%) |  |
| resp4 | Yantai | 2886 | 1.738 [0.888, 2.546] | 1.268 [0.649, 1.869] | [0.692, 1.830] | 30.1/69.9/0.0 | 2886.000 | -0.190 [-1.132, 0.753] | -0.215 [-0.908, 0.492] | 0.5491 | [-0.859, 0.435] | 1031 (35.7%) |  |
| resp4 | Shanghai | 2730 | 0.743 [-0.299, 1.760] | 0.244 [-0.098, 0.575] | [-0.163, 0.594] | 16.8/72.9/10.3 | 2730.000 | 0.302 [-0.671, 1.284] | 0.095 [-0.225, 0.413] | 0.5585 | [-0.215, 0.407] | 1164 (42.6%) |  |
| resp4 | Hangzhou | 2814 | 0.732 [-0.341, 1.824] | 0.330 [-0.157, 0.821] | [-0.083, 0.740] | 25.3/74.3/0.4 | 2814.000 | 0.245 [-0.894, 1.370] | 0.100 [-0.424, 0.617] | 0.7155 | [-0.394, 0.602] | 938 (33.3%) |  |
| resp4 | Chongqing | 2266 | 0.192 [-0.872, 1.249] | 0.115 [-0.520, 0.744] | [-0.354, 0.521] | 15.9/75.3/8.8 | 2266.000 | 0.703 [-0.371, 1.786] | 0.437 [-0.214, 1.098] | 0.1836 | [-0.216, 1.073] | 921 (40.6%) |  |
| resp4 | Pooled | 13506 | 0.903 [0.524, 1.279] | 0.510 [0.296, 0.723] | [0.237, 0.778] | 23.9/72.4/3.7 | 13506.000 | 0.160 [-0.275, 0.580] | 0.073 [-0.175, 0.313] | 0.5669 | [-0.191, 0.328] | 4262 (31.5%) | 1.0000 |
| resp15 | Jilin | 2810 | 1.242 [0.282, 2.216] | 2.304 [0.529, 4.047] | [0.480, 4.233] | 25.6/72.5/1.9 | 2810.000 | 0.153 [0.014, 0.305] | 0.301 [0.045, 0.581] | 0.0218 | [0.022, 0.593] | 19 (0.7%) |  |
| resp15 | Yantai | 2886 | 2.105 [1.275, 2.935] | 1.637 [0.990, 2.284] | [1.040, 2.183] | 14.9/58.0/27.1 | 2886.000 | 0.177 [-0.281, 0.671] | 0.153 [-0.198, 0.534] | 0.4038 | [-0.291, 0.603] | 216 (7.5%) |  |
| resp15 | Shanghai | 2730 | 0.432 [-0.166, 1.041] | 0.146 [-0.056, 0.353] | [-0.097, 0.402] | 14.1/34.4/51.5 | 2730.000 | -0.009 [-0.139, 0.126] | -0.003 [-0.047, 0.042] | 0.8921 | [-0.049, 0.052] | 32 (1.2%) |  |
| resp15 | Hangzhou | 2814 | -0.202 [-0.770, 0.337] | -0.097 [-0.371, 0.160] | [-0.341, 0.140] | 16.5/31.7/51.8 | 2814.000 | -0.689 [-1.407, 0.016] | -0.327 [-0.669, 0.006] | 0.0552 | [-0.653, -0.037] | 735 (26.1%) |  |
| resp15 | Chongqing | 2266 | -0.429 [-1.273, 0.371] | -0.272 [-0.803, 0.236] | [-0.772, 0.243] | 10.6/44.3/45.1 | 2266.000 | 0.082 [-0.247, 0.357] | 0.051 [-0.159, 0.223] | 0.5685 | [-0.157, 0.206] | 18 (0.8%) |  |
| resp15 | Pooled | 13506 | 0.681 [0.375, 0.988] | 0.404 [0.222, 0.588] | [0.255, 0.576] | 16.6/48.5/34.9 | 13506.000 | -0.062 [-0.256, 0.133] | -0.034 [-0.148, 0.081] | 0.5591 | [-0.122, 0.051] | 1020 (7.5%) | 1.0000 |

### A-pooled. All sensitivity variants, pooled over cities (one table)

| variant | changed input | run | base cells | gain/cell [day CI] | % prior [day CI] | wk7 CI | contrast pp vs default [CI] | p | Holm p | status changed % |
|---|---|---|---|---|---|---|---|---|---|---|
| default | default | r3 | 13506 | 0.74 [0.39, 1.09] | 0.44 [0.23, 0.65] | [0.24, 0.66] |  |  |  |  |
| feelo | transfer fee 2.5 (default 5) | r5 | 13506 | 0.51 [0.18, 0.85] | 0.31 [0.11, 0.52] | [0.13, 0.54] | -0.12 [-0.26, 0.01] | 0.0724 | 0.3620 | 6.3 |
| feehi | transfer fee 10 | r5 | 13506 | 1.28 [0.88, 1.68] | 0.72 [0.49, 0.94] | [0.44, 1.00] | 0.28 [0.09, 0.47] | 0.0032 | 0.0192 | 12.8 |
| spd15 | speed 15 km/h (default 25) | r5 | 13474 | 0.78 [0.44, 1.13] | 0.46 [0.26, 0.66] | [0.23, 0.71] | 0.02 [-0.16, 0.19] | 0.8489 | 1.0000 | 14.3 |
| spd40 | speed 40 km/h | r5 | 13506 | 0.65 [0.34, 0.95] | 0.38 [0.20, 0.57] | [0.25, 0.54] | -0.05 [-0.17, 0.06] | 0.3490 | 1.0000 | 7.2 |
| resp4 | response 4 min (default 8) | r5 | 13506 | 0.90 [0.52, 1.28] | 0.51 [0.30, 0.72] | [0.24, 0.78] | 0.07 [-0.17, 0.31] | 0.5669 | 1.0000 | 31.5 |
| resp15 | response 15 min | r5 | 13506 | 0.68 [0.38, 0.99] | 0.40 [0.22, 0.59] | [0.26, 0.58] | -0.03 [-0.15, 0.08] | 0.5591 | 1.0000 | 7.5 |

Not in the table because incomplete: bayrnd, emghi, kmhi, emglo.

Share of matched cells whose prior cost differs from the default (expected 0 unless the variant changes cost inputs): feelo 90.3%; feehi 85.4%; spd15 38.2%; spd40 23.6%; resp4 55.2%; resp15 21.4%.


## B. Splits of the default headline by fleet size and window design (M2, no rerun)

Design columns of the cell files (run_r2_snapshots.py): `standbys` = number of standby vehicles in the fleet (2 or 4; the same snapshot appears once per value); `strict_open` = whether pickup opening windows are enforced: 0 = closing deadline only (a pickup can be served any time from planning: `opening = planning`), 1 = both opening and closing windows (`opening = job.opened`; menus are built with `strict_open` in `reorder_menu_idx`).  Statistics on base cells of the default run (H = 20, p50); contrasts use the same day resampling for both levels (no matching of cells is needed or used; level 2 minus level 1).

### B1. Gain by level (gain per base cell, % of prior cost; day-cluster CI, wk7 = 7-day-block CI of the %)

| split | level | city | base cells | gain/cell [CI] | % prior [CI day] | wk7 CI |
|---|---|---|---|---|---|---|
| standbys | 2 | Jilin | 1405 | 0.793 [-0.184, 1.806] | 1.43 [-0.34, 3.21] | [-0.38, 3.38] |
| standbys | 4 | Jilin | 1405 | 1.387 [0.373, 2.412] | 2.59 [0.70, 4.47] | [0.44, 4.66] |
| standbys | 2 | Yantai | 1443 | 1.749 [0.880, 2.596] | 1.32 [0.66, 1.97] | [0.80, 1.90] |
| standbys | 4 | Yantai | 1443 | 2.106 [1.157, 3.062] | 1.65 [0.91, 2.39] | [1.01, 2.24] |
| standbys | 2 | Shanghai | 1365 | 0.402 [-0.299, 1.098] | 0.13 [-0.10, 0.37] | [-0.15, 0.42] |
| standbys | 4 | Shanghai | 1365 | 0.480 [-0.233, 1.191] | 0.16 [-0.08, 0.41] | [-0.13, 0.46] |
| standbys | 2 | Hangzhou | 1407 | 0.492 [-0.520, 1.478] | 0.23 [-0.24, 0.68] | [-0.15, 0.66] |
| standbys | 4 | Hangzhou | 1407 | 0.481 [-0.593, 1.571] | 0.23 [-0.29, 0.77] | [-0.19, 0.65] |
| standbys | 2 | Chongqing | 1133 | -0.265 [-1.352, 0.769] | -0.16 [-0.81, 0.46] | [-0.74, 0.45] |
| standbys | 4 | Chongqing | 1133 | -0.757 [-1.683, 0.113] | -0.51 [-1.13, 0.08] | [-0.89, -0.11] |
| standbys | 2 | Pooled | 6753 | 0.678 [0.290, 1.066] | 0.39 [0.17, 0.61] | [0.17, 0.63] |
| standbys | 4 | Pooled | 6753 | 0.809 [0.412, 1.203] | 0.49 [0.25, 0.73] | [0.26, 0.73] |
| strict_open | 0 (closing only) | Jilin | 1726 | 1.250 [0.222, 2.313] | 2.35 [0.43, 4.28] | [0.12, 4.60] |
| strict_open | 1 (opening+closing) | Jilin | 1084 | 0.835 [-0.276, 1.960] | 1.48 [-0.48, 3.44] | [-0.20, 3.30] |
| strict_open | 0 (closing only) | Yantai | 1782 | 1.735 [0.830, 2.627] | 1.43 [0.68, 2.17] | [0.82, 2.16] |
| strict_open | 1 (opening+closing) | Yantai | 1104 | 2.238 [1.056, 3.381] | 1.56 [0.74, 2.35] | [0.78, 2.21] |
| strict_open | 0 (closing only) | Shanghai | 1636 | 0.553 [-0.197, 1.303] | 0.21 [-0.07, 0.49] | [-0.14, 0.57] |
| strict_open | 1 (opening+closing) | Shanghai | 1094 | 0.274 [-0.683, 1.247] | 0.08 [-0.20, 0.37] | [-0.20, 0.36] |
| strict_open | 0 (closing only) | Hangzhou | 1710 | 0.477 [-0.398, 1.338] | 0.26 [-0.22, 0.73] | [-0.16, 0.76] |
| strict_open | 1 (opening+closing) | Hangzhou | 1104 | 0.503 [-0.678, 1.674] | 0.20 [-0.26, 0.65] | [-0.13, 0.54] |
| strict_open | 0 (closing only) | Chongqing | 1224 | -0.284 [-1.288, 0.706] | -0.19 [-0.85, 0.47] | [-0.78, 0.34] |
| strict_open | 1 (opening+closing) | Chongqing | 1042 | -0.777 [-1.654, 0.094] | -0.47 [-1.00, 0.06] | [-0.94, 0.00] |
| strict_open | 0 (closing only) | Pooled | 8078 | 0.820 [0.431, 1.196] | 0.53 [0.28, 0.78] | [0.22, 0.86] |
| strict_open | 1 (opening+closing) | Pooled | 5428 | 0.630 [0.181, 1.078] | 0.33 [0.09, 0.56] | [0.19, 0.49] |
| 2x2 | standbys=2 x strict_open=0 | Jilin | 863 | 1.069 [0.007, 2.172] | 1.98 [0.01, 3.93] | [-0.22, 4.19] |
| 2x2 | standbys=2 x strict_open=1 | Jilin | 542 | 0.353 [-0.822, 1.508] | 0.62 [-1.44, 2.62] | [-1.23, 2.59] |
| 2x2 | standbys=4 x strict_open=0 | Jilin | 863 | 1.430 [0.336, 2.557] | 2.75 [0.66, 4.84] | [0.33, 5.16] |
| 2x2 | standbys=4 x strict_open=1 | Jilin | 542 | 1.317 [0.129, 2.498] | 2.36 [0.24, 4.45] | [0.42, 4.31] |
| 2x2 | standbys=2 x strict_open=0 | Yantai | 891 | 1.463 [0.522, 2.375] | 1.18 [0.42, 1.93] | [0.45, 2.03] |
| 2x2 | standbys=2 x strict_open=1 | Yantai | 552 | 2.210 [0.847, 3.554] | 1.51 [0.58, 2.42] | [0.75, 2.31] |
| 2x2 | standbys=4 x strict_open=0 | Yantai | 891 | 2.008 [0.962, 3.060] | 1.68 [0.80, 2.56] | [0.99, 2.42] |
| 2x2 | standbys=4 x strict_open=1 | Yantai | 552 | 2.265 [0.953, 3.602] | 1.61 [0.69, 2.52] | [0.66, 2.34] |
| 2x2 | standbys=2 x strict_open=0 | Shanghai | 818 | 0.558 [-0.214, 1.323] | 0.20 [-0.08, 0.49] | [-0.17, 0.59] |
| 2x2 | standbys=2 x strict_open=1 | Shanghai | 547 | 0.169 [-0.932, 1.290] | 0.05 [-0.27, 0.37] | [-0.24, 0.33] |
| 2x2 | standbys=4 x strict_open=0 | Shanghai | 818 | 0.548 [-0.259, 1.349] | 0.21 [-0.10, 0.51] | [-0.14, 0.56] |
| 2x2 | standbys=4 x strict_open=1 | Shanghai | 547 | 0.379 [-0.700, 1.461] | 0.11 [-0.21, 0.43] | [-0.22, 0.45] |
| 2x2 | standbys=2 x strict_open=0 | Hangzhou | 855 | 0.557 [-0.391, 1.472] | 0.30 [-0.21, 0.78] | [-0.15, 0.85] |
| 2x2 | standbys=2 x strict_open=1 | Hangzhou | 552 | 0.393 [-0.914, 1.678] | 0.15 [-0.35, 0.63] | [-0.23, 0.57] |
| 2x2 | standbys=4 x strict_open=0 | Hangzhou | 855 | 0.397 [-0.648, 1.433] | 0.22 [-0.36, 0.81] | [-0.34, 0.79] |
| 2x2 | standbys=4 x strict_open=1 | Hangzhou | 552 | 0.612 [-0.789, 2.049] | 0.25 [-0.32, 0.82] | [-0.22, 0.75] |
| 2x2 | standbys=2 x strict_open=0 | Chongqing | 612 | 0.035 [-1.160, 1.224] | 0.02 [-0.72, 0.77] | [-0.66, 0.65] |
| 2x2 | standbys=2 x strict_open=1 | Chongqing | 521 | -0.617 [-1.765, 0.487] | -0.35 [-1.00, 0.28] | [-0.97, 0.35] |
| 2x2 | standbys=4 x strict_open=0 | Chongqing | 612 | -0.603 [-1.661, 0.398] | -0.42 [-1.17, 0.27] | [-0.94, 0.05] |
| 2x2 | standbys=4 x strict_open=1 | Chongqing | 521 | -0.937 [-1.932, 0.056] | -0.60 [-1.22, 0.03] | [-1.10, -0.11] |
| 2x2 | standbys=2 x strict_open=0 | Pooled | 4039 | 0.787 [0.367, 1.192] | 0.50 [0.23, 0.76] | [0.17, 0.85] |
| 2x2 | standbys=2 x strict_open=1 | Pooled | 2714 | 0.515 [-0.012, 1.057] | 0.26 [-0.01, 0.53] | [0.05, 0.48] |
| 2x2 | standbys=4 x strict_open=0 | Pooled | 4039 | 0.852 [0.411, 1.271] | 0.57 [0.27, 0.85] | [0.24, 0.90] |
| 2x2 | standbys=4 x strict_open=1 | Pooled | 2714 | 0.745 [0.230, 1.261] | 0.40 [0.12, 0.67] | [0.21, 0.58] |

### B2. Contrasts between levels (level 2 minus level 1; per matched-free base cell in cost units and in pp of prior cost)

| split | contrast | city | cells a/b | per cell [CI] | p | pp [CI] | p  | wk7 pp CI |
|---|---|---|---|---|---|---|---|---|
| standbys | 4 minus 2 | Jilin | 1405/1405 | 0.594 [-0.022, 1.208] | 0.0606 | 1.159 [0.021, 2.330] | 0.0462 | [-0.104, 2.509] |
| strict_open | 1 minus 0 | Jilin | 1726/1084 | -0.415 [-1.406, 0.593] | 0.4138 | -0.878 [-2.680, 0.945] | 0.3446 | [-2.441, 0.801] |
| standbys given strict_open=0 | 4 minus 2 | Jilin | 863/863 | 0.361 [-0.289, 1.004] | 0.2826 | 0.768 [-0.440, 1.998] | 0.2202 | [-0.411, 1.984] |
| standbys given strict_open=1 | 4 minus 2 | Jilin | 542/542 | 0.964 [0.243, 1.691] | 0.0088 | 1.748 [0.467, 3.050] | 0.0072 | [0.188, 3.477] |
| strict_open given standbys=2 | 1 minus 0 | Jilin | 863/542 | -0.716 [-1.758, 0.337] | 0.1838 | -1.362 [-3.213, 0.538] | 0.1560 | [-3.112, 0.512] |
| strict_open given standbys=4 | 1 minus 0 | Jilin | 863/542 | -0.113 [-1.155, 0.939] | 0.8317 | -0.383 [-2.297, 1.543] | 0.6935 | [-1.905, 1.232] |
| interaction | (strict 1-0 at standbys 4) minus (strict 1-0 at standbys 2) | Jilin | 863/542 | 0.603 [0.007, 1.209] | 0.0482 | 0.980 [-0.092, 2.060] | 0.0754 |  |
| standbys | 4 minus 2 | Yantai | 1443/1443 | 0.357 [-0.449, 1.163] | 0.3810 | 0.328 [-0.295, 0.943] | 0.3004 | [-0.296, 0.913] |
| strict_open | 1 minus 0 | Yantai | 1782/1104 | 0.502 [-0.773, 1.739] | 0.4258 | 0.132 [-0.806, 1.045] | 0.7849 | [-0.875, 1.058] |
| standbys given strict_open=0 | 4 minus 2 | Yantai | 891/891 | 0.545 [-0.313, 1.411] | 0.2082 | 0.498 [-0.212, 1.202] | 0.1642 | [-0.188, 1.147] |
| standbys given strict_open=1 | 4 minus 2 | Yantai | 552/552 | 0.055 [-1.226, 1.362] | 0.9397 | 0.094 [-0.798, 0.989] | 0.8499 | [-0.714, 0.795] |
| strict_open given standbys=2 | 1 minus 0 | Yantai | 891/552 | 0.748 [-0.692, 2.192] | 0.3106 | 0.331 [-0.706, 1.359] | 0.5351 | [-0.794, 1.445] |
| strict_open given standbys=4 | 1 minus 0 | Yantai | 891/552 | 0.257 [-1.174, 1.645] | 0.7247 | -0.074 [-1.160, 0.976] | 0.8869 | [-1.071, 0.813] |
| interaction | (strict 1-0 at standbys 4) minus (strict 1-0 at standbys 2) | Yantai | 891/552 | -0.490 [-1.854, 0.882] | 0.4772 | -0.404 [-1.402, 0.598] | 0.4152 |  |
| standbys | 4 minus 2 | Shanghai | 1365/1365 | 0.078 [-0.451, 0.635] | 0.8031 | 0.032 [-0.149, 0.218] | 0.7621 | [-0.121, 0.186] |
| strict_open | 1 minus 0 | Shanghai | 1636/1094 | -0.279 [-1.372, 0.786] | 0.6203 | -0.126 [-0.479, 0.224] | 0.4916 | [-0.463, 0.179] |
| standbys given strict_open=0 | 4 minus 2 | Shanghai | 818/818 | -0.010 [-0.483, 0.462] | 0.9661 | 0.004 [-0.176, 0.180] | 0.9711 | [-0.120, 0.184] |
| standbys given strict_open=1 | 4 minus 2 | Shanghai | 547/547 | 0.210 [-0.804, 1.238] | 0.7103 | 0.064 [-0.233, 0.366] | 0.6951 | [-0.222, 0.360] |
| strict_open given standbys=2 | 1 minus 0 | Shanghai | 818/547 | -0.389 [-1.608, 0.817] | 0.5511 | -0.156 [-0.536, 0.222] | 0.4448 | [-0.519, 0.212] |
| strict_open given standbys=4 | 1 minus 0 | Shanghai | 818/547 | -0.169 [-1.353, 0.997] | 0.7783 | -0.095 [-0.481, 0.287] | 0.6317 | [-0.478, 0.249] |
| interaction | (strict 1-0 at standbys 4) minus (strict 1-0 at standbys 2) | Shanghai | 818/547 | 0.220 [-0.830, 1.234] | 0.6815 | 0.061 [-0.257, 0.370] | 0.7055 |  |
| standbys | 4 minus 2 | Hangzhou | 1407/1407 | -0.011 [-0.990, 0.982] | 0.9843 | 0.008 [-0.459, 0.482] | 0.9745 | [-0.525, 0.540] |
| strict_open | 1 minus 0 | Hangzhou | 1710/1104 | 0.026 [-0.844, 0.871] | 0.9385 | -0.065 [-0.446, 0.297] | 0.7427 | [-0.617, 0.385] |
| standbys given strict_open=0 | 4 minus 2 | Hangzhou | 855/855 | -0.160 [-1.062, 0.734] | 0.7339 | -0.073 [-0.567, 0.419] | 0.7795 | [-0.624, 0.426] |
| standbys given strict_open=1 | 4 minus 2 | Hangzhou | 552/552 | 0.220 [-1.140, 1.580] | 0.7565 | 0.098 [-0.431, 0.629] | 0.7289 | [-0.460, 0.712] |
| strict_open given standbys=2 | 1 minus 0 | Hangzhou | 855/552 | -0.164 [-1.036, 0.688] | 0.7181 | -0.148 [-0.504, 0.197] | 0.4152 | [-0.615, 0.232] |
| strict_open given standbys=4 | 1 minus 0 | Hangzhou | 855/552 | 0.215 [-0.927, 1.306] | 0.6941 | 0.023 [-0.482, 0.508] | 0.9211 | [-0.633, 0.598] |
| interaction | (strict 1-0 at standbys 4) minus (strict 1-0 at standbys 2) | Hangzhou | 855/552 | 0.379 [-0.647, 1.345] | 0.4492 | 0.171 [-0.256, 0.579] | 0.4142 |  |
| standbys | 4 minus 2 | Chongqing | 1133/1133 | -0.492 [-1.422, 0.452] | 0.3008 | -0.348 [-0.937, 0.246] | 0.2466 | [-0.797, 0.046] |
| strict_open | 1 minus 0 | Chongqing | 1224/1042 | -0.493 [-1.305, 0.311] | 0.2310 | -0.279 [-0.796, 0.239] | 0.2970 | [-0.748, 0.239] |
| standbys given strict_open=0 | 4 minus 2 | Chongqing | 612/612 | -0.639 [-1.622, 0.336] | 0.1968 | -0.445 [-1.092, 0.189] | 0.1706 | [-0.802, -0.107] |
| standbys given strict_open=1 | 4 minus 2 | Chongqing | 521/521 | -0.320 [-1.491, 0.888] | 0.5897 | -0.245 [-0.951, 0.469] | 0.5041 | [-0.979, 0.420] |
| strict_open given standbys=2 | 1 minus 0 | Chongqing | 612/521 | -0.652 [-1.662, 0.327] | 0.1978 | -0.373 [-0.984, 0.222] | 0.2224 | [-0.929, 0.221] |
| strict_open given standbys=4 | 1 minus 0 | Chongqing | 612/521 | -0.333 [-1.249, 0.609] | 0.4918 | -0.173 [-0.789, 0.455] | 0.6009 | [-0.782, 0.465] |
| interaction | (strict 1-0 at standbys 4) minus (strict 1-0 at standbys 2) | Chongqing | 612/521 | 0.319 [-0.739, 1.384] | 0.5483 | 0.200 [-0.457, 0.863] | 0.5445 |  |
| standbys | 4 minus 2 | Pooled | 6753/6753 | 0.131 [-0.223, 0.482] | 0.4654 | 0.100 [-0.109, 0.306] | 0.3554 | [-0.098, 0.299] |
| strict_open | 1 minus 0 | Pooled | 8078/5428 | -0.190 [-0.637, 0.264] | 0.4056 | -0.206 [-0.465, 0.055] | 0.1204 | [-0.514, 0.095] |
| standbys given strict_open=0 | 4 minus 2 | Pooled | 4039/4039 | 0.065 [-0.270, 0.407] | 0.6955 | 0.070 [-0.151, 0.291] | 0.5265 | [-0.124, 0.256] |
| standbys given strict_open=1 | 4 minus 2 | Pooled | 2714/2714 | 0.229 [-0.307, 0.774] | 0.4124 | 0.137 [-0.140, 0.417] | 0.3420 | [-0.130, 0.409] |
| strict_open given standbys=2 | 1 minus 0 | Pooled | 4039/2714 | -0.272 [-0.801, 0.253] | 0.3160 | -0.238 [-0.528, 0.049] | 0.1108 | [-0.599, 0.107] |
| strict_open given standbys=4 | 1 minus 0 | Pooled | 4039/2714 | -0.107 [-0.603, 0.391] | 0.6605 | -0.172 [-0.463, 0.120] | 0.2442 | [-0.447, 0.129] |
| interaction | (strict 1-0 at standbys 4) minus (strict 1-0 at standbys 2) | Pooled | 4039/2714 | 0.164 [-0.333, 0.650] | 0.5247 | 0.067 [-0.205, 0.327] | 0.6325 |  |


## C. Operating curve with uncertainty (S2)

Non-skipped base cells (certified + searched, exact search ran): 9718 (skipped base cells excluded: 3788). Bin of a searched cell = combined_bound; 'certified' = exact_status certified (bound 0). Cells with `uncertified, bound 0`: 0.

### C1. Realised gain per non-skipped base cell by combined-bound bin (unchanged = 0; day-cluster CI, 10,000 resamples)

| city | bin | cells | mean gain [day CI] | mean bound | changed share | changed with loss |
|---|---|---|---|---|---|---|
| Jilin | certified (bound 0) | 716 | 0.000 [0.000, 0.000] | 0.00 | 0.00 |  |
| Jilin | (0, 1] | 571 | -0.122 [-1.959, 1.801] | 0.35 | 0.79 | 0.67 |
| Jilin | (1, 2] | 391 | -0.358 [-3.326, 2.470] | 1.48 | 0.99 | 0.78 |
| Jilin | (2, 5] | 734 | 2.917 [0.471, 5.440] | 3.35 | 0.99 | 0.74 |
| Jilin | (5, 10] | 282 | 4.671 [1.087, 8.341] | 6.69 | 1.00 | 0.61 |
| Jilin | >10 | 73 | -2.564 [-9.318, 3.739] | 13.57 | 1.00 | 0.64 |
| Yantai | certified (bound 0) | 441 | 0.000 [0.000, 0.000] | 0.00 | 0.00 |  |
| Yantai | (0, 1] | 273 | 0.603 [-1.379, 2.579] | 0.40 | 0.82 | 0.77 |
| Yantai | (1, 2] | 190 | 1.006 [-0.813, 2.867] | 1.45 | 0.94 | 0.79 |
| Yantai | (2, 5] | 540 | 1.231 [-0.700, 3.165] | 3.32 | 0.98 | 0.73 |
| Yantai | (5, 10] | 573 | 5.438 [3.117, 7.868] | 7.13 | 0.99 | 0.65 |
| Yantai | >10 | 243 | 5.867 [0.951, 10.592] | 13.27 | 0.98 | 0.58 |
| Shanghai | certified (bound 0) | 388 | 0.000 [0.000, 0.000] | 0.00 | 0.00 |  |
| Shanghai | (0, 1] | 205 | 0.681 [-1.098, 2.624] | 0.44 | 0.77 | 0.72 |
| Shanghai | (1, 2] | 203 | -1.438 [-4.387, 1.477] | 1.46 | 0.92 | 0.83 |
| Shanghai | (2, 5] | 379 | 0.774 [-2.800, 4.304] | 3.35 | 0.93 | 0.74 |
| Shanghai | (5, 10] | 143 | 5.025 [0.383, 10.230] | 6.89 | 0.95 | 0.64 |
| Shanghai | >10 | 32 | 10.749 [-0.024, 21.898] | 12.49 | 0.94 | 0.60 |
| Hangzhou | certified (bound 0) | 472 | 0.000 [0.000, 0.000] | 0.00 | 0.00 |  |
| Hangzhou | (0, 1] | 226 | -1.069 [-3.976, 1.894] | 0.37 | 0.85 | 0.75 |
| Hangzhou | (1, 2] | 188 | -3.210 [-6.412, -0.054] | 1.50 | 0.89 | 0.84 |
| Hangzhou | (2, 5] | 490 | 0.702 [-1.910, 3.361] | 3.44 | 0.82 | 0.77 |
| Hangzhou | (5, 10] | 482 | 1.209 [-1.735, 4.273] | 7.36 | 0.85 | 0.77 |
| Hangzhou | >10 | 229 | 5.626 [2.079, 9.314] | 14.21 | 0.82 | 0.65 |
| Chongqing | certified (bound 0) | 244 | 0.000 [0.000, 0.000] | 0.00 | 0.00 |  |
| Chongqing | (0, 1] | 138 | -0.613 [-4.101, 2.049] | 0.39 | 0.75 | 0.70 |
| Chongqing | (1, 2] | 114 | -3.597 [-9.376, 1.385] | 1.43 | 0.91 | 0.75 |
| Chongqing | (2, 5] | 276 | -1.756 [-4.705, 1.182] | 3.39 | 0.93 | 0.77 |
| Chongqing | (5, 10] | 311 | 0.694 [-3.176, 4.471] | 7.13 | 0.96 | 0.77 |
| Chongqing | >10 | 171 | -2.305 [-8.077, 3.442] | 13.83 | 0.95 | 0.74 |
| Pooled | certified (bound 0) | 2261 | 0.000 [0.000, 0.000] | 0.00 | 0.00 |  |
| Pooled | (0, 1] | 1413 | -0.065 [-1.015, 0.885] | 0.38 | 0.80 | 0.71 |
| Pooled | (1, 2] | 1086 | -1.155 [-2.602, 0.235] | 1.47 | 0.94 | 0.80 |
| Pooled | (2, 5] | 2419 | 1.223 [0.020, 2.413] | 3.37 | 0.94 | 0.75 |
| Pooled | (5, 10] | 1791 | 3.322 [2.011, 4.604] | 7.11 | 0.95 | 0.69 |
| Pooled | >10 | 748 | 3.311 [0.800, 5.798] | 13.68 | 0.93 | 0.64 |

### C2. Split-sample: first 55 days (08-01..09-24) vs last 37 days (09-25..10-31), chronological; nothing fitted

| period | bin | cells | mean gain [CI within period] | mean bound | changed share |
|---|---|---|---|---|---|
| first 55 | certified (bound 0) | 1351 | 0.000 [0.000, 0.000] | 0.00 | 0.00 |
| first 55 | (0, 1] | 843 | 0.391 [-0.880, 1.712] | 0.38 | 0.80 |
| first 55 | (1, 2] | 611 | -1.558 [-3.559, 0.393] | 1.46 | 0.94 |
| first 55 | (2, 5] | 1338 | 0.656 [-0.841, 2.186] | 3.40 | 0.92 |
| first 55 | (5, 10] | 933 | 2.931 [1.012, 4.840] | 7.10 | 0.94 |
| first 55 | >10 | 401 | 4.122 [1.348, 6.836] | 13.83 | 0.93 |
| last 37 | certified (bound 0) | 910 | 0.000 [0.000, 0.000] | 0.00 | 0.00 |
| last 37 | (0, 1] | 570 | -0.739 [-2.148, 0.658] | 0.39 | 0.80 |
| last 37 | (1, 2] | 475 | -0.636 [-2.764, 1.347] | 1.49 | 0.94 |
| last 37 | (2, 5] | 1081 | 1.925 [-0.024, 3.777] | 3.33 | 0.96 |
| last 37 | (5, 10] | 858 | 3.748 [2.109, 5.476] | 7.11 | 0.95 |
| last 37 | >10 | 347 | 2.374 [-2.024, 6.539] | 13.51 | 0.93 |

Spearman correlation between combined_bound and realised gain on changed cells (changed_mask), day-cluster bootstrap (2,000 resamples, seed 0, within period):

| period | changed_cells | rho [CI] | p |
|---|---|---|---|
| first 55 | 3728 | -0.089 [-0.133, -0.042] | 0.001 |
| last 37 | 3071 | -0.103 [-0.152, -0.062] | 0.001 |
| all 92 | 6799 | -0.094 [-0.128, -0.064] | 0.001 |

### C3. Rule 'change only if bound > b' (b in {0, 1, 2, 5}) vs always-change (= b 0), chosen on the first 55 days

| period | b | cells | mean gain [CI within period] | changed share | rule minus always [CI] | p | chosen on first 55 |
|---|---|---|---|---|---|---|---|
| first 55 | 0 | 5477 | 0.848 [0.192, 1.487] | 0.67 |  |  |  |
| first 55 | 1 | 5477 | 0.788 [0.173, 1.393] | 0.56 | -0.060 [-0.266, 0.136] | 0.5571 |  |
| first 55 | 2 | 5477 | 0.961 [0.423, 1.508] | 0.45 | 0.114 [-0.177, 0.416] | 0.4466 | yes |
| first 55 | 5 | 5477 | 0.801 [0.394, 1.206] | 0.23 | -0.047 [-0.548, 0.456] | 0.8627 |  |
| last 37 | 0 | 4241 | 1.273 [0.557, 2.014] | 0.71 |  |  |  |
| last 37 | 1 | 4241 | 1.372 [0.672, 2.110] | 0.61 | 0.099 [-0.091, 0.282] | 0.2994 |  |
| last 37 | 2 | 4241 | 1.443 [0.813, 2.071] | 0.51 | 0.171 [-0.089, 0.419] | 0.1850 | yes |
| last 37 | 5 | 4241 | 0.953 [0.431, 1.472] | 0.27 | -0.320 [-0.929, 0.274] | 0.2980 |  |

b chosen on the first 55 days: **2**.  Out of sample (last 37 days): rule minus always-change = 0.171 [-0.089, 0.419] per non-skipped base cell, p = 0.1850.


## D. Time budget of pipelines (M1)

Cells (all rows of the default run, base or not): 13524; without a screen time (neither skm nor cert row): 0 (cat 'other': 0).  Uncertified cells with missing LP gain: 0 (treated as 0).  Per-cell times are summed over all cells, as the paper's 34,608 s.  `graph_product` is assumed negligible to compute (not timed); `exact_seconds` is the default file's wall time of the exact search (searched cells), `cert_exact_seconds` the wall time of the exact search on certified cells (2 s budget).

Sanity: skipped cells with graph_product <= 16384: 0; searched/certified cells with graph_product > 16384: 0; certified cells with graph_product > 16384: 0.

### D1. Pipelines: time and realised pooled gain (gain: g_searched for exact-search cells, sk_lp_holdout_gain for LP cells, 0 for certified; per base cell, day-cluster CI)

| pipeline | total s | median s/cell | p90 s/cell | gain/base cell [CI] | % prior [day CI] | wk7 CI |
|---|---|---|---|---|---|---|
| (0) exact search wherever graph_product <= 16384, no screen | 2588 | 0.0019 | 0.584 | 0.743 [0.391, 1.092] | 0.44 [0.23, 0.65] | [0.24, 0.66] |
| (i) screen all, exact search where graph_product <= 16384 (paper) | 37183 | 0.3560 | 6.977 | 0.743 [0.391, 1.092] | 0.44 [0.23, 0.65] | [0.24, 0.66] |
| (ii) tiered: LP direct if graph_product > 16384, else screen + exact | 6956 | 0.0149 | 1.766 | 1.290 [0.809, 1.763] | 0.76 [0.48, 1.03] | [0.43, 1.08] |
| (iii) screen all, LP on every uncertified cell, no exact search | 34684 | 0.1940 | 6.724 | 1.229 [0.715, 1.732] | 0.72 [0.42, 1.02] | [0.39, 1.08] |
| (iv) LP on all cells, no screen (certified cells: time imputed, gain assumed 0) | 90 | 0.0062 | 0.010 | 1.229 [0.715, 1.732] | 0.72 [0.42, 1.02] | [0.39, 1.08] |

Components (seconds): screen on all cells 34608 (certified 53, searched 4297, skipped 30258); exact search on searched cells 2574; exact search that would have run on certified cells 13; LP on uncertified cells 76 (median 0.0062 s per cell, used to impute certified cells in (iv): 14 s).

### D2. screen_seconds by graph_product decile (deciles of rank, all cells)

| decile | gp_min | gp_max | cells | share_certified | share_skipped | screen_median_s | screen_p90_s | screen_total_s | exact_total_s | lp_total_s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.0000 | 1.0000 | 3.0000 | 1353.0000 | 0.7842 | 0.0000 | 0.0008 | 0.0016 | 1.3751 | 0.1623 | 1.1786 |
| 2.0000 | 3.0000 | 9.0000 | 1352.0000 | 0.5170 | 0.0000 | 0.0027 | 0.0111 | 7.1946 | 1.1168 | 2.9867 |
| 3.0000 | 9.0000 | 32.0000 | 1352.0000 | 0.2537 | 0.0000 | 0.0208 | 0.0671 | 42.1709 | 32.9113 | 5.0882 |
| 4.0000 | 32.0000 | 144.0000 | 1353.0000 | 0.0924 | 0.0000 | 0.0616 | 0.2708 | 163.6422 | 157.0038 | 7.1483 |
| 5.0000 | 144.0000 | 768.0000 | 1352.0000 | 0.0266 | 0.0000 | 0.1407 | 0.8072 | 459.0007 | 370.3761 | 8.2638 |
| 6.0000 | 768.0000 | 3456.0000 | 1352.0000 | 0.0089 | 0.0000 | 0.3309 | 2.0174 | 1038.8725 | 575.4904 | 9.0654 |
| 7.0000 | 3456.0000 | 13824.0000 | 1353.0000 | 0.0022 | 0.0000 | 0.6520 | 4.2453 | 2055.7583 | 1123.9559 | 9.5166 |
| 8.0000 | 13824.0000 | 62208.0000 | 1352.0000 | 0.0000 | 0.8010 | 1.4223 | 9.4298 | 4324.0508 | 313.4159 | 10.0841 |
| 9.0000 | 62208.0000 | 559872.0000 | 1352.0000 | 0.0000 | 1.0000 | 2.8123 | 16.0926 | 8223.9485 | 0.0000 | 10.5091 |
| 10.0000 | 559872.0000 | 82556485632.0000 | 1353.0000 | 0.0000 | 1.0000 | 7.1913 | 34.7633 | 18292.1223 | 0.0000 | 12.2056 |
