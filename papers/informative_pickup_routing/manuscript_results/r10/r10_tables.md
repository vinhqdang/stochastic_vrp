# R10 tables: maps and when/why figures (make_orsp_maps.py)

Headline run H = 20, p50: 13,506 base cells, 92 days. Gain per base cell 0.743 [0.391, 1.092] (reproduces 0.74 [0.41, 1.11]).


## B. Regions (fig_map_cities.pdf)

Gain per base cell = mean of `g_searched` over all base cells of the region (never-change = 0); CI = day-cluster bootstrap (92 days, 10,000 resamples, seed 0). Colour limits symmetric at +-3.5. Dot size = number of base cells (302 to 548); regions with fewer than 30 base cells would be hollow (0 such regions). Region position = median of the task coordinates of the region's pickup records inside the city box (data_cache/pickup_*.csv).

| city | region | n_base | gain | lo | hi | share_changed | lng | lat |
|---|---|---|---|---|---|---|---|---|
| Jilin | 109 | 530 | 2.175 | -0.675 | 5.280 | 0.721 | 126.566 | 43.807 |
| Jilin | 110 | 396 | 1.721 | -0.196 | 3.694 | 0.540 | 126.593 | 43.821 |
| Jilin | 122 | 426 | 1.443 | -1.600 | 4.551 | 0.765 | 126.589 | 43.843 |
| Jilin | 131 | 400 | -0.034 | -3.184 | 3.264 | 0.772 | 126.572 | 43.828 |
| Jilin | 85 | 530 | 1.156 | -0.408 | 2.662 | 0.543 | 126.558 | 43.872 |
| Jilin | 90 | 528 | 0.027 | -1.911 | 1.909 | 0.623 | 126.566 | 43.882 |
| Yantai | 103 | 392 | 2.838 | -0.598 | 6.272 | 0.597 | 121.257 | 37.522 |
| Yantai | 106 | 538 | 2.747 | 0.806 | 4.861 | 0.686 | 121.499 | 37.441 |
| Yantai | 111 | 540 | 0.167 | -0.539 | 0.886 | 0.243 | 121.244 | 37.557 |
| Yantai | 123 | 420 | 1.646 | -0.180 | 3.503 | 0.705 | 120.511 | 37.641 |
| Yantai | 124 | 466 | 0.905 | -1.806 | 3.704 | 0.697 | 120.710 | 36.969 |
| Yantai | 125 | 530 | 3.338 | 1.403 | 5.268 | 0.709 | 121.356 | 37.475 |
| Shanghai | 15 | 522 | 1.309 | -0.110 | 2.728 | 0.412 | 121.596 | 31.265 |
| Shanghai | 28 | 386 | 1.662 | -0.108 | 3.600 | 0.456 | 121.261 | 31.176 |
| Shanghai | 43 | 426 | 0.855 | -0.016 | 2.046 | 0.073 | 121.546 | 31.239 |
| Shanghai | 5 | 548 | 0.270 | -0.789 | 1.370 | 0.186 | 121.693 | 31.189 |
| Shanghai | 54 | 468 | -0.661 | -2.032 | 0.665 | 0.282 | 121.365 | 31.350 |
| Shanghai | 6 | 380 | -0.853 | -3.588 | 1.720 | 0.547 | 121.518 | 31.237 |
| Hangzhou | 1 | 542 | 0.461 | -2.216 | 3.275 | 0.577 | 120.046 | 30.363 |
| Hangzhou | 100 | 390 | -0.342 | -2.273 | 1.512 | 0.431 | 120.254 | 30.391 |
| Hangzhou | 25 | 494 | 1.648 | -0.939 | 4.338 | 0.658 | 120.283 | 30.349 |
| Hangzhou | 66 | 392 | -0.957 | -3.339 | 1.157 | 0.401 | 120.195 | 30.193 |
| Hangzhou | 69 | 474 | -0.309 | -1.964 | 1.394 | 0.492 | 120.061 | 30.238 |
| Hangzhou | 80 | 522 | 1.842 | 0.827 | 3.002 | 0.301 | 119.939 | 30.055 |
| Chongqing | 22 | 390 | -2.353 | -5.108 | 0.220 | 0.674 | 106.486 | 29.535 |
| Chongqing | 33 | 352 | -0.334 | -1.486 | 0.656 | 0.188 | 106.548 | 29.531 |
| Chongqing | 51 | 302 | -0.219 | -3.980 | 3.113 | 0.636 | 106.453 | 29.532 |
| Chongqing | 81 | 366 | -0.281 | -1.264 | 0.578 | 0.079 | 106.309 | 29.598 |
| Chongqing | 86 | 454 | -0.348 | -3.114 | 2.407 | 0.678 | 106.481 | 29.472 |
| Chongqing | 95 | 402 | 0.509 | -0.235 | 1.532 | 0.132 | 106.526 | 29.638 |

## A. Case maps (fig_map_case.pdf)

Pool: Yantai cells in the headline run (H = 20, p50) with `changed_mask` true (plan changed, combined bound > 1e-9, exact search attempted, regret > 1e-9, holdout gain defined) and `exact_status = exact_complete`: 1692 cells; 30.3% have positive holdout gain. 90th percentile of holdout_gain = 38.45, 10th percentile = -1.72.

Rule: among cells with 2 standbys (the 4-standby twin of a cell is a near duplicate), 2 to 10 routes (legible map) and gain within 10% of the percentile value, take the one nearest the percentile (29 win candidates, 6 loss candidates). Panel (a) is the win, panel (b) the loss. Each cell was rebuilt with `run_r2_snapshots._run` (same arguments as the headline run, wrapped to read out menus, staging sites and holdout arrays); the realised costs of the prior and searched plans reproduce the archived `prior_cost` and `holdout_gain` to 1e-6 (asserted).

**win**: {"date": "10-22", "region": "106", "plan_hour": 10, "strict_open": 0, "standbys": 2, "routes": 8, "n_changed_routes": 2, "holdout_gain": 38.44774804255985, "prior_cost": 283.2621803677082, "exact_cost": 244.81443232514835, "prior_plan": "2-0-1-0-0-2-0-0", "exact_plan": "1-0-0-0-0-2-0-0", "mean_overflow": 0.3668478260869565, "changed_routes": [0, 2], "sent_prior": [[3, 0, 43.52694922192564, 5.056658698600253, 26.81150514856043]], "sent_exact": [[0, 1, 43.365876628312925, 4.693336267897133, 44.239295845912444], [3, 0, 43.52694922192564, 5.056658698600253, 26.81150514856043]], "route_primary_holdout_prior": {"0": 53.738780894297804, "2": 52.91795868949696}, "route_primary_holdout_exact": {"0": 53.90527339092094, "2": 52.97625851072975}, "route_pred_saving_holdout_prior": {"0": -1.4580209528597543, "2": 10.603093229573961}, "route_pred_saving_holdout_exact": {"0": 44.239295845912444, "2": 8.298955819908205}, "charges_changed_routes": {"0": [[Infinity, 4.59], [Infinity, 4.69], [Infinity, 4.81]], "2": [[5.02, Infinity], [4.99, Infinity], [4.99, Infinity]]}, "reach_prior": {"0": [1], "2": [0]}, "reach_exact": {"0": [1], "2": [0]}}

**loss**: {"date": "08-17", "region": "103", "plan_hour": 10, "strict_open": 1, "standbys": 2, "routes": 9, "n_changed_routes": 3, "holdout_gain": -1.7188864810272833, "prior_cost": 85.3632683220923, "exact_cost": 87.08215480311958, "prior_plan": "2-0-2-0-2-0-0-0-0", "exact_plan": "2-0-1-1-2-0-0-2-0", "mean_overflow": 0.2946859903381643, "changed_routes": [2, 3, 7], "sent_prior": [[2, 0, 45.06424853905714, 5.0723902118576145, 43.96588137569336], [4, 1, 43.40323187936352, 4.815032406774184, 43.403231879363524]], "sent_exact": [[4, 1, 43.40323187936352, 4.815032406774184, 43.403231879363524], [8, 0, 43.54327556280869, 5.031726909574355, 29.776789344135356]], "route_primary_holdout_prior": {"2": 53.44639206210776, "3": 1.733661825561951, "7": 0.458275763768719}, "route_primary_holdout_exact": {"2": 53.51172836178851, "3": 1.7879039770998129, "7": 0.5772741196122465}, "route_pred_saving_holdout_prior": {"2": 43.96588137569336, "3": 5.460917262204656, "7": 4.694105967029208}, "route_pred_saving_holdout_exact": {"2": 0.8963177682805705, "3": 2.324510664050737, "7": -4.5076938457291424}, "charges_changed_routes": {"2": [[4.96, Infinity], [4.97, 5.21], [5.07, Infinity]], "3": [[Infinity, 4.84], [Infinity, 4.77], [Infinity, 4.77]], "7": [[5.03, Infinity], [Infinity, Infinity], [5.15, Infinity]]}, "reach_prior": {"2": [0], "3": [1], "7": [0]}, "reach_exact": {"2": [0, 1], "3": [1], "7": [0]}}


## C. When and why (fig_why.pdf, r10_why.csv)

Base cells: 13,506. Gain = `g_searched` (holdout_gain if the exact search changed the plan, else 0). Mean gain = ratio of day sums, 95% CI = day-cluster bootstrap over 92 days, 10,000 resamples, seed 0. Overflow terciles are terciles of `mean_overflow` over all base cells (cut points 0.322, 0.386). 'Routes with a reachable standby' is the `components` column (routes with at least one standby edge in some option) compared with the number of standbys: when it exceeds the standbys, routes necessarily compete.

Reach change and dispatch value are computed by `orsp_reach.py` from the same code path as the headline run (charges finite <=> standby in E_ia); dispatch value of an option a = E over its signal law of (predicted saving - cheapest reachable charge)^+ (zero if no standby is reachable), summed over the routes whose first visit changed; it uses the training law only, not the holdout day. 'opens/closes edge' = the searched first visit adds/removes a (route, standby) pair of E_ia for a changed route.

| panel | factor | level | n_cells | mean_gain | lo | hi | share_changed | median_gain_changed | share_pos_changed | total_gain |
|---|---|---|---|---|---|---|---|---|---|---|
| all | all base cells | pooled | 13506 | 0.743 | 0.391 | 1.092 | 0.497 | -0.041 | 0.266 | 10040.430 |
| a | overflow tercile | low | 4512 | 0.986 | 0.160 | 1.817 | 0.639 | -0.044 | 0.258 | 4449.484 |
| a | overflow tercile x routes vs standbys | low | no more routes with a reachable standby than standbys | 940 | 0.774 | -0.556 | 2.159 | 0.660 | -0.030 | 0.227 | 727.897 |
| a | overflow tercile x routes vs standbys | low | more routes with a reachable standby than standbys | 3572 | 1.042 | 0.136 | 1.979 | 0.633 | -0.049 | 0.266 | 3721.587 |
| a | overflow tercile | middle | 4506 | 0.883 | 0.229 | 1.520 | 0.466 | -0.043 | 0.255 | 3977.807 |
| a | overflow tercile x routes vs standbys | middle | no more routes with a reachable standby than standbys | 496 | -0.547 | -1.906 | 0.779 | 0.472 | -0.032 | 0.239 | -271.411 |
| a | overflow tercile x routes vs standbys | middle | more routes with a reachable standby than standbys | 4010 | 1.060 | 0.372 | 1.736 | 0.465 | -0.045 | 0.257 | 4249.218 |
| a | overflow tercile | high | 4488 | 0.359 | -0.153 | 0.873 | 0.385 | -0.030 | 0.292 | 1613.138 |
| a | overflow tercile x routes vs standbys | high | no more routes with a reachable standby than standbys | 2244 | 0.529 | -0.110 | 1.165 | 0.325 | -0.015 | 0.336 | 1186.977 |
| a | overflow tercile x routes vs standbys | high | more routes with a reachable standby than standbys | 2244 | 0.190 | -0.502 | 0.906 | 0.444 | -0.044 | 0.260 | 426.161 |
| a | routes vs standbys | no more routes with a reachable standby than standbys | 3680 | 0.447 | -0.089 | 0.968 | 0.430 | -0.024 | 0.279 | 1643.464 |
| a | routes vs standbys | more routes with a reachable standby than standbys | 9826 | 0.855 | 0.405 | 1.298 | 0.521 | -0.047 | 0.262 | 8396.966 |
| a_city | Jilin: overflow tercile | low | 1732 | 1.130 | -0.314 | 2.567 | 0.754 | -0.038 | 0.230 | 1956.927 |
| a_city | Jilin: overflow tercile | middle | 356 | 0.612 | -0.959 | 2.191 | 0.587 | -0.018 | 0.301 | 217.911 |
| a_city | Jilin: overflow tercile | high | 722 | 1.229 | -0.109 | 2.511 | 0.461 | -0.012 | 0.378 | 886.979 |
| a_city | Yantai: overflow tercile | low | 1294 | 2.371 | 0.989 | 3.793 | 0.667 | -0.058 | 0.298 | 3068.009 |
| a_city | Yantai: overflow tercile | middle | 866 | 2.315 | 0.712 | 3.865 | 0.590 | -0.064 | 0.282 | 2004.746 |
| a_city | Yantai: overflow tercile | high | 726 | 0.675 | -0.801 | 2.000 | 0.492 | -0.020 | 0.353 | 489.690 |
| a_city | Shanghai: overflow tercile | low | 428 | 1.168 | -0.362 | 2.627 | 0.262 | -0.037 | 0.321 | 499.805 |
| a_city | Shanghai: overflow tercile | middle | 1520 | -0.054 | -0.919 | 0.815 | 0.296 | -0.041 | 0.236 | -82.642 |
| a_city | Shanghai: overflow tercile | high | 782 | 1.006 | -0.272 | 2.348 | 0.386 | -0.036 | 0.291 | 786.377 |
| a_city | Hangzhou: overflow tercile | low | 576 | -1.074 | -3.526 | 1.349 | 0.521 | -0.084 | 0.243 | -618.483 |
| a_city | Hangzhou: overflow tercile | middle | 1000 | 1.918 | 0.249 | 3.667 | 0.525 | -0.047 | 0.244 | 1917.590 |
| a_city | Hangzhou: overflow tercile | high | 1238 | 0.057 | -0.777 | 0.914 | 0.426 | -0.046 | 0.231 | 70.968 |
| a_city | Chongqing: overflow tercile | low | 482 | -0.948 | -3.824 | 1.744 | 0.624 | -0.039 | 0.256 | -456.773 |
| a_city | Chongqing: overflow tercile | middle | 764 | -0.104 | -1.573 | 1.343 | 0.527 | -0.045 | 0.233 | -79.798 |
| a_city | Chongqing: overflow tercile | high | 1020 | -0.609 | -1.411 | 0.161 | 0.203 | -0.048 | 0.203 | -620.876 |
| b | reach change (changed cells) | reach unchanged | 4951 | 1.341 | 0.552 | 2.145 | 1.000 | -0.032 | 0.258 | 6637.943 |
| b | reach change (changed cells) | closes a standby edge | 760 | 0.938 | -1.252 | 3.078 | 1.000 | -0.101 | 0.257 | 713.105 |
| b | reach change (changed cells) | opens a standby edge | 705 | 1.836 | -0.474 | 4.036 | 1.000 | -0.061 | 0.299 | 1294.440 |
| b | reach change (changed cells) | opens and closes edges | 291 | 4.794 | 1.671 | 8.007 | 1.000 | -0.116 | 0.333 | 1394.941 |
| c | change in stand-alone dispatch value (changed cells) | Q1 | 1678 | -0.260 | -1.209 | 0.661 | 1.000 | -0.020 | 0.246 | -436.734 |
| c | change in stand-alone dispatch value (changed cells) | Q2 | 1676 | 0.664 | -0.835 | 2.120 | 1.000 | -0.038 | 0.232 | 1112.935 |
| c | change in stand-alone dispatch value (changed cells) | Q3 | 1676 | 0.871 | -0.464 | 2.242 | 1.000 | -0.058 | 0.250 | 1459.176 |
| c | change in stand-alone dispatch value (changed cells) | Q4 | 1677 | 4.714 | 3.214 | 6.219 | 1.000 | -0.067 | 0.335 | 7905.052 |
| c_primary | change in expected primary cost (changed cells) | Q1 | 1677 | 0.792 | -0.460 | 2.014 | 1.000 | -0.003 | 0.370 | 1328.120 |
| c_primary | change in expected primary cost (changed cells) | Q2 | 1677 | 0.851 | -0.467 | 2.172 | 1.000 | -0.032 | 0.210 | 1426.916 |
| c_primary | change in expected primary cost (changed cells) | Q3 | 1676 | 1.809 | 0.315 | 3.361 | 1.000 | -0.071 | 0.226 | 3032.555 |
| c_primary | change in expected primary cost (changed cells) | Q4 | 1677 | 2.536 | 0.725 | 4.339 | 1.000 | -0.163 | 0.256 | 4252.839 |
| d_mix | realised outcome of changed cells | large loss (< -10) | 887 | -2.195 | -2.426 | -1.971 | 0.132 | -38.572 | 0.000 | -29652.407 |
| d_mix | realised outcome of changed cells | small (|gain| <= 1) | 4446 | -0.025 | -0.027 | -0.023 | 0.663 | -0.047 | 0.105 | -334.247 |
| d_mix | realised outcome of changed cells | large win (> 10) | 1225 | 2.965 | 2.701 | 3.246 | 0.183 | 38.434 | 1.000 | 40042.558 |
| d_mix | realised outcome of changed cells | other | 149 | -0.001 | -0.008 | 0.005 | 0.022 | 1.251 | 0.611 | -15.475 |

Panel d_mix (contribution of each realised-outcome class to the headline gain per base cell; classes sum to the headline; mean_gain is the contribution per base cell, mean_gain_within_class the mean over the class's own cells):

| level | n_cells | share_changed | mean_gain | lo | hi | mean_gain_within_class | total_gain | mean_dispatch_value_rise | share_opens_edge | mean_overflow | mean_routes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| large loss (< -10) | 887 | 0.132 | -2.195 | -2.426 | -1.971 | -33.430 | -29652.407 | 3.393 | 0.141 | 0.348 | 6.263 |
| small (|gain| <= 1) | 4446 | 0.663 | -0.025 | -0.027 | -0.023 | -0.075 | -334.247 | 2.856 | 0.141 | 0.338 | 6.964 |
| large win (> 10) | 1225 | 0.183 | 2.965 | 2.701 | 3.246 | 32.688 | 40042.558 | 4.212 | 0.181 | 0.333 | 6.832 |
| other | 149 | 0.022 | -0.001 | -0.008 | 0.005 | -0.104 | -15.475 | 3.203 | 0.148 | 0.379 | 8.819 |

Paired contrasts (same bootstrap resamples):

| contrast | diff | lo | hi | p_two_sided |
|---|---|---|---|---|
| per base cell: high minus low overflow tercile | -0.627 | -1.694 | 0.467 | 0.255 |
| per base cell: middle minus low overflow tercile | -0.103 | -1.203 | 0.985 | 0.851 |
| per base cell: more routes than standbys minus not | 0.408 | -0.305 | 1.117 | 0.249 |
| per changed cell: opens or closes an edge minus reach unchanged | 0.597 | -1.004 | 2.234 | 0.463 |
| per changed cell: opens an edge (incl. both) minus no edge opened | 1.413 | -0.633 | 3.461 | 0.179 |
| per changed cell: Q4 minus Q1 of change in dispatch value | 4.974 | 3.185 | 6.775 | 0.000 |
| per changed cell: Q4 minus Q1 of change in primary cost | 1.744 | -0.477 | 3.977 | 0.122 |

Spearman correlation with holdout gain among changed cells: ddv -0.088, dpc -0.349, mean_overflow +0.010, routes -0.082, components -0.082

Quartile bounds of the change in dispatch value (changed cells): Q1: [-2.73, 1.03]; Q2: [1.03, 2.44]; Q3: [2.44, 4.57]; Q4: [4.57, 30.26]

Quartile bounds of the change in expected primary cost: Q1: [-0.904, 0.017]; Q2: [0.017, 0.051]; Q3: [0.051, 0.112]; Q4: [0.112, 11.231]
