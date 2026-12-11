# R7 tables: screen timing decomposition (MUST 1) and corrected pipelines (MUST 2)

12 of 12 h20tim files used (csv files present: 12): cq_0, cq_1, cq_2, hz_0, hz_1, hz_2, jl_0, sh_0, sh_1, sh_2, yt_0, yt_1.
Cells joined: 13524 (base 13506; certified 2279, searched 7457, skipped 3788, other 0) over 92 days (08-01..10-31).  Bootstrap: 10,000 resamples, seed 0, day-cluster over the days present; wk7 = 7-day blocks.


## S. Sanity

Expect, on a complete run: 13,524 matched, 0 unmatched, 0 duplicates, 0 mismatches.

| check | value |
|---|---|
| rows in h20tim files (done) | 13524 |
| matched to headline (KEY) | 13524 |
| unmatched | 0 |
| duplicate KEYs in h20tim | 0 |
| duplicate KEYs in headline | 0 |
| mismatches row_bound (max abs diff 0) | 0 |
| mismatches box_bound (max abs diff 0) | 0 |
| mismatches combined_bound (max abs diff 0) | 0 |
| mismatches prior_cost (max abs diff 0) | 0 |
| mismatches multioption (max abs diff 0) | 0 |
| mismatches routes (max abs diff 0) | 0 |
| mismatches components (max abs diff 0) | 0 |
| t_row_bound: missing values | 0 |
| t_box_bound: missing values | 0 |
| t_combined_bound: missing values | 0 |
| t_graph_audit: missing values | 0 |
| sum of t_* total (s) | 18443 |
| screen_seconds total, new run (s) | 18443.1 |
| sum t_* / screen_seconds, new run | 0.999995 |
| max abs (sum t_* - screen_seconds) per cell (s) | 0.0008091 |
| cells of the new run with a headline-run screen time (R5 skm/cert) | 13524 |
| screen_seconds total, headline run, same cells (s) | 34608.1 |
| screen_seconds total, new run, same cells (s) | 18443.1 |
| ratio new / headline (machine noise) | 0.532913 |

Status in the new run vs headline (headline status in rows):

| exact_status_h | certified | exact_not_run | skipped |
|---|---|---|---|
| certified | 2279 | 0 | 0 |
| exact_complete | 0 | 6689 | 0 |
| exact_unfinished | 0 | 768 | 0 |
| skipped | 0 | 0 | 3788 |


## T. Timing decomposition of the screen (new run, seconds)

### T1. Per-part time by status (status from the headline run; `tb_all` = sum of the four t_*)

| status | part | cells | total_s | median_s | p90_s | share_of_sum_t |
|---|---|---|---|---|---|---|
| certified | t_row_bound | 2279 | 0.28764 | 0.00010 | 0.00022 | 0.00804 |
| certified | t_box_bound | 2279 | 0.35301 | 0.00011 | 0.00029 | 0.00987 |
| certified | t_combined_bound | 2279 | 34.71100 | 0.00043 | 0.01966 | 0.97003 |
| certified | t_graph_audit | 2279 | 0.43168 | 0.00015 | 0.00034 | 0.01206 |
| certified | tb_all | 2279 | 35.78333 | 0.00086 | 0.02052 | 1.00000 |
| certified | screen_seconds | 2279 | 35.79701 | 0.00086 | 0.02052 |  |
| searched | t_row_bound | 7457 | 2.85002 | 0.00035 | 0.00067 | 0.00127 |
| searched | t_box_bound | 7457 | 3.31869 | 0.00038 | 0.00079 | 0.00148 |
| searched | t_combined_bound | 7457 | 2237.43809 | 0.05795 | 0.68897 | 0.99528 |
| searched | t_graph_audit | 7457 | 4.43303 | 0.00057 | 0.00101 | 0.00197 |
| searched | tb_all | 7457 | 2248.03983 | 0.05948 | 0.69090 | 1.00000 |
| searched | screen_seconds | 7457 | 2248.09302 | 0.05949 | 0.69091 |  |
| skipped | t_row_bound | 3788 | 2.96979 | 0.00067 | 0.00115 | 0.00018 |
| skipped | t_box_bound | 3788 | 3.78651 | 0.00089 | 0.00162 | 0.00023 |
| skipped | t_combined_bound | 3788 | 16147.89044 | 1.84910 | 10.86534 | 0.99930 |
| skipped | t_graph_audit | 3788 | 4.54087 | 0.00105 | 0.00173 | 0.00028 |
| skipped | tb_all | 3788 | 16159.18762 | 1.85178 | 10.86993 | 1.00000 |
| skipped | screen_seconds | 3788 | 16159.22002 | 1.85179 | 10.86994 |  |
| all | t_row_bound | 13524 | 6.10745 | 0.00040 | 0.00088 | 0.00033 |
| all | t_box_bound | 13524 | 7.45821 | 0.00044 | 0.00111 | 0.00040 |
| all | t_combined_bound | 13524 | 18420.03953 | 0.09606 | 3.56520 | 0.99875 |
| all | t_graph_audit | 13524 | 9.40558 | 0.00064 | 0.00134 | 0.00051 |
| all | tb_all | 13524 | 18443.01077 | 0.09785 | 3.56823 | 1.00000 |
| all | screen_seconds | 13524 | 18443.11005 | 0.09786 | 3.56824 |  |

### T2. Bound time against exact-search time

| quantity | total | median | n |
|---|---|---|---|
| exact search seconds, searched cells (total / median / n) | 2574.4325 | 0.0221 | 7457 |
| exact search seconds, certified cells (cert_exact_seconds) | 13.2539 | 0.0006 | 2279 |
| combined bound alone, searched+certified cells | 2272.1491 | 0.0293 | 9736 |
| combined bound alone, all cells | 18420.0395 | 0.0961 | 13524 |
| all three bounds + audit, all cells | 18443.0108 | 0.0978 | 13524 |

### T3. Ratios

| ratio | value |
|---|---|
| combined bound alone (searched+certified cells) / exact search (searched + certified) | 0.878 |
| combined bound alone (all cells) / exact search (searched + certified) | 7.118 |
| combined bound alone (searched+certified cells) / exact search on searched cells only | 0.883 |
| combined bound alone (all cells) / exact search on searched cells only | 7.155 |
| three bounds + audit (all cells) / exact search (searched + certified) | 7.127 |

### T4. Combined bound only, by graph_product decile (rank deciles over all cells)

| decile | gp_min | gp_max | cells | share_certified | share_skipped | combined_median_s | combined_p90_s | combined_total_s | exact_total_s | cert_exact_total_s | combined_over_exact |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 3 | 1353 | 0.7842 | 0.0000 | 0.0003 | 0.0006 | 0.5862 | 0.1623 | 0.3926 | 1.0564 |
| 2 | 3 | 9 | 1352 | 0.5170 | 0.0000 | 0.0014 | 0.0057 | 3.4826 | 1.1168 | 0.7453 | 1.8703 |
| 3 | 9 | 32 | 1352 | 0.2537 | 0.0000 | 0.0110 | 0.0303 | 20.8388 | 32.9113 | 1.5398 | 0.6049 |
| 4 | 32 | 144 | 1353 | 0.0924 | 0.0000 | 0.0310 | 0.1202 | 77.1432 | 157.0038 | 0.9203 | 0.4885 |
| 5 | 144 | 768 | 1352 | 0.0266 | 0.0000 | 0.0744 | 0.4064 | 235.0912 | 370.3761 | 0.7441 | 0.6335 |
| 6 | 768 | 3456 | 1352 | 0.0089 | 0.0000 | 0.1720 | 1.0248 | 540.3837 | 575.4904 | 4.9522 | 0.9310 |
| 7 | 3456 | 13824 | 1353 | 0.0022 | 0.0000 | 0.3494 | 2.2975 | 1065.3049 | 1123.9559 | 3.9596 | 0.9445 |
| 8 | 13824 | 62208 | 1352 | 0.0000 | 0.8010 | 0.7520 | 4.9469 | 2322.6685 | 313.4159 | 0.0000 | 7.4108 |
| 9 | 62208 | 559872 | 1352 | 0.0000 | 1.0000 | 1.5234 | 9.0784 | 4448.9978 | 0.0000 | 0.0000 |  |
| 10 | 559872 | 82556485632 | 1353 | 0.0000 | 1.0000 | 3.7778 | 18.0504 | 9705.5427 | 0.0000 | 0.0000 |  |


## L. LP proposal and sample certificate on certified cells (measured)

Certified cells in the run: 2279 (base cells among them: 2261); LP rows present (sk_lp_status not missing): 2261.  Gains: unchanged = 0; cells without an LP result count 0.  Day-cluster CIs, per certified cell.

| city | certified cells | LP ok | changed | LP gain/cell [CI] | changes losing | cert adopt | cert gain/cell [CI] | adopted losing | LP total s | LP median s |
|---|---|---|---|---|---|---|---|---|---|---|
| Jilin | 730 | 0.981 | 2 (0.27%) | 0.0000 [0.0000, 0.0000] | 0.00 | 0 (0.00%) | 0.0000 [0.0000, 0.0000] |  | 2.0 | 0.0027 |
| Yantai | 441 | 1.000 | 0 (0.00%) | 0.0000 [0.0000, 0.0000] |  | 0 (0.00%) | 0.0000 [0.0000, 0.0000] |  | 1.5 | 0.0031 |
| Shanghai | 390 | 0.995 | 1 (0.26%) | 0.0000 [0.0000, 0.0000] | 0.00 | 0 (0.00%) | 0.0000 [0.0000, 0.0000] |  | 1.1 | 0.0028 |
| Hangzhou | 472 | 1.000 | 0 (0.00%) | 0.0000 [0.0000, 0.0000] |  | 0 (0.00%) | 0.0000 [0.0000, 0.0000] |  | 1.4 | 0.0027 |
| Chongqing | 246 | 0.992 | 0 (0.00%) | 0.0000 [0.0000, 0.0000] |  | 0 (0.00%) | 0.0000 [0.0000, 0.0000] |  | 0.8 | 0.0032 |
| Pooled | 2279 | 0.992 | 3 (0.13%) | 0.0000 [0.0000, 0.0000] | 0.00 | 0 (0.00%) | 0.0000 [0.0000, 0.0000] |  | 6.9 | 0.0029 |

Exact search on certified cells (R5 cert file, `cert_exact_regret`): rows with a value 2279 of 2279; max 0; cells with regret > 1e-09: 0.


## D. Corrected pipeline table (per base cell; time summed over all cells)

Cells 13524 (base 13506).  Uncertified cells without an LP gain (counted 0): 0; certified cells without an LP gain: 18.  Small = graph_product <= 16384 (graph_product assumed free to compute).  Gain: g_searched (headline) for exact-search cells (certified/skipped = 0), measured LP holdout gain for LP cells, measured certificate-adopted gain for (iv-c).  Times: bounds from the new run (t_*), exact search from the headline file (searched) and R5 cert file (certified), LP and certificate times as measured (uncertified cells: R5 skm file; certified: new run).

### D1. Pipelines, pooled

| pipeline | total s | median s/cell | p90 s/cell | gain/base cell [day CI] | % prior [day CI] | wk7 CI |
|---|---|---|---|---|---|---|
| (0) exact search where graph_product <= 16384, nothing else | 2588 | 0.00194 | 0.5841 | 0.743 [0.391, 1.092] | 0.44 [0.23, 0.65] | [0.24, 0.66] |
| (i) three bounds + audit on all cells, exact where small (paper) | 21017 | 0.21735 | 3.8936 | 0.743 [0.391, 1.092] | 0.44 [0.23, 0.65] | [0.24, 0.66] |
| (i-c) combined bound only on all cells, exact where small and not certified | 20994 | 0.21573 | 3.8909 | 0.743 [0.391, 1.092] | 0.44 [0.23, 0.65] | [0.24, 0.66] |
| (ii) bounds + audit on small cells only, exact where small and not certified, LP on large cells | 4889 | 0.01249 | 1.2541 | 1.290 [0.809, 1.763] | 0.76 [0.48, 1.03] | [0.43, 1.08] |
| (ii-c) as (ii), combined bound only | 4877 | 0.01223 | 1.2523 | 1.290 [0.809, 1.763] | 0.76 [0.48, 1.03] | [0.43, 1.08] |
| (v) exact where small, LP where large, no bound | 2619 | 0.00719 | 0.5841 | 1.290 [0.809, 1.763] | 0.76 [0.48, 1.03] | [0.43, 1.08] |
| (iii) all bounds on all cells, LP on every uncertified cell | 18519 | 0.10429 | 3.5779 | 1.229 [0.715, 1.732] | 0.72 [0.42, 1.02] | [0.39, 1.08] |
| (iv) LP on every cell, no bound (measured LP time and gain on certified cells) | 83 | 0.00579 | 0.0096 | 1.229 [0.715, 1.732] | 0.72 [0.42, 1.02] | [0.39, 1.08] |
| (iv-c) LP on every cell plus the sample certificate (adopt only if lower > 0), measured | 1761 | 0.02270 | 0.3100 | 1.253 [0.824, 1.673] | 0.74 [0.48, 0.99] | [0.49, 1.00] |

### D1b. Same, per city (gain per base cell and % of prior; times are per-city totals)

| pipeline | city | base | total s | gain/base cell [CI] | % prior [CI] |
|---|---|---|---|---|---|
| (0) | Jilin | 2810 | 108 | 1.090 [0.135, 2.061] | 2.00 [0.25, 3.74] |
| (0) | Yantai | 2886 | 323 | 1.927 [1.111, 2.731] | 1.48 [0.85, 2.10] |
| (0) | Shanghai | 2730 | 529 | 0.441 [-0.220, 1.092] | 0.15 [-0.07, 0.37] |
| (0) | Hangzhou | 2814 | 1388 | 0.487 [-0.431, 1.397] | 0.23 [-0.20, 0.66] |
| (0) | Chongqing | 2266 | 239 | -0.511 [-1.379, 0.326] | -0.32 [-0.87, 0.21] |
| (i) | Jilin | 2810 | 315 | 1.090 [0.135, 2.061] | 2.00 [0.25, 3.74] |
| (i) | Yantai | 2886 | 1838 | 1.927 [1.111, 2.731] | 1.48 [0.85, 2.10] |
| (i) | Shanghai | 2730 | 10118 | 0.441 [-0.220, 1.092] | 0.15 [-0.07, 0.37] |
| (i) | Hangzhou | 2814 | 4065 | 0.487 [-0.431, 1.397] | 0.23 [-0.20, 0.66] |
| (i) | Chongqing | 2266 | 4682 | -0.511 [-1.379, 0.326] | -0.32 [-0.87, 0.21] |
| (i-c) | Jilin | 2810 | 313 | 1.090 [0.135, 2.061] | 2.00 [0.25, 3.74] |
| (i-c) | Yantai | 2886 | 1833 | 1.927 [1.111, 2.731] | 1.48 [0.85, 2.10] |
| (i-c) | Shanghai | 2730 | 10112 | 0.441 [-0.220, 1.092] | 0.15 [-0.07, 0.37] |
| (i-c) | Hangzhou | 2814 | 4059 | 0.487 [-0.431, 1.397] | 0.23 [-0.20, 0.66] |
| (i-c) | Chongqing | 2266 | 4677 | -0.511 [-1.379, 0.326] | -0.32 [-0.87, 0.21] |
| (ii) | Jilin | 2810 | 285 | 1.042 [0.071, 2.025] | 1.92 [0.13, 3.67] |
| (ii) | Yantai | 2886 | 540 | 3.607 [2.450, 4.716] | 2.78 [1.90, 3.62] |
| (ii) | Shanghai | 2730 | 1460 | 1.022 [-0.411, 2.455] | 0.34 [-0.14, 0.82] |
| (ii) | Hangzhou | 2814 | 1852 | 0.426 [-0.720, 1.572] | 0.20 [-0.34, 0.75] |
| (ii) | Chongqing | 2266 | 752 | 0.041 [-1.444, 1.488] | 0.03 [-0.92, 0.93] |
| (ii-c) | Jilin | 2810 | 282 | 1.042 [0.071, 2.025] | 1.92 [0.13, 3.67] |
| (ii-c) | Yantai | 2886 | 537 | 3.607 [2.450, 4.716] | 2.78 [1.90, 3.62] |
| (ii-c) | Shanghai | 2730 | 1459 | 1.022 [-0.411, 2.455] | 0.34 [-0.14, 0.82] |
| (ii-c) | Hangzhou | 2814 | 1848 | 0.426 [-0.720, 1.572] | 0.20 [-0.34, 0.75] |
| (ii-c) | Chongqing | 2266 | 751 | 0.041 [-1.444, 1.488] | 0.03 [-0.92, 0.93] |
| (v) | Jilin | 2810 | 109 | 1.042 [0.071, 2.025] | 1.92 [0.13, 3.67] |
| (v) | Yantai | 2886 | 328 | 3.607 [2.450, 4.716] | 2.78 [1.90, 3.62] |
| (v) | Shanghai | 2730 | 540 | 1.022 [-0.411, 2.455] | 0.34 [-0.14, 0.82] |
| (v) | Hangzhou | 2814 | 1394 | 0.426 [-0.720, 1.572] | 0.20 [-0.34, 0.75] |
| (v) | Chongqing | 2266 | 247 | 0.041 [-1.444, 1.488] | 0.03 [-0.92, 0.93] |
| (iii) | Jilin | 2810 | 220 | 1.069 [0.088, 2.067] | 1.97 [0.16, 3.74] |
| (iii) | Yantai | 2886 | 1534 | 3.437 [2.284, 4.545] | 2.65 [1.76, 3.49] |
| (iii) | Shanghai | 2730 | 9607 | 0.972 [-0.480, 2.417] | 0.33 [-0.16, 0.81] |
| (iii) | Hangzhou | 2814 | 2698 | 0.296 [-0.979, 1.550] | 0.14 [-0.46, 0.73] |
| (iii) | Chongqing | 2266 | 4460 | 0.084 [-1.387, 1.522] | 0.05 [-0.88, 0.96] |
| (iv) | Jilin | 2810 | 14 | 1.069 [0.088, 2.067] | 1.97 [0.16, 3.74] |
| (iv) | Yantai | 2886 | 18 | 3.437 [2.284, 4.545] | 2.65 [1.76, 3.49] |
| (iv) | Shanghai | 2730 | 18 | 0.972 [-0.480, 2.417] | 0.33 [-0.16, 0.81] |
| (iv) | Hangzhou | 2814 | 18 | 0.296 [-0.979, 1.550] | 0.14 [-0.46, 0.73] |
| (iv) | Chongqing | 2266 | 16 | 0.084 [-1.387, 1.522] | 0.05 [-0.88, 0.96] |
| (iv-c) | Jilin | 2810 | 60 | 1.238 [0.446, 2.018] | 2.28 [0.83, 3.66] |
| (iv-c) | Yantai | 2886 | 178 | 2.620 [1.562, 3.627] | 2.02 [1.20, 2.80] |
| (iv-c) | Shanghai | 2730 | 711 | 1.000 [-0.204, 2.181] | 0.34 [-0.07, 0.73] |
| (iv-c) | Hangzhou | 2814 | 253 | 0.568 [-0.457, 1.607] | 0.27 [-0.22, 0.76] |
| (iv-c) | Chongqing | 2266 | 560 | 0.688 [-0.487, 1.844] | 0.43 [-0.31, 1.16] |

### D1h. Times on the headline machine (bounds: each cell's headline screen time split by the new run's part shares; LP and certificate on certified cells scaled by 1/0.533; everything else was measured on the headline machine). Gains as in D1.

| pipeline | total s (headline machine) | median s/cell | p90 s/cell | total s (D1, mixed) |
|---|---|---|---|---|
| (0) exact search where graph_product <= 16384, nothing else | 2588 | 0.00194 | 0.5841 | 2588 |
| (i) three bounds + audit on all cells, exact where small (paper) | 37183 | 0.35600 | 6.9770 | 21017 |
| (i-c) combined bound only on all cells, exact where small and not certified | 37139 | 0.35233 | 6.9710 | 20994 |
| (ii) bounds + audit on small cells only, exact where small and not certified, LP on large cells | 6956 | 0.01490 | 1.7656 | 4889 |
| (ii-c) as (ii), combined bound only | 6934 | 0.01444 | 1.7616 | 4877 |
| (v) exact where small, LP where large, no bound | 2619 | 0.00719 | 0.5841 | 2619 |
| (iii) all bounds on all cells, LP on every uncertified cell | 34684 | 0.19400 | 6.7240 | 18519 |
| (iv) LP on every cell, no bound (measured LP time and gain on certified cells) | 89 | 0.00603 | 0.0098 | 83 |
| (iv-c) LP on every cell plus the sample certificate (adopt only if lower > 0), measured | 1767 | 0.02272 | 0.3100 | 1761 |

### D2. Paired contrasts on the same base cells (pp of prior cost; day-cluster CI, p two-sided bootstrap; Holm over the three pooled contrasts)

| contrast | city | base cells | per cell [CI] | pp [CI] | p | Holm p (pooled) | wk7 pp CI |
|---|---|---|---|---|---|---|---|
| (iv) minus (v) | Jilin | 2810 | 0.0272 [-0.0545, 0.1184] | 0.050 [-0.101, 0.214] | 0.5401 |  | [-0.147, 0.242] |
| (iv) minus (v) | Yantai | 2886 | -0.1697 [-0.3554, 0.0026] | -0.131 [-0.274, 0.002] | 0.0538 |  | [-0.243, -0.033] |
| (iv) minus (v) | Shanghai | 2730 | -0.0498 [-0.2398, 0.1436] | -0.017 [-0.081, 0.048] | 0.6121 |  | [-0.082, 0.048] |
| (iv) minus (v) | Hangzhou | 2814 | -0.1308 [-0.4863, 0.2182] | -0.062 [-0.231, 0.102] | 0.4632 |  | [-0.275, 0.151] |
| (iv) minus (v) | Chongqing | 2266 | 0.0432 [-0.1643, 0.2262] | 0.027 [-0.104, 0.143] | 0.6377 |  | [-0.116, 0.150] |
| (iv) minus (v) | Pooled | 13506 | -0.0607 [-0.1667, 0.0484] | -0.036 [-0.098, 0.028] | 0.2678 | 0.5355 | [-0.117, 0.039] |
| (iv-c) minus (v) | Jilin | 2810 | 0.1957 [-0.2718, 0.6551] | 0.360 [-0.489, 1.226] | 0.4020 |  | [-0.346, 0.990] |
| (iv-c) minus (v) | Yantai | 2886 | -0.9866 [-1.5411, -0.4423] | -0.759 [-1.181, -0.342] | 0.0006 |  | [-1.284, -0.218] |
| (iv-c) minus (v) | Shanghai | 2730 | -0.0219 [-0.8125, 0.7885] | -0.007 [-0.273, 0.265] | 0.9515 |  | [-0.265, 0.272] |
| (iv-c) minus (v) | Hangzhou | 2814 | 0.1420 [-0.5799, 0.8636] | 0.067 [-0.272, 0.409] | 0.6973 |  | [-0.225, 0.370] |
| (iv-c) minus (v) | Chongqing | 2266 | 0.6471 [-0.0957, 1.4161] | 0.409 [-0.060, 0.899] | 0.0872 |  | [-0.072, 0.921] |
| (iv-c) minus (v) | Pooled | 13506 | -0.0364 [-0.3134, 0.2365] | -0.021 [-0.185, 0.140] | 0.8139 | 0.8139 | [-0.196, 0.161] |
| (v) minus (0) | Jilin | 2810 | -0.0478 [-0.2234, 0.1076] | -0.088 [-0.413, 0.196] | 0.5723 |  | [-0.399, 0.191] |
| (v) minus (0) | Yantai | 2886 | 1.6795 [0.9234, 2.4185] | 1.293 [0.718, 1.865] | 0.0002 |  | [0.781, 1.851] |
| (v) minus (0) | Shanghai | 2730 | 0.5809 [-0.6889, 1.8597] | 0.195 [-0.232, 0.623] | 0.3710 |  | [-0.112, 0.466] |
| (v) minus (0) | Hangzhou | 2814 | -0.0606 [-0.7572, 0.6125] | -0.029 [-0.357, 0.292] | 0.8527 |  | [-0.351, 0.297] |
| (v) minus (0) | Chongqing | 2266 | 0.5513 [-0.6423, 1.8017] | 0.348 [-0.413, 1.122] | 0.3788 |  | [-0.365, 1.008] |
| (v) minus (0) | Pooled | 13506 | 0.5462 [0.1944, 0.8854] | 0.322 [0.114, 0.519] | 0.0022 | 0.0066 | [0.141, 0.494] |

### D3. Components (seconds)

| component | s |
|---|---|
| t_row_bound | 6.1 |
| t_box_bound | 7.5 |
| t_combined_bound | 18420.0 |
| t_graph_audit | 9.4 |
| exact search, searched cells | 2574.4 |
| exact search, certified cells (cert_exact_seconds) | 13.3 |
| LP, uncertified cells | 76.0 |
| LP, certified cells | 6.9 |
| LP, large cells | 30.9 |
| certificate, all cells (beyond LP) | 1678.0 |


## I. Increment of (v) over (0)

Increment = (v) gain minus (0) gain on each base cell (= LP holdout gain on large cells, 0 elsewhere).  Day-cluster CIs.

| city | base cells | skipped base | large base | total increment | share of pooled | per base cell [CI] | pp prior [CI] | per skipped cell [CI] | pp of skipped cells' prior [CI] |
|---|---|---|---|---|---|---|---|---|---|
| Jilin | 2810 | 43 | 43 | -134.3 | -0.018 | -0.0478 [-0.2234, 0.1076] | -0.088 [-0.413, 0.196] | -3.1227 [-13.2994, 7.9448] | -2.103 [-10.017, 5.346] |
| Yantai | 2886 | 626 | 626 | 4847.0 | 0.657 | 1.6795 [0.9234, 2.4185] | 1.293 [0.718, 1.865] | 7.7428 [4.3934, 10.8911] | 3.222 [1.827, 4.562] |
| Shanghai | 2730 | 1380 | 1380 | 1585.8 | 0.215 | 0.5809 [-0.6889, 1.8597] | 0.195 [-0.232, 0.623] | 1.1492 [-1.3469, 3.6792] | 0.286 [-0.338, 0.908] |
| Hangzhou | 2814 | 727 | 727 | -170.4 | -0.023 | -0.0606 [-0.7572, 0.6125] | -0.029 [-0.357, 0.292] | -0.2344 [-2.9538, 2.3471] | -0.082 [-1.039, 0.829] |
| Chongqing | 2266 | 1012 | 1012 | 1249.2 | 0.169 | 0.5513 [-0.6423, 1.8017] | 0.348 [-0.413, 1.122] | 1.2344 [-1.4370, 4.0118] | 0.508 [-0.599, 1.653] |
| Pooled | 13506 | 3788 | 3788 | 7377.4 | 1.000 | 0.5462 [0.1944, 0.8854] | 0.322 [0.114, 0.519] | 1.9476 [0.6866, 3.1804] | 0.633 [0.226, 1.026] |
