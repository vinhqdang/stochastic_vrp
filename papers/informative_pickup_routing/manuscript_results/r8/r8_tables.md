# R8 tables (internal review round 8)

Cells 13524 (base 13506), 92 days. Bootstrap 10,000 resamples, seed 0, day-cluster.

## A. Combined bound against exact search, headline-machine seconds

Bound seconds: each cell's headline screen seconds times its combined-bound share in the R7 rerun.

| cells | n | combined_bound_s_headline | exact_search_s | ratio | cells_bound_faster |
|---|---|---|---|---|---|
| finished search (exact_complete) | 6689 | 2988.367 | 1032.825 | 2.893 | 0.189 |
| finished + certified | 8968 | 3039.913 | 1046.079 | 2.906 | 0.212 |
| unfinished search (capped at 2 s) | 768 | 1288.479 | 1541.607 | 0.836 | 0.754 |
| all searched + certified | 9736 | 4328.392 | 2587.686 | 1.673 | 0.255 |

## B. Does the LP proposal pick the exact-search (fitted-optimal) plan? (base cells, why (v) rather than (iv))

| cells | city | n | LP plan = exact-search plan |
|---|---|---|---|
| finished search | Jilin | 2035 | 0.9479 |
| finished search | Yantai | 1768 | 0.8218 |
| finished search | Shanghai | 793 | 0.8739 |
| finished search | Hangzhou | 1134 | 0.6984 |
| finished search | Chongqing | 959 | 0.8019 |
| finished search | Pooled | 6689 | 0.8426 |
| unfinished search (exact plan = best found in 2 s) | Jilin | 16 | 0.6875 |
| unfinished search (exact plan = best found in 2 s) | Yantai | 51 | 0.3333 |
| unfinished search (exact plan = best found in 2 s) | Shanghai | 169 | 0.2249 |
| unfinished search (exact plan = best found in 2 s) | Hangzhou | 481 | 0.1871 |
| unfinished search (exact plan = best found in 2 s) | Chongqing | 51 | 0.1961 |
| unfinished search (exact plan = best found in 2 s) | Pooled | 768 | 0.2161 |

## C. City gains under (0), (v), (iv) (% of prior cost; Holm over five cities within pipeline)

| pipeline | city | per cell [CI] | % prior [CI] | p | Holm (5 cities) |
|---|---|---|---|---|---|
| (0) | Jilin | 1.090 [0.135, 2.061] | 2.00 [0.25, 3.74] | 0.0252 | 0.1008 |
| (0) | Yantai | 1.927 [1.111, 2.731] | 1.48 [0.85, 2.10] | 0.0002 | 0.0010 |
| (0) | Shanghai | 0.441 [-0.220, 1.092] | 0.15 [-0.07, 0.37] | 0.1852 | 0.5555 |
| (0) | Hangzhou | 0.487 [-0.431, 1.397] | 0.23 [-0.20, 0.66] | 0.2972 | 0.5555 |
| (0) | Chongqing | -0.511 [-1.379, 0.326] | -0.32 [-0.87, 0.21] | 0.2368 | 0.5555 |
| (0) | Pooled | 0.743 [0.391, 1.092] | 0.44 [0.23, 0.65] | 0.0002 |  |
| (v) | Jilin | 1.042 [0.071, 2.025] | 1.92 [0.13, 3.67] | 0.0328 | 0.1312 |
| (v) | Yantai | 3.607 [2.450, 4.716] | 2.78 [1.90, 3.62] | 0.0002 | 0.0010 |
| (v) | Shanghai | 1.022 [-0.411, 2.455] | 0.34 [-0.14, 0.82] | 0.1656 | 0.4968 |
| (v) | Hangzhou | 0.426 [-0.720, 1.572] | 0.20 [-0.34, 0.75] | 0.4734 | 0.9467 |
| (v) | Chongqing | 0.041 [-1.444, 1.488] | 0.03 [-0.92, 0.93] | 0.9527 | 0.9527 |
| (v) | Pooled | 1.290 [0.809, 1.763] | 0.76 [0.48, 1.03] | 0.0002 |  |
| (iv) | Jilin | 1.069 [0.088, 2.067] | 1.97 [0.16, 3.74] | 0.0304 | 0.1216 |
| (iv) | Yantai | 3.437 [2.284, 4.545] | 2.65 [1.76, 3.49] | 0.0002 | 0.0010 |
| (iv) | Shanghai | 0.972 [-0.480, 2.417] | 0.33 [-0.16, 0.81] | 0.1876 | 0.5627 |
| (iv) | Hangzhou | 0.296 [-0.979, 1.550] | 0.14 [-0.46, 0.73] | 0.6525 | 1.0000 |
| (iv) | Chongqing | 0.084 [-1.387, 1.522] | 0.05 [-0.88, 0.96] | 0.9109 | 1.0000 |
| (iv) | Pooled | 1.229 [0.715, 1.732] | 0.72 [0.42, 1.02] | 0.0002 |  |

## D. Improvable cells, denominators stated

| quantity | value |
|---|---|
| changed base cells | 6799.0000 |
| uncertified base cells | 11245.0000 |
| changed / uncertified base cells | 0.6046 |
| searched (uncertified, search run) base cells | 7457.0000 |
| changed among searched base cells | 6799.0000 |
| changed / searched base cells | 0.9118 |
| changed among skipped/certified base cells (should be 0) | 0.0000 |
| Jilin: changed / searched base cells | 0.9352 |
| Jilin: changed / uncertified base cells | 0.9160 |
| Yantai: changed / searched base cells | 0.9544 |
| Yantai: changed / uncertified base cells | 0.7100 |
| Shanghai: changed / searched base cells | 0.8981 |
| Shanghai: changed / uncertified base cells | 0.3689 |
| Hangzhou: changed / searched base cells | 0.8402 |
| Hangzhou: changed / uncertified base cells | 0.5794 |
| Chongqing: changed / searched base cells | 0.9149 |
| Chongqing: changed / uncertified base cells | 0.4570 |
| Pooled: changed / searched base cells | 0.9118 |
| Pooled: changed / uncertified base cells | 0.6046 |

## E. City-level contrasts of R7 with Holm over all 15 (3 contrasts x 5 cities)

| contrast | city | pp [CI] | p | Holm (15) |
|---|---|---|---|---|
| (iv) minus (v) | Jilin | 0.050 [-0.101, 0.214] | 0.5401 | 1.0000 |
| (iv) minus (v) | Yantai | -0.131 [-0.274, 0.002] | 0.0538 | 0.6993 |
| (iv) minus (v) | Shanghai | -0.017 [-0.081, 0.048] | 0.6121 | 1.0000 |
| (iv) minus (v) | Hangzhou | -0.062 [-0.231, 0.102] | 0.4632 | 1.0000 |
| (iv) minus (v) | Chongqing | 0.027 [-0.104, 0.143] | 0.6377 | 1.0000 |
| (iv-c) minus (v) | Jilin | 0.360 [-0.489, 1.226] | 0.4020 | 1.0000 |
| (iv-c) minus (v) | Yantai | -0.759 [-1.181, -0.342] | 0.0006 | 0.0084 |
| (iv-c) minus (v) | Shanghai | -0.007 [-0.273, 0.265] | 0.9515 | 1.0000 |
| (iv-c) minus (v) | Hangzhou | 0.067 [-0.272, 0.409] | 0.6973 | 1.0000 |
| (iv-c) minus (v) | Chongqing | 0.409 [-0.060, 0.899] | 0.0872 | 1.0000 |
| (v) minus (0) | Jilin | -0.088 [-0.413, 0.196] | 0.5723 | 1.0000 |
| (v) minus (0) | Yantai | 1.293 [0.718, 1.865] | 0.0002 | 0.0030 |
| (v) minus (0) | Shanghai | 0.195 [-0.232, 0.623] | 0.3710 | 1.0000 |
| (v) minus (0) | Hangzhou | -0.029 [-0.357, 0.292] | 0.8527 | 1.0000 |
| (v) minus (0) | Chongqing | 0.348 [-0.413, 1.122] | 0.3788 | 1.0000 |
