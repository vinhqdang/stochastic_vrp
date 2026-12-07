# G2 summary (courier-day design, PROJECT.md section 9)

Pinball loss in parcels per courier-day. Judged half = second half of the test days. Uniform arms: own, pooled. Contextual arms: knn, rf (selected); gb and the rf variants are descriptive. `rf_nobooked` drops the booked-before-cutoff feature (leakage ablation); `rf_nodeliv` drops the day-d delivery count (a manifest assumption, see `context.py`). Caution: the >= 20 training-day rule keeps only a small minority of couriers (counts per city below), so the cluster bootstraps rest on 9-15 couriers; training pools for the contextual arms and the pooled arm still use all couriers' earlier days.

### sh

couriers with a both-files day: 241; with test days: 163; **eligible (>= 20 training days): 15**; excluded: 148 (1045 test courier-days). Test courier-days: 348; day indices 184 (train < 110); kNN k = 10.

| arm | pinball q=0.9 (half 2) | pinball q=0.5 (half 2) | pinball q=0.9 (all test) | vs best uniform, q=0.9, half 2 [CI95] |
|---|---|---|---|---|
| own | 1.316 | 2.875 | 1.332 | +0.0% [+0.0, +0.0] |
| pooled | 3.949 | 9.974 | 3.653 | -200.2% [-989.9, -94.1] |
| knn | 1.783 | 3.145 | 1.462 | -35.5% [-73.4, +13.2] |
| rf | 1.012 | 2.238 | 1.030 | +23.1% [+3.8, +32.7] |
| gb | 1.162 | 2.010 | 1.276 | +11.6% [-44.0, +21.3] |
| rf_nobooked | 0.995 | 2.477 | 1.044 | +24.3% [-0.1, +33.8] |
| rf_nodeliv | 0.997 | 2.256 | 1.022 | +24.2% [+5.8, +35.3] |

Selected on half 1: best uniform = **own**, best contextual = **rf**. Judged on half 2 at q = 0.9: improvement **+23.1%**, CI95 [+3.8, +32.7] -> PASS.

### hz

couriers with a both-files day: 242; with test days: 162; **eligible (>= 20 training days): 9**; excluded: 153 (1385 test courier-days). Test courier-days: 351; day indices 184 (train < 110); kNN k = 10.

| arm | pinball q=0.9 (half 2) | pinball q=0.5 (half 2) | pinball q=0.9 (all test) | vs best uniform, q=0.9, half 2 [CI95] |
|---|---|---|---|---|
| own | 3.280 | 8.058 | 3.446 | -61.4% [-121.0, +17.0] |
| pooled | 2.032 | 12.175 | 2.083 | +0.0% [+0.0, +0.0] |
| knn | 2.299 | 3.851 | 2.379 | -13.2% [-38.5, +16.3] |
| rf | 1.249 | 2.506 | 1.172 | +38.5% [+7.6, +59.9] |
| gb | 1.204 | 2.473 | 1.238 | +40.7% [+11.8, +61.1] |
| rf_nobooked | 1.325 | 2.760 | 1.405 | +34.8% [+5.2, +56.5] |
| rf_nodeliv | 1.249 | 2.503 | 1.165 | +38.5% [+6.7, +60.8] |

Selected on half 1: best uniform = **pooled**, best contextual = **rf**. Judged on half 2 at q = 0.9: improvement **+38.5%**, CI95 [+7.6, +59.9] -> PASS.

### cq

couriers with a both-files day: 151; with test days: 115; **eligible (>= 20 training days): 9**; excluded: 106 (749 test courier-days). Test courier-days: 335; day indices 184 (train < 110); kNN k = 10.

| arm | pinball q=0.9 (half 2) | pinball q=0.5 (half 2) | pinball q=0.9 (all test) | vs best uniform, q=0.9, half 2 [CI95] |
|---|---|---|---|---|
| own | 0.789 | 2.153 | 0.878 | +0.0% [+0.0, +0.0] |
| pooled | 2.446 | 6.084 | 2.135 | -210.2% [-398.8, -87.9] |
| knn | 1.151 | 2.015 | 0.994 | -45.9% [-78.3, +13.2] |
| rf | 0.739 | 1.593 | 0.721 | +6.3% [-14.6, +31.5] |
| gb | 0.867 | 1.550 | 0.827 | -9.9% [-30.7, +14.3] |
| rf_nobooked | 0.810 | 1.716 | 0.784 | -2.7% [-25.0, +25.5] |
| rf_nodeliv | 0.746 | 1.599 | 0.720 | +5.5% [-16.4, +31.1] |

Selected on half 1: best uniform = **own**, best contextual = **rf**. Judged on half 2 at q = 0.9: improvement **+6.3%**, CI95 [-14.6, +31.5] -> FAIL.

## Verdict

Cities passing: 2 of 3 (rule: >= 5% at q = 0.9, CI95 excluding 0, in >= 2 of 3). **G2: PASS**

## Leakage ablation (arm iv, random forest, q = 0.9, judged half)

| city | rf | rf without booked | change when booked is dropped | rf without n_deliv |
|---|---|---|---|---|
| sh | 1.012 | 0.995 | -1.6% | 0.997 |
| hz | 1.249 | 1.325 | +6.1% | 1.249 |
| cq | 0.739 | 0.810 | +9.6% | 0.746 |

## Region-day robustness series (descriptive only)

| city | regions eligible / with test days | test region-days | own | pooled | knn | rf | gb | best ctx vs best uniform (q=0.9, half 2) |
|---|---|---|---|---|---|---|---|---|
| sh | 9 / 9 | 659 | 14.67 | 64.05 | 14.67 | 10.86 | 13.27 | rf vs own: +25.9% [+16.4, +38.1] |
| hz | 9 / 9 | 666 | 18.72 | 42.53 | 22.27 | 6.84 | 6.10 | rf vs own: +63.5% [+40.5, +76.6] |
| yt | 4 / 4 | 296 | 6.54 | 71.08 | 11.67 | 5.15 | 12.24 | rf vs own: +21.3% [-8.3, +56.4] |
| cq | 1 / 1 | 68 | 7.34 | 7.34 | 2.39 | 2.24 | 2.31 | knn vs own: +67.5% [+67.5, +67.5] |
