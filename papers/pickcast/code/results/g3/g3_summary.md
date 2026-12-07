# G3 summary (trip-level routing, PROJECT.md section 10)

Settings: scenarios 200 per trip (CRN across arms), local search 1500 random moves per plan (relocate / 2-opt / insert-remove station visit, max 3 planned station visits, identical for every arm), bootstrap 2000 over couriers (seed 20261207), primary Q = p80, h = 2 km. Costs in km (haversine x 1.3; h added per forced station round trip). Judged half = second half of the test days.

## Data finding that limits what G3 can show (read first)

`courier_id`, `region_id` and `aoi_id` are numbered **independently** in the pickup and the delivery files of LaDe. For the "same" courier-day (both files) the median pickup location and the median delivery location are about 22 km apart (sh), the same as for randomly re-paired courier-days (about 20 km); shared region ids lie 10-38 km apart; 98% of shared AOI ids disagree by more than 5 km. The courier-day pairing of Amendment 1 therefore joins records of **different** couriers. Every instance below is a synthetic pairing of one file's deliveries with another file's pickups. Consequences implemented here: AOIs are keyed per file (never pooled across files), and two geometries are run: **raw** (the two files' coordinates as recorded, literal protocol; the pickup cluster sits ~20 km from the delivery cluster) and **aligned** (each courier's pickup geometry translated so that its training pickup centroid equals its training delivery centroid). This run: **raw** geometry. Forecast features derived from the delivery file (trip segmentation, deliveries per wave, trip index, start hour) describe an unrelated courier; only the pickup-side features (booked, picked, lags, AOI mix) are real for the pickup stream.

## Protocol deviations and implementation choices

1. **Window length is not a feature.** Section 10 lists it among the information at departure, but the window length is t_{k+1} - t_k, which depends on the next wave's accept times (after t_k) and fails the leakage guard. Every arm omits it; `rf_winlen` (descriptive pinball only, never planned) shows what it would add.
2. **Booked = pending at departure** (accepted before t_k, not yet picked up at t_k). Some pending pickups are collected on a later trip. A scenario total is floored at the pending count, and pending AOIs are candidate nodes that are skipped at execution when nothing is realised there.
3. **Forced return** from the node with the overflow: take what fits, then station round trip 2 d(node, station) + h per chunk. Effective capacity Qe = max(Q, trip deliveries + 1) so a vehicle can always carry its manifest.
4. **Off-plan pickups** (realised AOIs not in the plan) are inserted at the cheapest position, heaviest first, before driving. Scenario parcels not at training AOIs go to an 'other' bucket (Good-Turing missing mass = share of training pickups at AOIs seen once) located at the pickup-weighted centroid of the courier's AOIs, inserted like any off-plan node.
5. **Station** = courier's median delivery accept-GPS over the training window (own fallback: pickup accept GPS). AOIs without training-window coordinates are dropped from execution (counted below).
6. **Oracle** is warm-started from the best of the other arms' plans, so oracle <= every arm on each trip by construction (it is a heuristic optimum, not a proof of optimality).
7. **Quantile buffer (d)** plans the point scenario (same as a) under capacity Qe - q90_RF floored at deliveries + 1; it is executed under the true Q.
8. **b_uniform** = better of own / pooled by total realised cost on the first half of the test days (per city). Sensitivity-grid cells reuse that choice and run on the judged half only.
9. **Holm**: p-values are two-sided percentile-bootstrap p-values (cluster bootstrap over couriers, common resamples across the three comparisons); a comparison passes if saving >= 1% and the Holm step-down rejects (adjusted p < 0.05). A city passes only if all three comparisons pass (i.e. RF beats the best of a, b, d by >= 1%). Unadjusted CI95 and the Bonferroni 98.33% CI (conservative for Holm) are given.

## Trips

| city | courier-days | trips | trips / courier-day (p10/p50/p90) | pickups per trip mean (p10/p50/p90) | deliveries per trip mean | pickups in windows | pickups before first departure | after 21:00 | waves dropped (>=21:00) | missing pickup_time | missing AOI |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sh | 2826 | 10253 | 3.66 (1/4/6) | 3.49 (0/1/11) | 5.93 | 35827 of 45759 | 9869 | 24 | 255 | 0 | 0 |
| hz | 2971 | 8106 | 2.73 (1/3/4) | 6.73 (0/1/25) | 9.08 | 54582 of 62785 | 8137 | 30 | 52 | 0 | 0 |
| cq | 2107 | 4555 | 2.16 (1/2/4) | 5.46 (0/3/15) | 7.01 | 24892 of 31977 | 7061 | 3 | 51 | 0 | 0 |

Gap sensitivity (trips; trips per courier-day mean; mean pickups per trip):

| city | gap 30 | gap 45 | gap 60 |
|---|---|---|---|
| sh | 10918; 3.89; 3.31 | 10253; 3.66; 3.49 | 9551; 3.41; 3.71 |
| hz | 8544; 2.88; 6.40 | 8106; 2.73; 6.73 | 7749; 2.61; 7.03 |
| cq | 4798; 2.28; 5.21 | 4555; 2.16; 5.46 | 4374; 2.08; 5.67 |

## Eligibility (>= 10 training days)

| city | days | cut (train < ) | couriers | with test trips | eligible | excluded | excluded test trips | eligible test trips | train trips | Q p60 / p80 / p90 |
|---|---|---|---|---|---|---|---|---|---|---|
| sh | 184 | 110 | 240 | 161 | 33 | 128 | 3029 | 2167 | 5057 | 6 / 10 / 13 |
| hz | 184 | 110 | 239 | 160 | 16 | 144 | 3127 | 1492 | 3487 | 12 / 20 / 28 |
| cq | 184 | 110 | 151 | 115 | 14 | 101 | 1313 | 991 | 2251 | 12 / 17 / 21 |

## Forecast quality of the trip pickup total (descriptive, judged half, pinball in parcels)

| city | arm | pinball q=0.9 | pinball q=0.5 |
|---|---|---|---|
| sh | own | 0.849 | 1.592 |
| sh | pooled | 1.446 | 2.122 |
| sh | rf | 0.525 | 0.886 |
| sh | gb | 0.678 | 1.001 |
| sh | rf_winlen (uses window length: leaks, ablation only) | 0.299 | 0.577 |
| hz | own | 2.549 | 4.758 |
| hz | pooled | 3.430 | 5.508 |
| hz | rf | 0.587 | 1.301 |
| hz | gb | 0.983 | 1.443 |
| hz | rf_winlen (uses window length: leaks, ablation only) | 0.446 | 0.797 |
| cq | own | 1.190 | 1.832 |
| cq | pooled | 1.495 | 2.002 |
| cq | rf | 0.445 | 0.894 |
| cq | gb | 0.559 | 0.909 |
| cq | rf_winlen (uses window length: leaks, ablation only) | 0.316 | 0.634 |

## G3 results at the primary setting (Q = p80, h = 2 km)

### sh

Judged: 254 courier-days, 1041 trips, 29 couriers. Best uniform arm (first half): **own**.

| arm | mean realised cost per courier-day (km) | gap to oracle | trips with >= 1 forced return | forced returns / trip | planned stations / trip |
|---|---|---|---|---|---|
| tsp | 188.35 | +4.6% | 15.0% | 0.193 | 0.00 |
| a_point | 220.96 | +22.7% | 7.0% | 0.081 | 0.30 |
| b_uniform | 200.65 | +11.4% | 9.1% | 0.108 | 0.17 |
| c_rf | 193.95 | +7.7% | 10.9% | 0.128 | 0.12 |
| d_qbuf | 258.36 | +43.5% | 4.8% | 0.054 | 0.57 |
| e_oracle | 180.09 |  | 1.0% | 0.010 | 0.17 |

| RF (c) vs | saving | CI95 | Bonferroni CI (98.3%) | p (raw) | p (Holm) | >= 1% and Holm-significant |
|---|---|---|---|---|---|---|
| a_point | +12.22% | [+1.10%, +17.08%] | [+0.68%, +17.79%] | 0.0030 | 0.0090 | yes |
| b_uniform | +3.34% | [+0.35%, +4.79%] | [+0.01%, +5.00%] | 0.0090 | 0.0090 | yes |
| d_qbuf | +24.93% | [+7.50%, +31.07%] | [+5.10%, +32.05%] | 0.0030 | 0.0090 | yes |

City verdict: **PASS**. Share of judged trips where the plans of (c) and (d) differ: 60.9% as full sequences, **43.1%** in the structure (delivery/booked nodes and station visits, candidate-only nodes ignored); realised costs differ on 36.9% of trips. Plans stopped by the time cap: 0.

### hz

Judged: 267 courier-days, 686 trips, 13 couriers. Best uniform arm (first half): **own**.

| arm | mean realised cost per courier-day (km) | gap to oracle | trips with >= 1 forced return | forced returns / trip | planned stations / trip |
|---|---|---|---|---|---|
| tsp | 221.55 | +20.4% | 28.3% | 0.430 | 0.00 |
| a_point | 218.27 | +18.6% | 17.6% | 0.200 | 0.24 |
| b_uniform | 188.36 | +2.4% | 21.6% | 0.242 | 0.04 |
| c_rf | 186.60 | +1.4% | 22.9% | 0.257 | 0.01 |
| d_qbuf | 279.51 | +51.9% | 15.2% | 0.172 | 0.47 |
| e_oracle | 184.04 |  | 6.0% | 0.060 | 0.21 |

| RF (c) vs | saving | CI95 | Bonferroni CI (98.3%) | p (raw) | p (Holm) | >= 1% and Holm-significant |
|---|---|---|---|---|---|---|
| a_point | +14.51% | [+7.83%, +18.30%] | [+6.29%, +19.01%] | 0.0010 | 0.0030 | yes |
| b_uniform | +0.94% | [-0.71%, +3.45%] | [-0.87%, +4.03%] | 0.4918 | 0.4918 | no |
| d_qbuf | +33.24% | [+11.44%, +46.53%] | [+9.16%, +49.02%] | 0.0010 | 0.0030 | yes |

City verdict: **FAIL**. Share of judged trips where the plans of (c) and (d) differ: 62.5% as full sequences, **47.5%** in the structure (delivery/booked nodes and station visits, candidate-only nodes ignored); realised costs differ on 48.1% of trips. Plans stopped by the time cap: 0.

### cq

Judged: 185 courier-days, 463 trips, 10 couriers. Best uniform arm (first half): **own**.

| arm | mean realised cost per courier-day (km) | gap to oracle | trips with >= 1 forced return | forced returns / trip | planned stations / trip |
|---|---|---|---|---|---|
| tsp | 1172.46 | +7.9% | 7.1% | 0.097 | 0.00 |
| a_point | 1135.01 | +4.4% | 5.0% | 0.050 | 0.03 |
| b_uniform | 1092.26 | +0.5% | 4.3% | 0.048 | 0.01 |
| c_rf | 1087.45 | +0.0% | 4.3% | 0.048 | 0.00 |
| d_qbuf | 1235.80 | +13.7% | 2.4% | 0.024 | 0.14 |
| e_oracle | 1087.04 |  | 1.7% | 0.017 | 0.03 |

| RF (c) vs | saving | CI95 | Bonferroni CI (98.3%) | p (raw) | p (Holm) | >= 1% and Holm-significant |
|---|---|---|---|---|---|---|
| a_point | +4.19% | [+0.01%, +7.60%] | [+0.00%, +7.92%] | 0.0060 | 0.0060 | yes |
| b_uniform | +0.44% | [+0.01%, +0.84%] | [+0.01%, +0.87%] | 0.0010 | 0.0030 | no |
| d_qbuf | +12.00% | [+0.90%, +19.21%] | [+0.02%, +19.92%] | 0.0020 | 0.0040 | yes |

City verdict: **FAIL**. Share of judged trips where the plans of (c) and (d) differ: 46.4% as full sequences, **25.7%** in the structure (delivery/booked nodes and station visits, candidate-only nodes ignored); realised costs differ on 25.5% of trips. Plans stopped by the time cap: 0.

## Verdict

Cities passing: 1 of 3 (rule: saving >= 1% with Holm-adjusted CI excluding 0, in >= 2 of 3 cities). **G3: FAIL**

## Sensitivity grid (descriptive; judged half; arm b fixed from the primary selection)

Saving of RF (c) relative to each baseline, point estimate (no CI), by Q percentile and h.

| city | Q | h (km) | c_rf cost per trip (km) | saving vs a | vs b | vs d | gap of c to oracle | trips judged |
|---|---|---|---|---|---|---|---|---|
| sh | p60 | 1 | 52.37 | +17.4% | +3.9% | +22.0% | +2.6% | 1041 |
| sh | p60 | 2 | 54.37 | +14.4% | +4.4% | +19.4% | +6.4% | 1041 |
| sh | p60 | 5 | 59.35 | +7.2% | +1.5% | +12.5% | +15.8% | 1041 |
| sh | p80 | 1 | 45.45 | +15.6% | +3.7% | +27.6% | +3.4% | 1041 |
| sh | p80 | 2 | 47.32 | +12.2% | +3.3% | +24.9% | +7.7% | 1041 |
| sh | p80 | 5 | 51.00 | +5.8% | +2.6% | +19.3% | +16.0% | 1041 |
| sh | p90 | 1 | 42.14 | +10.5% | +2.1% | +30.1% | +4.7% | 1041 |
| sh | p90 | 2 | 43.48 | +7.8% | +3.6% | +28.0% | +8.0% | 1041 |
| sh | p90 | 5 | 46.13 | +2.5% | +2.1% | +23.7% | +14.5% | 1041 |
| hz | p60 | 1 | 86.16 | +19.0% | +1.1% | +28.5% | +0.9% | 686 |
| hz | p60 | 2 | 86.58 | +18.8% | +1.5% | +28.5% | +1.3% | 686 |
| hz | p60 | 5 | 87.83 | +18.5% | +2.0% | +28.0% | +2.4% | 686 |
| hz | p80 | 1 | 72.37 | +14.6% | +0.6% | +33.4% | +1.1% | 686 |
| hz | p80 | 2 | 72.63 | +14.5% | +0.9% | +33.2% | +1.4% | 686 |
| hz | p80 | 5 | 73.41 | +14.2% | +1.5% | +32.9% | +2.2% | 686 |
| hz | p90 | 1 | 65.48 | +12.6% | +0.4% | +31.9% | +1.1% | 686 |
| hz | p90 | 2 | 65.65 | +12.6% | +0.4% | +31.9% | +1.3% | 686 |
| hz | p90 | 5 | 66.16 | +12.5% | +0.9% | +31.6% | +2.0% | 686 |
| cq | p60 | 1 | 463.96 | +5.6% | +0.4% | +14.6% | +0.0% | 463 |
| cq | p60 | 2 | 464.06 | +5.6% | +0.0% | +14.5% | +0.0% | 463 |
| cq | p60 | 5 | 464.37 | +5.6% | +0.4% | +14.5% | +0.1% | 463 |
| cq | p80 | 1 | 434.46 | +4.2% | +0.4% | +12.0% | +0.0% | 463 |
| cq | p80 | 2 | 434.51 | +4.2% | +0.4% | +12.0% | +0.0% | 463 |
| cq | p80 | 5 | 434.65 | +4.2% | +0.8% | +12.0% | +0.1% | 463 |
| cq | p90 | 1 | 428.35 | +1.1% | +0.0% | +10.6% | +0.0% | 463 |
| cq | p90 | 2 | 428.38 | +1.1% | +0.0% | +10.6% | +0.0% | 463 |
| cq | p90 | 5 | 428.48 | +1.1% | +0.0% | +10.6% | +0.0% | 463 |


## Dropped parcels at execution (AOI without training-window coordinates), test trips of eligible couriers

| city | deliveries dropped / routable total | booked dropped | realised pickups dropped / routable total |
|---|---|---|---|
| sh | 95 / 13951 | 3 | 3 / 10662 |
| hz | 54 / 15424 | 3 | 6 / 15054 |
| cq | 105 / 6761 | 6 | 9 / 4994 |