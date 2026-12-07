# G3 summary (trip-level routing, PROJECT.md section 10)

Settings: scenarios 200 per trip (CRN across arms), local search 1500 random moves per plan (relocate / 2-opt / insert-remove station visit, max 3 planned station visits, identical for every arm), bootstrap 2000 over couriers (seed 20261207), primary Q = p80, h = 2 km. Costs in km (haversine x 1.3; h added per forced station round trip). Judged half = second half of the test days.

## Data finding that limits what G3 can show (read first)

`courier_id`, `region_id` and `aoi_id` are numbered **independently** in the pickup and the delivery files of LaDe. For the "same" courier-day (both files) the median pickup location and the median delivery location are about 22 km apart (sh), the same as for randomly re-paired courier-days (about 20 km); shared region ids lie 10-38 km apart; 98% of shared AOI ids disagree by more than 5 km. The courier-day pairing of Amendment 1 therefore joins records of **different** couriers. Every instance below is a synthetic pairing of one file's deliveries with another file's pickups. Consequences implemented here: AOIs are keyed per file (never pooled across files), and two geometries are run: **raw** (the two files' coordinates as recorded, literal protocol; the pickup cluster sits ~20 km from the delivery cluster) and **aligned** (each courier's pickup geometry translated so that its training pickup centroid equals its training delivery centroid). This run: **aligned** geometry. Forecast features derived from the delivery file (trip segmentation, deliveries per wave, trip index, start hour) describe an unrelated courier; only the pickup-side features (booked, picked, lags, AOI mix) are real for the pickup stream.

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
| tsp | 39.29 | +36.4% | 21.1% | 0.508 | 0.00 |
| a_point | 32.63 | +13.3% | 7.8% | 0.096 | 0.31 |
| b_uniform | 32.14 | +11.6% | 5.9% | 0.072 | 0.31 |
| c_rf | 32.00 | +11.1% | 5.4% | 0.063 | 0.32 |
| d_qbuf | 35.28 | +22.5% | 5.0% | 0.061 | 0.62 |
| e_oracle | 28.80 |  | 0.9% | 0.009 | 0.23 |

| RF (c) vs | saving | CI95 | Bonferroni CI (98.3%) | p (raw) | p (Holm) | >= 1% and Holm-significant |
|---|---|---|---|---|---|---|
| a_point | +1.94% | [+0.52%, +2.82%] | [+0.29%, +2.91%] | 0.0010 | 0.0030 | yes |
| b_uniform | +0.43% | [-0.30%, +0.99%] | [-0.41%, +1.10%] | 0.2499 | 0.2499 | no |
| d_qbuf | +9.31% | [+2.18%, +13.08%] | [+1.10%, +13.71%] | 0.0030 | 0.0060 | yes |

City verdict: **FAIL**. Share of judged trips where the plans of (c) and (d) differ: 68.7% as full sequences, **47.9%** in the structure (delivery/booked nodes and station visits, candidate-only nodes ignored); realised costs differ on 37.5% of trips. Plans stopped by the time cap: 0.

### hz

Judged: 267 courier-days, 686 trips, 13 couriers. Best uniform arm (first half): **own**.

| arm | mean realised cost per courier-day (km) | gap to oracle | trips with >= 1 forced return | forced returns / trip | planned stations / trip |
|---|---|---|---|---|---|
| tsp | 36.11 | +31.4% | 28.4% | 0.690 | 0.00 |
| a_point | 30.67 | +11.6% | 17.9% | 0.198 | 0.27 |
| b_uniform | 29.65 | +7.9% | 20.6% | 0.238 | 0.26 |
| c_rf | 29.18 | +6.2% | 14.9% | 0.155 | 0.24 |
| d_qbuf | 31.94 | +16.2% | 13.7% | 0.152 | 0.48 |
| e_oracle | 27.49 |  | 4.5% | 0.047 | 0.24 |

| RF (c) vs | saving | CI95 | Bonferroni CI (98.3%) | p (raw) | p (Holm) | >= 1% and Holm-significant |
|---|---|---|---|---|---|---|
| a_point | +4.85% | [+2.08%, +7.26%] | [+1.33%, +7.85%] | 0.0010 | 0.0030 | yes |
| b_uniform | +1.58% | [-0.38%, +3.12%] | [-0.82%, +3.35%] | 0.1239 | 0.1239 | no |
| d_qbuf | +8.63% | [+3.45%, +14.20%] | [+2.70%, +15.43%] | 0.0010 | 0.0030 | yes |

City verdict: **FAIL**. Share of judged trips where the plans of (c) and (d) differ: 63.3% as full sequences, **49.0%** in the structure (delivery/booked nodes and station visits, candidate-only nodes ignored); realised costs differ on 46.1% of trips. Plans stopped by the time cap: 0.

### cq

Judged: 185 courier-days, 463 trips, 10 couriers. Best uniform arm (first half): **own**.

| arm | mean realised cost per courier-day (km) | gap to oracle | trips with >= 1 forced return | forced returns / trip | planned stations / trip |
|---|---|---|---|---|---|
| tsp | 50.88 | +5.1% | 11.0% | 0.158 | 0.00 |
| a_point | 49.40 | +2.0% | 6.7% | 0.069 | 0.03 |
| b_uniform | 48.83 | +0.8% | 4.5% | 0.048 | 0.01 |
| c_rf | 48.83 | +0.8% | 4.5% | 0.048 | 0.01 |
| d_qbuf | 50.51 | +4.3% | 3.9% | 0.039 | 0.16 |
| e_oracle | 48.42 |  | 1.9% | 0.019 | 0.03 |

| RF (c) vs | saving | CI95 | Bonferroni CI (98.3%) | p (raw) | p (Holm) | >= 1% and Holm-significant |
|---|---|---|---|---|---|---|
| a_point | +1.16% | [+0.27%, +2.45%] | [+0.16%, +2.73%] | 0.0010 | 0.0030 | yes |
| b_uniform | +0.00% | [-0.37%, +0.49%] | [-0.49%, +0.61%] | 0.9385 | 0.9385 | no |
| d_qbuf | +3.34% | [+0.63%, +7.34%] | [+0.39%, +8.16%] | 0.0010 | 0.0030 | yes |

City verdict: **FAIL**. Share of judged trips where the plans of (c) and (d) differ: 51.6% as full sequences, **34.3%** in the structure (delivery/booked nodes and station visits, candidate-only nodes ignored); realised costs differ on 29.2% of trips. Plans stopped by the time cap: 0.

## Verdict

Cities passing: 0 of 3 (rule: saving >= 1% with Holm-adjusted CI excluding 0, in >= 2 of 3 cities). **G3: FAIL**

## Sensitivity grid (descriptive; judged half; arm b fixed from the primary selection)

Saving of RF (c) relative to each baseline, point estimate (no CI), by Q percentile and h.

| city | Q | h (km) | c_rf cost per trip (km) | saving vs a | vs b | vs d | gap of c to oracle | trips judged |
|---|---|---|---|---|---|---|---|---|
| sh | p60 | 1 | 8.49 | +2.8% | -0.0% | +5.3% | +12.7% | 1041 |
| sh | p60 | 2 | 8.62 | +3.4% | +0.3% | +5.5% | +13.7% | 1041 |
| sh | p60 | 5 | 8.93 | +5.3% | +1.7% | +7.0% | +16.1% | 1041 |
| sh | p80 | 1 | 7.75 | +1.4% | +0.3% | +9.4% | +10.5% | 1041 |
| sh | p80 | 2 | 7.81 | +1.9% | +0.4% | +9.3% | +11.1% | 1041 |
| sh | p80 | 5 | 8.00 | +3.1% | +1.3% | +9.2% | +13.4% | 1041 |
| sh | p90 | 1 | 7.29 | +1.3% | -0.2% | +11.7% | +7.7% | 1041 |
| sh | p90 | 2 | 7.34 | +1.5% | -0.2% | +11.2% | +8.4% | 1041 |
| sh | p90 | 5 | 7.46 | +2.6% | +0.2% | +10.5% | +9.9% | 1041 |
| hz | p60 | 1 | 12.12 | +6.1% | +2.1% | +9.0% | +5.9% | 686 |
| hz | p60 | 2 | 12.51 | +5.3% | +1.3% | +7.8% | +8.5% | 686 |
| hz | p60 | 5 | 13.28 | +6.4% | +3.4% | +7.7% | +13.1% | 686 |
| hz | p80 | 1 | 11.12 | +5.3% | +1.6% | +9.3% | +4.3% | 686 |
| hz | p80 | 2 | 11.36 | +4.9% | +1.6% | +8.6% | +6.2% | 686 |
| hz | p80 | 5 | 11.83 | +5.5% | +4.0% | +8.1% | +9.3% | 686 |
| hz | p90 | 1 | 10.62 | +4.3% | +0.0% | +8.8% | +3.4% | 686 |
| hz | p90 | 2 | 10.75 | +4.5% | +0.2% | +8.2% | +4.6% | 686 |
| hz | p90 | 5 | 10.98 | +6.5% | +1.5% | +7.8% | +6.8% | 686 |
| cq | p60 | 1 | 20.08 | +2.2% | +0.2% | +4.4% | +0.9% | 463 |
| cq | p60 | 2 | 20.17 | +2.2% | +0.3% | +4.3% | +1.1% | 463 |
| cq | p60 | 5 | 20.47 | +2.5% | +0.3% | +4.1% | +1.9% | 463 |
| cq | p80 | 1 | 19.46 | +1.1% | +0.0% | +3.2% | +0.7% | 463 |
| cq | p80 | 2 | 19.51 | +1.2% | +0.0% | +3.3% | +0.8% | 463 |
| cq | p80 | 5 | 19.62 | +1.6% | +0.3% | +3.3% | +1.1% | 463 |
| cq | p90 | 1 | 19.28 | +0.7% | +0.1% | +3.1% | +0.4% | 463 |
| cq | p90 | 2 | 19.31 | +0.8% | +0.0% | +3.2% | +0.5% | 463 |
| cq | p90 | 5 | 19.41 | +0.9% | +0.1% | +3.0% | +0.9% | 463 |


## Dropped parcels at execution (AOI without training-window coordinates), test trips of eligible couriers

| city | deliveries dropped / routable total | booked dropped | realised pickups dropped / routable total |
|---|---|---|---|
| sh | 95 / 13951 | 3 | 3 / 10662 |
| hz | 54 / 15424 | 3 | 6 / 15054 |
| cq | 105 / 6761 | 6 | 9 / 4994 |