# G-R0: clairvoyant value of re-sequencing (ALGORITHM_V4_RESEQ.md, sec. 3)

Routes: 62 eligible routes, 1000 days each, one-factor lognormal demand (a = 0.3, rho = 0.5, test seed 2026 + position). Runtime 11.3 min.

## Verdict

- Pooled gain(c = 0.90) / mean BATON online cost = **20.28%** (bootstrap 95% CI over routes [15.57%, 24.78%]).
- **GO** (threshold 3%).
- Restricted to routes with breach rate in [5%, 50%] (44 routes): gain(c = 0.90) / BATON = 15.97% (CI [12.28%, 19.51%]), above the 3% threshold.
- gain(c = 0.10) / BATON = 25.13% (CI [20.19%, 29.83%]).
- UB (ignores travel) / BATON = 28.44% (CI [23.34%, 33.27%]).
- The gains use exact search for m <= 9 and the heuristic (lower estimate) otherwise; a heuristic-only version is in the table column `mean_gain_c090_heuristic`.

## Min-peak rule verification (brute force)

Objective: min over orders of max_k W_k (k = 1..m, W_k prefix sums of g = p - d). 2000 random instances, m in 2..7, half continuous U(0,10), half integer 0..9.

| rule | continuous exact | integer exact |
|---|---|---|
| brief (g<=0: +p; g>0: -d) | 826/1000 | 840/1000 |
| variant (g<=0: +p; g>0: -(d-p)) | 826/1000 | 840/1000 |
| variant (g<=0: +g; g>0: -d) | 1000/1000 | 1000/1000 |
| variant (g<=0: +p; g>0: +p) | 826/1000 | 840/1000 |
| ascending g (all stops) | 1000/1000 | 1000/1000 |

- First counterexample for `brief (g<=0: +p; g>0: -d)`: {'p': [4.0, 7.0], 'd': [5.0, 9.0], 'rule_order': [0, 1], 'rule_max_W': -1.0, 'brute_min_max_W': -2.0}
- First counterexample for `variant (g<=0: +p; g>0: -(d-p))`: {'p': [4.0, 7.0], 'd': [5.0, 9.0], 'rule_order': [0, 1], 'rule_max_W': -1.0, 'brute_min_max_W': -2.0}
- First counterexample for `variant (g<=0: +p; g>0: +p)`: {'p': [4.0, 7.0], 'd': [5.0, 9.0], 'rule_order': [0, 1], 'rule_max_W': -1.0, 'brute_min_max_W': -2.0}

The brief's rule is not exact. Exchange argument: for adjacent stops with steps a before b and a > b, swapping them changes only the middle prefix (S + a becomes S + b < S + a), so the maximum never rises; sorting by ascending g = p - d is therefore optimal. The failing piece of the brief's rule is its first group key: the p <= d stops must be sorted by increasing g, not increasing p. The second group (g > 0) can be in any order once all negative steps come first, because the peak is then the final prefix sum. The ascending-g order is used as the min-peak order in the search.

## Per route and pooled means (per day)

Columns: R = fixed-order clairvoyant recourse of the planned order; none = no-recourse cost; BATON = online BATON cost (lam = 0); gain = clairvoyant re-sequencing gain (exact for m <= 9, else heuristic). Full per-route numbers: `gr0_table.csv`.

| inst | route | m | breach | R | none | BATON | gain c=0.10 | gain c=0.90 | UB | search |
|---|---|---|---|---|---|---|---|---|---|---|
| CON3-0 | 0 | 9 | 0.031 | 0.9487 | 1.7748 | 1.2936 | 0.07121 | 0.06948 | 0.08265 | exact |
| CON3-0 | 1 | 12 | 0.442 | 16.5687 | 31.1352 | 19.4889 | 0.28086 | 0.17715 | 0.85334 | heuristic |
| CON3-0 | 2 | 12 | 0.019 | 0.5842 | 1.1103 | 0.8354 | 0.02756 | 0.02678 | 0.02981 | heuristic |
| CON3-0 | 3 | 17 | 0.564 | 59.0196 | 70.2242 | 64.0491 | 39.14078 | 34.43765 | 41.57193 | heuristic |
| CON3-1 | 0 | 20 | 0.385 | 16.4880 | 35.6577 | 20.5776 | 1.54464 | 0.55069 | 2.35889 | heuristic |
| CON3-1 | 1 | 11 | 0.544 | 19.6572 | 38.5497 | 23.9113 | 4.14677 | 3.82848 | 4.44131 | heuristic |
| CON3-1 | 3 | 16 | 0.506 | 37.3801 | 56.9426 | 46.7629 | 15.82861 | 12.51931 | 17.10356 | heuristic |
| CON3-2 | 1 | 14 | 0.448 | 18.3352 | 37.0595 | 22.5032 | 2.77930 | 1.36190 | 3.30157 | heuristic |
| CON3-2 | 2 | 16 | 0.512 | 31.0639 | 44.2325 | 35.2568 | 14.60759 | 13.49986 | 15.67488 | heuristic |
| CON3-2 | 3 | 17 | 0.306 | 16.4453 | 35.0181 | 24.1728 | 6.23954 | 5.13220 | 6.77570 | heuristic |
| CON3-3 | 1 | 14 | 0.510 | 23.5415 | 46.6725 | 28.7937 | 1.21942 | 0.83932 | 2.31143 | heuristic |
| CON3-3 | 2 | 14 | 0.477 | 17.0422 | 33.1996 | 20.5921 | 2.06676 | 1.49649 | 2.79131 | heuristic |
| CON3-3 | 3 | 19 | 0.497 | 22.7989 | 52.0971 | 30.6461 | 7.81907 | 5.28009 | 8.33665 | heuristic |
| CON3-4 | 1 | 13 | 0.481 | 22.0124 | 45.0660 | 26.9966 | 5.62442 | 3.90751 | 6.25950 | heuristic |
| CON3-4 | 2 | 22 | 0.534 | 33.1952 | 76.0779 | 48.5219 | 12.37875 | 7.02320 | 15.43385 | heuristic |
| CON3-4 | 3 | 13 | 0.531 | 19.3157 | 40.6592 | 26.3082 | 3.73586 | 3.20708 | 4.24554 | heuristic |
| CON3-5 | 0 | 14 | 0.479 | 20.2352 | 43.8281 | 28.6645 | 5.65895 | 4.62738 | 6.56065 | heuristic |
| CON3-5 | 1 | 19 | 0.497 | 42.9080 | 70.1467 | 54.3824 | 22.62228 | 18.22870 | 25.95424 | heuristic |
| CON3-5 | 2 | 15 | 0.498 | 27.1743 | 42.8850 | 34.2843 | 15.77258 | 14.79386 | 16.22301 | heuristic |
| CON3-6 | 0 | 18 | 0.551 | 40.2672 | 65.5651 | 51.2131 | 18.06739 | 14.75356 | 21.34921 | heuristic |
| CON3-6 | 1 | 12 | 0.143 | 4.7214 | 9.1933 | 6.7357 | 0.91957 | 0.83310 | 0.97084 | heuristic |
| CON3-6 | 2 | 17 | 0.475 | 18.9931 | 43.5705 | 23.8191 | 6.12359 | 4.55263 | 6.64426 | heuristic |
| CON3-7 | 0 | 13 | 0.341 | 12.8576 | 24.9250 | 16.5175 | 1.94205 | 1.46331 | 2.37474 | heuristic |
| CON3-7 | 1 | 19 | 0.393 | 19.5961 | 43.0145 | 27.7378 | 6.52456 | 3.47314 | 8.37148 | heuristic |
| CON3-7 | 3 | 17 | 0.552 | 25.3700 | 54.3470 | 32.8288 | 4.34736 | 2.31336 | 5.76488 | heuristic |
| CON3-8 | 0 | 14 | 0.527 | 26.8896 | 48.9206 | 32.4058 | 6.61093 | 5.84252 | 8.02101 | heuristic |
| CON3-8 | 1 | 8 | 0.024 | 0.7254 | 1.2896 | 1.0753 | 0.01994 | 0.01666 | 0.02277 | exact |
| CON3-8 | 2 | 18 | 0.483 | 26.3541 | 56.0325 | 33.6773 | 11.10272 | 8.16386 | 12.09913 | heuristic |
| CON3-9 | 0 | 11 | 0.319 | 12.2578 | 23.7157 | 16.3160 | 2.29071 | 1.87775 | 2.50951 | heuristic |
| CON3-9 | 2 | 16 | 0.309 | 13.5659 | 28.8315 | 19.4739 | 3.59903 | 1.95190 | 3.96299 | heuristic |
| CON3-9 | 3 | 12 | 0.110 | 3.6766 | 7.4919 | 4.8000 | 1.10567 | 1.08365 | 1.14171 | heuristic |
| SCA3-0 | 0 | 12 | 0.204 | 7.3302 | 14.4426 | 9.1203 | 1.02532 | 0.94230 | 1.07595 | heuristic |
| SCA3-0 | 1 | 17 | 0.416 | 14.7530 | 30.7459 | 18.3699 | 0.26058 | 0.09592 | 0.70534 | heuristic |
| SCA3-0 | 3 | 11 | 0.144 | 5.5596 | 10.4268 | 7.3564 | 0.21090 | 0.11353 | 0.37420 | heuristic |
| SCA3-1 | 0 | 16 | 0.099 | 4.5900 | 9.9134 | 6.4129 | 1.77396 | 1.56850 | 1.80876 | heuristic |
| SCA3-1 | 1 | 15 | 0.451 | 21.8097 | 42.2035 | 28.4153 | 3.58535 | 2.54192 | 5.08604 | heuristic |
| SCA3-1 | 2 | 15 | 0.549 | 42.2851 | 62.6566 | 52.1669 | 22.58828 | 21.07049 | 24.50164 | heuristic |
| SCA3-2 | 0 | 14 | 0.447 | 16.8857 | 34.1455 | 19.9962 | 0.90446 | 0.70765 | 1.61559 | heuristic |
| SCA3-2 | 1 | 12 | 0.031 | 1.0321 | 1.8547 | 1.3127 | 0.04935 | 0.03867 | 0.05786 | heuristic |
| SCA3-2 | 2 | 13 | 0.387 | 15.2113 | 30.4139 | 18.5253 | 1.51808 | 1.13017 | 2.03081 | heuristic |
| SCA3-2 | 3 | 11 | 0.090 | 3.0362 | 5.7872 | 3.4375 | 0.03340 | 0.00232 | 0.08427 | heuristic |
| SCA3-3 | 0 | 13 | 0.368 | 14.7202 | 28.5217 | 18.6207 | 2.39775 | 1.49058 | 2.68469 | heuristic |
| SCA3-3 | 1 | 19 | 0.352 | 18.2970 | 40.1689 | 24.5464 | 5.43886 | 4.01498 | 6.26119 | heuristic |
| SCA3-3 | 2 | 12 | 0.427 | 19.1620 | 39.3667 | 27.4995 | 7.85984 | 7.23045 | 7.97137 | heuristic |
| SCA3-4 | 1 | 16 | 0.469 | 32.5866 | 49.0372 | 40.6059 | 15.06400 | 10.47358 | 16.81776 | heuristic |
| SCA3-4 | 2 | 15 | 0.421 | 17.6498 | 36.8306 | 22.6625 | 2.17220 | 1.37642 | 2.81637 | heuristic |
| SCA3-4 | 3 | 15 | 0.252 | 10.1295 | 20.5703 | 13.0465 | 0.91700 | 0.78152 | 1.23175 | heuristic |
| SCA3-5 | 0 | 17 | 0.448 | 17.5956 | 35.9064 | 21.8301 | 1.74020 | 1.22191 | 2.61662 | heuristic |
| SCA3-5 | 1 | 16 | 0.449 | 29.9495 | 50.1293 | 38.9735 | 11.60129 | 7.80759 | 13.86864 | heuristic |
| SCA3-5 | 2 | 13 | 0.509 | 23.0982 | 47.4202 | 31.1243 | 4.80543 | 4.02323 | 5.64569 | heuristic |
| SCA3-6 | 0 | 13 | 0.057 | 1.9728 | 3.7763 | 2.6674 | 0.09363 | 0.06340 | 0.11440 | heuristic |
| SCA3-6 | 1 | 11 | 0.309 | 14.3188 | 28.3155 | 19.1839 | 3.29914 | 3.16402 | 3.56246 | heuristic |
| SCA3-6 | 3 | 16 | 0.406 | 16.9849 | 36.2083 | 21.0542 | 4.90750 | 4.78439 | 4.99979 | heuristic |
| SCA3-7 | 1 | 14 | 0.341 | 12.1795 | 23.5773 | 14.5391 | 0.41446 | 0.12799 | 0.71675 | heuristic |
| SCA3-7 | 2 | 16 | 0.546 | 47.6122 | 59.9676 | 53.8685 | 27.99374 | 26.35267 | 29.08069 | heuristic |
| SCA3-7 | 3 | 15 | 0.493 | 22.1966 | 49.0345 | 31.9071 | 4.73966 | 4.07875 | 5.59982 | heuristic |
| SCA3-8 | 0 | 11 | 0.017 | 0.6174 | 1.1496 | 0.8371 | 0.04602 | 0.04522 | 0.05050 | heuristic |
| SCA3-8 | 1 | 17 | 0.485 | 32.3417 | 51.2307 | 40.7244 | 13.85050 | 10.01248 | 15.80856 | heuristic |
| SCA3-8 | 2 | 15 | 0.415 | 16.3344 | 33.2417 | 20.2547 | 1.63313 | 1.33493 | 2.38267 | heuristic |
| SCA3-9 | 0 | 15 | 0.452 | 18.5867 | 38.4560 | 23.1649 | 2.37726 | 1.91111 | 2.76852 | heuristic |
| SCA3-9 | 1 | 16 | 0.472 | 28.4387 | 47.8878 | 38.4267 | 10.48176 | 9.08813 | 11.81447 | heuristic |
| SCA3-9 | 2 | 13 | 0.236 | 8.3451 | 16.4859 | 10.8577 | 0.52645 | 0.46286 | 0.72302 | heuristic |

Pooled mean over routes (unweighted): R 19.1226, none 35.3082, BATON 24.2927, gain c=0.10 6.10529, gain c=0.90 4.92565, UB 6.90998. Routes: 62.

Context: mean BATON minus fixed-order clairvoyant R (the value of information plus the handoff gap): 5.1702 per day.

## Breach days and the min-peak order

- Planned breach days: 23230 of 62000 route-days (37.47%).
- Share of breach days on which some order avoids the breach entirely (exact for m <= 9; ascending-g order otherwise): 10.7%.
- Share of breach days on which the min-peak (ascending-g) order avoids it: 10.7%.
- Mean extra km of the c = 0.90 chosen order on days where it differs from the planned order (route average of per-route means): 2.9048 km.
- Share of route-days where the c = 0.90 chosen order differs from the planned one: 22.26%.

## Exact vs heuristic (m <= 9)

- inst CON3-0 route 0 (m = 9): heuristic equals exact on 99.3% of days at c = 0.10 and 100.0% at c = 0.90.
- inst CON3-8 route 1 (m = 8): heuristic equals exact on 99.9% of days at c = 0.10 and 100.0% at c = 0.90.
- Heuristic capped (200-move) day counts: 0.

## Judgment calls

- Breach convention for re-sequenced orders: the first k (in the order in question) with W_k > B; B is the planned route's slack (order-independent).
- H and E are recomputed per order with the engine prices (LastMileCosts(), c_km = 0.10), as route_cost_schedules does for the order; the price c only prices extra travel. So the c = 0.90 case prices travel at the time-priced rate but keeps the engine's recourse prices.
- Gain is measured against the fixed-order clairvoyant R(planned), so it is a clairvoyant value of re-sequencing, not an online policy.
- Heuristic: candidates are the planned order and the ascending-g order, each improved by first-improvement or-opt/2-opt on total(order, day), with a 200-move cap; the min over these is a lower estimate of the clairvoyant gain. Each route uses a single demand draw (no common factors across routes).
- The UB ignores travel, so it is an upper bound on the gain only if no order is shorter than the planned order; a shorter order would make the c > 0 gain exceed the UB. This was not checked separately.
- BATON online cost: ga1 fit_route at lam = 0 on 20,000 training days (seed 1,000,000 + position), evaluated on the 1000 test days with the planned order.
- Bootstrap resamples routes with replacement (2000 draws, seed 1); ratios are ratios of sums.
- Routes with m >= 10 use the heuristic for the UB as well; labelled in the `search` column (the UB column is heuristic whenever search = heuristic).
