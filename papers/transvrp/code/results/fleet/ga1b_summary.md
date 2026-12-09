# G-A1b summary: clearing_all, resolve and static in hindsight (prototype)

Follow-up to `ga1_summary.md` (G-A1), design section 9. Same fleet, same test days (2,000 joint days, seed 7), same training (N = 20,000 per route), same parameters and grid. Code: `papers/transvrp/code/transvrp/fleet/ga1.py` (`--variant b`).

## Policies

- `clearing` (G-A1, unchanged): smallest grid price with other routes' expected demand <= j - 1.
- `clearing_all`: smallest grid price with demand <= j, the demand summed over the OTHER running routes (as in clearing) plus the deciding route's indicator 1{C^lam > H + lam}.
- `resolve`: argmax over the grid of min(C_r^lam, H + lam) + sum over other running routes of their value at lam - lam j (value = C^lam at the last completed stop, V_lagr if none completed); ties to the smallest price.
- `static_oracle_lam`: the best fixed static price in hindsight, chosen per K from the grid on the TEST days (optimistic reference, tuned on test days).

Breach rate candidates: {0.3: [0.466, 0.429, 0.2245, 0.5115, 0.5105, 0.162, 0.129, 0.4415, 0.5125, 0.33, 0.4355, 0.3015, 0.242, 0.081, 0.3895, 0.496, 0.459, 0.385, 0.515, 0.411]}; a used = 0.3.

## Self-checks at K = R (= 20)

- clearing_all_max_abs_cost_dev_vs_fcfs: 0
- clearing_all_max_abs_handoff_dev_vs_fcfs: 0
- clearing_all_share_lam_gt0: 0
- resolve_max_abs_cost_dev_vs_fcfs: 0
- resolve_max_abs_handoff_dev_vs_fcfs: 0
- resolve_share_lam_gt0: 5.39415e-06
- decision_events: 370772

## Table (all K)

| K | policy_or_bound | mean_cost | stderr | mean_handoffs_per_day |
|---|---|---|---|---|
| 0 | none | 660.3914 | 14.7690 | 0.000 |
| 0 | fcfs | 660.3914 | 14.7690 | 0.000 |
| 0 | static | 660.3914 | 14.7690 | 0.000 |
| 0 | clearing | 660.3914 | 14.7690 | 0.000 |
| 0 | clearing_all | 660.3914 | 14.7690 | 0.000 |
| 0 | resolve | 660.3914 | 14.7690 | 0.000 |
| 0 | static_oracle_lam | 660.3914 | 14.7690 | 0.000 |
| 0 | clairvoyant_topK_bound | 660.3914 | 14.7690 | n/a |
| 0 | lagrangian_est_test | 660.3914 | 14.7690 | 0.000 |
| 0 | lagrangian_est_train | 687.6729 | n/a | n/a |
| 1 | none | 660.3914 | 14.7690 | 0.000 |
| 1 | fcfs | 644.9592 | 14.1338 | 0.840 |
| 1 | static | 633.6743 | 14.0937 | 0.491 |
| 1 | clearing | 647.5246 | 14.3920 | 0.365 |
| 1 | clearing_all | 647.5246 | 14.3920 | 0.365 |
| 1 | resolve | 631.7053 | 14.0371 | 0.672 |
| 1 | static_oracle_lam | 633.6743 | 14.0937 | 0.491 |
| 1 | clairvoyant_topK_bound | 606.3076 | 14.1217 | n/a |
| 1 | lagrangian_est_test | 600.7431 | 14.1811 | 1.178 |
| 1 | lagrangian_est_train | 625.9912 | n/a | n/a |
| 2 | none | 660.3914 | 14.7690 | 0.000 |
| 2 | fcfs | 625.8851 | 13.5292 | 1.579 |
| 2 | static | 610.1535 | 13.5549 | 1.026 |
| 2 | clearing | 621.5488 | 13.6952 | 1.066 |
| 2 | clearing_all | 621.5487 | 13.6952 | 1.066 |
| 2 | resolve | 608.4416 | 13.4336 | 1.335 |
| 2 | static_oracle_lam | 610.1535 | 13.5549 | 1.026 |
| 2 | clairvoyant_topK_bound | 568.6407 | 13.5577 | n/a |
| 2 | lagrangian_est_test | 555.5722 | 13.6684 | 2.314 |
| 2 | lagrangian_est_train | 579.8856 | n/a | n/a |
| 4 | none | 660.3914 | 14.7690 | 0.000 |
| 4 | fcfs | 584.5451 | 12.4042 | 2.866 |
| 4 | static | 570.7567 | 12.5544 | 2.044 |
| 4 | clearing | 579.0037 | 12.5659 | 2.334 |
| 4 | clearing_all | 579.0245 | 12.5664 | 2.334 |
| 4 | resolve | 571.5015 | 12.3662 | 2.594 |
| 4 | static_oracle_lam | 570.7567 | 12.5544 | 2.044 |
| 4 | clairvoyant_topK_bound | 509.1778 | 12.4456 | n/a |
| 4 | lagrangian_est_test | 483.4648 | 12.8003 | 3.768 |
| 4 | lagrangian_est_train | 506.3451 | n/a | n/a |
| 20 | none | 660.3914 | 14.7690 | 0.000 |
| 20 | fcfs | 429.0407 | 7.9144 | 7.385 |
| 20 | static | 429.0407 | 7.9144 | 7.385 |
| 20 | clearing | 429.0407 | 7.9144 | 7.385 |
| 20 | clearing_all | 429.0407 | 7.9144 | 7.385 |
| 20 | resolve | 429.0407 | 7.9144 | 7.385 |
| 20 | static_oracle_lam | 429.0407 | 7.9144 | 7.385 |
| 20 | clairvoyant_topK_bound | 325.7224 | 7.3386 | n/a |
| 20 | lagrangian_est_test | 429.0407 | 7.9144 | 7.385 |
| 20 | lagrangian_est_train | 441.3668 | n/a | n/a |

## Per-K comparison (K in 1, 2, 4)

Paired differences are over the 2,000 test days: `vs fcfs` = fcfs - policy and `vs static` = static - policy (positive = the policy is cheaper), each with its standard error. Gap-closed shares = (fcfs - policy) / (fcfs - reference), for the clairvoyant bound and the test Lagrangian estimate.

### K = 1

fcfs gap: 6.37% above the clairvoyant bound (606.3076); 7.36% above the test Lagrangian estimate (600.7431).

| policy | mean_cost (se) | handoffs/day | fcfs - policy (se) | static - policy (se) | closed vs clairvoyant | closed vs Lagrangian test |
|---|---|---|---|---|---|---|
| none | 660.3914 (14.7690) | 0.000 | -15.4322 (0.9946) | -26.7172 (0.9177) | -0.399 | -0.349 |
| fcfs | 644.9592 (14.1338) | 0.840 | 0.0000 (0.0000) | -11.2850 (0.8361) | n/a | n/a |
| static | 633.6743 (14.0937) | 0.491 | 11.2850 (0.8361) | 0.0000 (0.0000) | 0.292 | 0.255 |
| clearing | 647.5246 (14.3920) | 0.365 | -2.5654 (0.9036) | -13.8504 (0.7675) | -0.066 | -0.058 |
| clearing_all | 647.5246 (14.3920) | 0.365 | -2.5654 (0.9036) | -13.8504 (0.7675) | -0.066 | -0.058 |
| resolve | 631.7053 (14.0371) | 0.672 | 13.2539 (0.8748) | 1.9689 (0.5071) | 0.343 | 0.300 |
| static_oracle_lam (lam = 47.95) | 633.6743 (14.0937) | 0.491 | 11.2850 (0.8361) | 0.0000 (0.0000) | 0.292 | 0.255 |

### K = 2

fcfs gap: 10.07% above the clairvoyant bound (568.6407); 12.66% above the test Lagrangian estimate (555.5722).

| policy | mean_cost (se) | handoffs/day | fcfs - policy (se) | static - policy (se) | closed vs clairvoyant | closed vs Lagrangian test |
|---|---|---|---|---|---|---|
| none | 660.3914 (14.7690) | 0.000 | -34.5063 (1.6406) | -50.2379 (1.4856) | -0.603 | -0.491 |
| fcfs | 625.8851 (13.5292) | 1.579 | 0.0000 (0.0000) | -15.7316 (1.0475) | n/a | n/a |
| static | 610.1535 (13.5549) | 1.026 | 15.7316 (1.0475) | 0.0000 (0.0000) | 0.275 | 0.224 |
| clearing | 621.5488 (13.6952) | 1.066 | 4.3363 (1.0807) | -11.3953 (0.7330) | 0.076 | 0.062 |
| clearing_all | 621.5487 (13.6952) | 1.066 | 4.3364 (1.0807) | -11.3952 (0.7330) | 0.076 | 0.062 |
| resolve | 608.4416 (13.4336) | 1.335 | 17.4435 (1.0570) | 1.7119 (0.6204) | 0.305 | 0.248 |
| static_oracle_lam (lam = 39.96) | 610.1535 (13.5549) | 1.026 | 15.7316 (1.0475) | 0.0000 (0.0000) | 0.275 | 0.224 |

### K = 4

fcfs gap: 14.80% above the clairvoyant bound (509.1778); 20.91% above the test Lagrangian estimate (483.4648).

| policy | mean_cost (se) | handoffs/day | fcfs - policy (se) | static - policy (se) | closed vs clairvoyant | closed vs Lagrangian test |
|---|---|---|---|---|---|---|
| none | 660.3914 (14.7690) | 0.000 | -75.8463 (2.7574) | -89.6347 (2.4687) | -1.006 | -0.750 |
| fcfs | 584.5451 (12.4042) | 2.866 | 0.0000 (0.0000) | -13.7884 (1.1936) | n/a | n/a |
| static | 570.7567 (12.5544) | 2.044 | 13.7884 (1.1936) | 0.0000 (0.0000) | 0.183 | 0.136 |
| clearing | 579.0037 (12.5659) | 2.334 | 5.5413 (1.1638) | -8.2471 (0.8075) | 0.074 | 0.055 |
| clearing_all | 579.0245 (12.5664) | 2.334 | 5.5205 (1.1641) | -8.2678 (0.8072) | 0.073 | 0.055 |
| resolve | 571.5015 (12.3662) | 2.594 | 13.0436 (1.0415) | -0.7448 (0.8094) | 0.173 | 0.129 |
| static_oracle_lam (lam = 31.97) | 570.7567 (12.5544) | 2.044 | 13.7884 (1.1936) | 0.0000 (0.0000) | 0.183 | 0.136 |

## Pass rule at K = 2, per new policy and per reference

PASS requires fcfs at least 3.0% above the reference AND the policy closing at least 50% of that gap. Judged separately for each reference.

| policy | reference | fcfs gap % | policy closes | result |
|---|---|---|---|---|
| clearing_all | clairvoyant bound | 10.07 | 0.076 | FAIL |
| clearing_all | test Lagrangian estimate | 12.66 | 0.062 | FAIL |
| resolve | clairvoyant bound | 10.07 | 0.305 | FAIL |
| resolve | test Lagrangian estimate | 12.66 | 0.248 | FAIL |

## Price used by the dynamic policies at K = 2 (decision events with a free vehicle)

| policy | events | q10 | q50 | q90 | q99 | max | share at lam = 0 | share at top grid price |
|---|---|---|---|---|---|---|---|---|
| clearing_all | 398465 | 0.000 | 15.984 | 47.952 | 55.944 | 79.920 | 0.445 | 0.000 |
| resolve | 306511 | 0.000 | 7.992 | 39.960 | 47.952 | 87.912 | 0.497 | 0.000 |

Runtime: 27.8 s.

