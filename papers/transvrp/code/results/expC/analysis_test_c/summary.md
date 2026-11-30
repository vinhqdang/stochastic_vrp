# EXPERIMENT C analysis (test_c)

eval set: test_c; eval commit: 9fa10d50b34bb82d40e8df6b4f73fc9343a7124c; family line TEST_C FAMILY CLOSED: family=[C1-B,C1-R,C2-B,C2-R,C3-B,C3-R,C4-B,C4-R,C7] descriptive=[C5,C6] dropped=[cdp:g_cdp_node,cdp_true:g_cdp_node] references=[baton,ladder,ppo_b] fidelity_sha256=add9f752cec1af49a4cc0013a278a9e9fbf477a2b82757caf987a0061e5a208e manifests_sha256=a7d501b84a881ec54e5411c6fc4e5e242dc93ff3340607e393d5ade9b7d8bb7a code_sha256=cb9d59aa168e8ac4ce059bf0370f41e2ec8f46c8f630eda1ce47ea8b54573888 analysis_sha256=1e45f1bd50e32d7563596799a4e691da3e3a85e652e94d33445e03d306db4a58

- note: gate items dropped by the pinned line (arm:gate): ['cdp:g_cdp_node', 'cdp_true:g_cdp_node']

## Family C (11 contrasts, Holm)

| id | role | a | b | world | margin | n | mean | median | ci95_lo | ci95_hi | holm_lo | holm_hi | ci90_lo | ci90_hi | n_better | p_raw | p_holm | classification | holm_k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1-B | family | c_boost_F1_w6 | c_boost_F0_w6 | W6 | 0.25 | 20 | 0.127 | 0.1215 | 0.07489 | 0.1791 | 0.04916 | 0.2048 | 0.08395 | 0.1701 | 18 | 4.768e-05 | 0.0002861 | equivalent | 9 |
| C1-R | family | c_rlsm_F1_w6 | c_rlsm_F0_w6 | W6 | 0.25 | 20 | 0.1298 | 0.1404 | 0.0873 | 0.1723 | 0.06631 | 0.1933 | 0.0947 | 0.1649 | 19 | 9.537e-06 | 6.676e-05 | equivalent | 9 |
| C2-B | family | c_boost_F1_w6 | c_boost_F0n_w6 | W6 | 0.25 | 20 | -0.07343 | -0.0117 | -0.174 | 0.02713 | -0.2236 | 0.07679 | -0.1565 | 0.009645 | 9 | 0.2774 | 0.8321 | equivalent | 9 |
| C2-R | family | c_rlsm_F1_w6 | c_rlsm_F0n_w6 | W6 | 0.25 | 20 | -0.1309 | -0.08252 | -0.2414 | -0.02031 | -0.296 | 0.03428 | -0.2222 | -0.03954 | 7 | 0.04405 | 0.1762 | equivalent | 9 |
| C3-B | family | c_boost_F2_w6 | c_boost_F1_w6 | W6 | 0.25 | 20 | 0.5829 | 0.503 | 0.4515 | 0.7143 | 0.3866 | 0.7792 | 0.4743 | 0.6914 | 20 | 1.907e-06 | 1.717e-05 | better | 9 |
| C3-R | family | c_rlsm_F2_w6 | c_rlsm_F1_w6 | W6 | 0.25 | 20 | 0.5501 | 0.4791 | 0.4172 | 0.6829 | 0.3516 | 0.7486 | 0.4403 | 0.6598 | 20 | 1.907e-06 | 1.717e-05 | better | 9 |
| C4-B | family | c_boost_F3_w6 | c_boost_F2_w6 | W6 | 0.25 | 20 | -0.009148 | -0.03329 | -0.04278 | 0.02448 | -0.05938 | 0.04108 | -0.03693 | 0.01863 | 7 | 0.33 | 0.8321 | equivalent | 9 |
| C4-R | family | c_rlsm_F3_w6 | c_rlsm_F2_w6 | W6 | 0.25 | 20 | 0.002806 | -0.01231 | -0.02763 | 0.03324 | -0.04266 | 0.04827 | -0.02234 | 0.02795 | 8 | 0.8983 | 0.8983 | equivalent | 9 |
| C5 | descriptive | c_cdp_w6 | c_ladder_w6 | W6 | 0.7 | 20 | 0.9362 | 0.8049 | 0.7731 | 1.099 | nan | nan | 0.8015 | 1.071 | 20 | 1.907e-06 | nan | descriptive | nan |
| C6 | descriptive | c_full_w6 | c_cdp_w6 | W6 | 0.7 | 20 | -0.09581 | -0.05949 | -0.1642 | -0.02741 | nan | nan | -0.1523 | -0.0393 | 6 | 0.007296 | nan | descriptive | nan |
| C7 | family | c_full_w6 | c_dos_w6 | W6 | 0.7 | 20 | 0.2222 | 0.1509 | 0.07282 | 0.3716 | -0.0009361 | 0.4453 | 0.09879 | 0.3456 | 17 | 0.0002613 | 0.001307 | equivalent | 9 |

## Q1 share of gain (descriptive)

| learner | feature_set | n | share | share_ci95_lo | share_ci95_hi | delta_vs_f0 | ci95_lo | ci95_hi | p_raw |
|---|---|---|---|---|---|---|---|---|---|
| boost | F0n | 20 | 0.2842 | 0.1882 | 0.3706 | 0.1991 | 0.1029 | 0.2952 | 0.0002613 |
| boost | F1 | 20 | 0.1814 | 0.1243 | 0.2387 | 0.127 | nan | nan | nan |
| boost | F2 | 20 | 1.013 | 0.9654 | 1.056 | 0.7093 | nan | nan | nan |
| boost | F3 | 20 | 1 | 1 | 1 | 0.7003 | nan | nan | nan |
| rlsm | F0n | 20 | 0.3797 | 0.2761 | 0.4847 | 0.2591 | 0.1622 | 0.3559 | 1.907e-05 |
| rlsm | F1 | 20 | 0.1903 | 0.1368 | 0.2468 | 0.1298 | nan | nan | nan |
| rlsm | F2 | 20 | 0.9958 | 0.9503 | 1.034 | 0.6794 | nan | nan | nan |
| rlsm | F3 | 20 | 1 | 1 | 1 | 0.6822 | nan | nan | nan |

## Q2 summed-cost estimand per world (descriptive)

| world | contrast | n | included | excluded | mean | ci95_lo | ci95_hi |
|---|---|---|---|---|---|---|---|
| W0 | boost_F3 vs baton | 20 | 20 | 0 | -0.1369 | -0.1651 | -0.1101 |
| W0 | rlsm_F3 vs baton | 20 | 20 | 0 | -0.07515 | -0.1144 | -0.03483 |
| W0 | boost_F0 vs baton | 20 | 20 | 0 | -0.04122 | -0.05933 | -0.02281 |
| W0 | baton vs thr | 20 | 20 | 0 | -0.06021 | -0.08764 | -0.03263 |
| W0 | cdp vs baton | 20 | 20 | 0 | 0.05428 | 0.03203 | 0.07652 |
| W3 | boost_F3 vs baton | 20 | 20 | 0 | 0.5274 | 0.4 | 0.6682 |
| W3 | rlsm_F3 vs baton | 20 | 20 | 0 | 0.5832 | 0.4806 | 0.6964 |
| W3 | boost_F0 vs baton | 20 | 20 | 0 | -0.05532 | -0.07548 | -0.03499 |
| W3 | baton vs thr | 20 | 20 | 0 | 3.18 | 2.201 | 4.236 |
| W3 | cdp vs baton | 20 | 20 | 0 | 0.6681 | 0.5269 | 0.8117 |
| W6 | boost_F3 vs baton | 20 | 20 | 0 | 0.7343 | 0.5836 | 0.8973 |
| W6 | rlsm_F3 vs baton | 20 | 20 | 0 | 0.722 | 0.5831 | 0.8718 |
| W6 | boost_F0 vs baton | 20 | 20 | 0 | -0.0325 | -0.0575 | -0.008904 |
| W6 | baton vs thr | 20 | 20 | 0 | 6.723 | 4.837 | 8.717 |
| W6 | cdp vs baton | 20 | 20 | 0 | 0.9094 | 0.7408 | 1.087 |
| W9 | boost_F3 vs baton | 20 | 20 | 0 | 0.6374 | 0.4926 | 0.7927 |
| W9 | rlsm_F3 vs baton | 20 | 20 | 0 | 0.135 | -0.08768 | 0.3556 |
| W9 | boost_F0 vs baton | 20 | 20 | 0 | -0.04037 | -0.05765 | -0.0231 |
| W9 | baton vs thr | 20 | 20 | 0 | 10.77 | 8.097 | 13.62 |
| W9 | cdp vs baton | 20 | 20 | 0 | 0.8778 | 0.7316 | 1.042 |
| WS | boost_F3 vs baton | 20 | 20 | 0 | 1.213 | 1.008 | 1.406 |
| WS | rlsm_F3 vs baton | 20 | 20 | 0 | 1.207 | 1.034 | 1.371 |
| WS | boost_F0 vs baton | 20 | 20 | 0 | -0.05521 | -0.08796 | -0.02846 |
| WS | baton vs thr | 20 | 20 | 0 | 0.1106 | 0.05143 | 0.177 |
| WS | cdp vs baton | 20 | 20 | 0 | -4.995 | -7.605 | -2.932 |

## Q2 breach table (no recourse)

| world | breach_rate | routes_no_breach | routes |
|---|---|---|---|
| W0 | 0.3606 | 0 | 62 |
| W3 | 0.3748 | 0 | 62 |
| W6 | 0.3763 | 0 | 62 |
| W9 | 0.3745 | 0 | 62 |
| WS | 0.2663 | 6 | 62 |

## Q3 CDP against THR and CDP-true (descriptive)

| world | comparison | n | mean | median | ci95_lo | ci95_hi | n_better | p_raw |
|---|---|---|---|---|---|---|---|---|
| W0 | CDP vs THR | 20 | -0.006113 | -0.01794 | -0.03378 | 0.02155 | 8 | 0.4304 |
| W3 | CDP vs THR | 20 | 6.404 | 5.826 | 4.819 | 7.989 | 20 | 1.907e-06 |
| W6 | CDP vs THR | 20 | 11.02 | 10.65 | 8.452 | 13.58 | 20 | 1.907e-06 |
| W9 | CDP vs THR | 20 | 14.82 | 14.48 | 11.69 | 17.95 | 20 | 1.907e-06 |
| WS | CDP vs THR | 20 | -15.85 | -9.389 | -23.77 | -7.93 | 0 | 1.907e-06 |
| W6 | CDP-true vs CDP | 20 | -0.003186 | -0.001026 | -0.007226 | 0.0008533 | 8 | 0.06958 |

## Q4 PPO-long on the 12-route subset (descriptive)

| comparison | n | mean | median | ci95_lo | ci95_hi | n_better | p_raw |
|---|---|---|---|---|---|---|---|
| PPO-long vs FULL | 10 | -1.263 | -1.29 | -1.691 | -0.8353 | 0 | 0.001953 |
| PPO-long vs B's PPO | 10 | 0.188 | 0.08884 | -0.07617 | 0.4522 | 5 | 0.1562 |

## FULL's share of the BATON-to-oracle gap in W6

| n | excluded | mean_share | ci95_lo | ci95_hi |
|---|---|---|---|---|
| 20 | 0 | 0.05206 | 0.04263 | 0.06185 |
