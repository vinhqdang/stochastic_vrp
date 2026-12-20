# S2c pilot (20 fixed instances, LaDe point: CV 4.82, rho 0.17, F 8, q 0.5)

Jobs: 20 (solved 20, skipped 0); workers 3; pilot wall time 405.1 s.

| quantity | value |
|---|---:|
| mean seconds per solved job (V_DP, P4, P5, P5o, P4e) | 4.25 |
| max seconds per solved job | 29.50 |
| skipped jobs | 0 |

Reproduction check against s2b_instances.csv (same instances, LaDe point): matched 20 rows, missing 0; max |diff| V_DP 0.000000000000, P4 0.000000000000, P5 0.000000000000.

## Projection (mean seconds per job x jobs / workers; LaDe point timing applied to all settings)

| run | jobs | projected wall time |
|---|---:|---:|
| S2b full grid, 150 instances x 24 settings | 3600 | 1.42 h |
| S2b reduced, 15 per city (75 instances) x 24 | 1800 | 0.71 h |
| S2 extension, 150 instances x 27 settings | 4050 | 1.60 h |

The projection uses the LaDe point only; other settings (F, rho, CV) change the DP size and may take longer. Per-solve budget 300 s: the maximum observed is shown above.
