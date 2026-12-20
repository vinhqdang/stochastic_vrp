# S3 pilot, law s2b (LaDe point: CV 4.82, rho 0.17, F 8, q 0.5)

Jobs: 20 (solved 20, skipped 0); workers 3; pilot wall time 263.8 s.

| quantity | value |
|---|---:|
| mean seconds per solved job | 2.37 |
| max seconds per solved job | 15.66 |
| skipped jobs by reason | none |

Checks (violating rows; must be 0):

| check | rows violating |
|---|---:|
| V_IND >= V_DP | 0 |
| V_IND - V_DP <= bound | 0 |
| sum_P = V_DP | 0 |
| sum_Q = V_Q | 0 |
| chi2 = closed form | 0 |
| TV <= sqrt(chi2)/2 | 0 |
| Q = rho-0 table | 0 |

Reproduction of V_DP: matched 20, missing 0, max |diff| 0.000000000000 (must be <= 1e-9).

Pilot shares (percent of sum V_DP, bootstrap 95 %): (V_IND - V_DP) = 0.0012 % [0.0002, 0.0032]; bound = 0.0764 % [0.0092, 0.1522].

## Projection (mean seconds per job x jobs / workers)

| run | jobs | projected wall time |
|---|---:|---:|
| s2b full run (150 instances x 24 settings) | 3600 | 0.79 h |

The projection uses the pilot's mean; the pilot covers the point setting only, so settings with other rho, F or CV can take longer. The 300 s budget bounds each solve; the maximum observed is shown above.
