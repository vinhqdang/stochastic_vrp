# S3 pilot, law lade (S1 sample: F 8, lam 1)

Jobs: 20 (solved 20, skipped 0); workers 3; pilot wall time 259.7 s.

| quantity | value |
|---|---:|
| mean seconds per solved job | 0.72 |
| max seconds per solved job | 6.30 |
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

Pilot shares (percent of sum V_DP, bootstrap 95 %): (V_IND - V_DP) = 0.0802 % [0.0000, 0.0894]; bound = 2.9735 % [0.0000, 3.3150].

## Projection (mean seconds per job x jobs / workers)

| run | jobs | projected wall time |
|---|---:|---:|
| lade full run (300 instances x 1 settings) | 300 | 0.02 h |

The projection uses the pilot's mean; the pilot covers the point setting only, so settings with other rho, F or CV can take longer. The 300 s budget bounds each solve; the maximum observed is shown above.
