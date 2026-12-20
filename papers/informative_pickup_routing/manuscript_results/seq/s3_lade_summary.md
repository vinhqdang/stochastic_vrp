# S3 (lade): LaDe empirical law, the S1 sample: cost of ignoring cross-area dependence (SIM_SPEC section 10)

Instances: 300 (sampled per city: jl 60, yt 60, sh 60, hz 60, cq 60); settings: 1; the same instances in every setting; budget 300 s per solve. P = scenario table of the law (merged by value); Q = product of its marginals; V_IND = sum_x P(x) c(pi^Q, x) is the expected cost of the policy optimal under independence, evaluated on the true law; bound = TV(P, Q) * osc_D, with osc_D the oscillation of D(x) = c(pi^Q, x) - c(pi~^P, x) over supp P u supp Q.

Shares are pooled over the solved rows of a setting, relative to sum(V_DP). Brackets: day-cluster bootstrap 95 % intervals (10,000 resamples of calendar dates pooled over cities, seed 0).

## Table

| - | rho | F | q | solved | skipped (time / states / product / error) | (V_IND-V_DP)/sum V_DP | bound/sum V_DP (% , bootstrap 95 %) | mean TV | mean chi2 | mean rows P / Q | share V_IND > V_DP |
|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| - | - | 8 | - | 300 | 0 / 0 / 0 / 0 | 0.0284 % [0.0127, 0.0476] | 0.9153 % [0.4461, 1.4435] | 0.0379 | 0.1601 | 6.7 / 13.6 | 0.170 |

## Check tables (solved rows violating each check; tolerance 1e-9; any violation is a bug)

| - | rho | F | q | V_IND >= V_DP | V_IND - V_DP <= bound | sum_P = V_DP | sum_Q = V_Q | chi2 = closed form | TV <= sqrt(chi2)/2 | Q = rho-0 table |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| - | - | 8 | - | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Reproduction of V_DP against the reference checkpoint

Reference: s1_instances.csv (fee 8, lam 1). Matched rows: 300; rows without a reference: 0. Max |V_DP - reference|: 0.000000000000 (must be <= 1e-9).

## Skips

| - | rho | F | q | time (> 300 s) | DP state limit | product (Q > 4096 rows) | other errors |
|---:|---:|---:|---:|---:|---:|---:|---:|
| - | - | 8 | - | 0 | 0 | 0 | 0 |

## Runs

Solved rows in total: 300; skipped rows: 0; jobs run in this invocation: 300.
Wall time of this invocation: 301 s.
