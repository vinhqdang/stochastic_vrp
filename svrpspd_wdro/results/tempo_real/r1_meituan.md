# R1 Meituan (leave-one-day-out, 8 days)

Folds: leave-one-day-out over the 8 Meituan days. There are no untouched days, so this result
is disclosed as leave-one-day-out (EXPERIMENT_REAL.md section 5). Zones: da_id with >= 200 usable pickups/day.
Zones: 22. Checkpoints: 10:00, 12:00, 14:00, 17:00, 19:00.

## RMSE by estimator and checkpoint (mean over days, log-factor scale)

| checkpoint | prior | own | own_marginal | pooled |
|---|---|---|---|---|
| 10:00 | 0.07028 | 0.05743 | 0.07259 | 0.06671 |
| 12:00 | 0.07812 | 0.06303 | 0.06630 | 0.05196 |
| 14:00 | 0.07269 | 0.04861 | 0.05470 | 0.04884 |
| 17:00 | 0.06644 | 0.05943 | 0.06947 | 0.06853 |
| 19:00 | 0.07307 | 0.08347 | 0.09141 | 0.09156 |

Mean RMSE: own 0.06239, own_marginal 0.07089, pooled 0.06552, prior 0.07212. Days: 8.

## Estimand RD1 (bootstrap over days, 10,000 draws, seed 20261213)

| estimand | estimate | ci_lo | ci_hi | p_two_sided | decision |
|---|---|---|---|---|---|
| own_minus_pooled | -0.00313 | -0.00729 | 0.00009 | 0.06020 | inconclusive |
| prior_minus_pooled | 0.00660 | -0.00481 | 0.01805 | 0.27200 | inconclusive |
| own_marginal_minus_pooled | 0.00537 | 0.00440 | 0.00638 | 0.00010 | pooled better |

Decision words as in the specification: 'pooled better' if CI95 lies above 0; 'equivalent' if CI95 lies inside +-2% of mean RMSE(own); otherwise 'inconclusive'. A CI wholly below 0 is reported as 'inconclusive' by that rule.

own = prior variance s_z^2 (primary, the specification's 'zone variance only'); own_marginal = prior variance s_c^2 + s_z^2 (sensitivity; chosen after the first run, not fixed in advance).

## RD1 by checkpoint (own minus pooled, primary)

| checkpoint | own_minus_pooled | ci_lo | ci_hi |
|---|---|---|---|
| 10:00 | -0.00927 | -0.02131 | -0.00051 |
| 12:00 | 0.01106 | 0.00397 | 0.01911 |
| 14:00 | -0.00023 | -0.00228 | 0.00180 |
| 17:00 | -0.00911 | -0.01694 | -0.00311 |
| 19:00 | -0.00810 | -0.01454 | -0.00311 |

## Moments per evaluated day (method of moments, history days only)

| day | s_c | s_z | n_base_days |
|---|---|---|---|
| 20221017 | 0.0818 | 0.0421 | 7 |
| 20221018 | 0.0851 | 0.0414 | 7 |
| 20221019 | 0.0847 | 0.0420 | 7 |
| 20221020 | 0.0846 | 0.0407 | 7 |
| 20221021 | 0.0871 | 0.0398 | 7 |
| 20221022 | 0.0679 | 0.0396 | 7 |
| 20221023 | 0.0669 | 0.0352 | 7 |
| 20221024 | 0.0833 | 0.0420 | 7 |

