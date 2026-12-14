# R1 Ele.me evaluation days 15-28 (chronological)

Baseline and moments from history days 1-14 only. Confirmatory Ele.me result (section 3).

## RMSE by estimator and checkpoint (mean over days, log-factor scale)

| checkpoint | prior | own | own_marginal | pooled |
|---|---|---|---|---|
| 10:00 | 0.32014 | 0.23552 | 0.23295 | 0.21898 |
| 12:00 | 0.32991 | 0.12650 | 0.12434 | 0.11870 |
| 14:00 | 0.33959 | 0.11923 | 0.11795 | 0.11594 |
| 17:00 | 0.36440 | 0.14416 | 0.14340 | 0.14117 |
| 19:00 | 0.34943 | 0.18950 | 0.18931 | 0.18944 |

Mean RMSE: own 0.16298, own_marginal 0.16159, pooled 0.15685, prior 0.34069. Days: 14.

## Estimand RD1 (bootstrap over days, 10,000 draws, seed 20261213)

| estimand | estimate | ci_lo | ci_hi | p_two_sided | decision |
|---|---|---|---|---|---|
| own_minus_pooled | 0.00614 | 0.00274 | 0.00977 | 0.00010 | pooled better |
| prior_minus_pooled | 0.18385 | 0.13967 | 0.22679 | 0.00010 | pooled better |
| own_marginal_minus_pooled | 0.00474 | 0.00210 | 0.00749 | 0.00010 | pooled better |

Decision words as in the specification: 'pooled better' if CI95 lies above 0; 'equivalent' if CI95 lies inside +-2% of mean RMSE(own); otherwise 'inconclusive'. A CI wholly below 0 is reported as 'inconclusive' by that rule.

own = prior variance s_z^2 (primary, the specification's 'zone variance only'); own_marginal = prior variance s_c^2 + s_z^2 (sensitivity; chosen after the first run, not fixed in advance).

## RD1 by checkpoint (own minus pooled, primary)

| checkpoint | own_minus_pooled | ci_lo | ci_hi |
|---|---|---|---|
| 10:00 | 0.01654 | 0.00652 | 0.02677 |
| 12:00 | 0.00780 | 0.00381 | 0.01141 |
| 14:00 | 0.00329 | 0.00038 | 0.00612 |
| 17:00 | 0.00298 | 0.00112 | 0.00482 |
| 19:00 | 0.00006 | -0.00187 | 0.00216 |

## Moments per evaluated day (method of moments, history days only)

| day | s_c | s_z | n_base_days |
|---|---|---|---|
| 20200215 | 0.0699 | 0.1413 | 14 |
| 20200216 | 0.0699 | 0.1413 | 14 |
| 20200217 | 0.0699 | 0.1413 | 14 |
| 20200218 | 0.0699 | 0.1413 | 14 |
| 20200219 | 0.0699 | 0.1413 | 14 |
| 20200220 | 0.0699 | 0.1413 | 14 |
| 20200221 | 0.0699 | 0.1413 | 14 |
| 20200222 | 0.0699 | 0.1413 | 14 |
| 20200223 | 0.0699 | 0.1413 | 14 |
| 20200224 | 0.0699 | 0.1413 | 14 |
| 20200225 | 0.0699 | 0.1413 | 14 |
| 20200226 | 0.0699 | 0.1413 | 14 |
| 20200227 | 0.0699 | 0.1413 | 14 |
| 20200228 | 0.0699 | 0.1413 | 14 |

