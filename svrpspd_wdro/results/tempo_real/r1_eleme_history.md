# R1 Ele.me, history days only (leave-one-day-out within days 1-14)

Pipeline and history check only. Evaluation days 15-28 were NOT read. This is not the confirmatory
Ele.me result; that requires the FROZEN COMMIT R gate (`--eleme-eval`).
Zones: K = 8 k-means zones fitted on history pickups (orders per day 8103.0).

## RMSE by estimator and checkpoint (mean over days, log-factor scale)

| checkpoint | prior | own | own_marginal | pooled |
|---|---|---|---|---|
| 10:00 | 0.12352 | 0.15367 | 0.16075 | 0.15697 |
| 12:00 | 0.12511 | 0.12473 | 0.12686 | 0.12573 |
| 14:00 | 0.13920 | 0.13429 | 0.13554 | 0.13458 |
| 17:00 | 0.14991 | 0.13723 | 0.13798 | 0.13811 |
| 19:00 | 0.25100 | 0.25693 | 0.25710 | 0.25790 |

Mean RMSE: own 0.16137, own_marginal 0.16365, pooled 0.16266, prior 0.15775. Days: 14.

## Estimand RD1 (bootstrap over days, 10,000 draws, seed 20261213)

| estimand | estimate | ci_lo | ci_hi | p_two_sided | decision |
|---|---|---|---|---|---|
| own_minus_pooled | -0.00129 | -0.00233 | -0.00039 | 0.00360 | equivalent |
| prior_minus_pooled | -0.00491 | -0.02037 | 0.01112 | 0.53040 | inconclusive |
| own_marginal_minus_pooled | 0.00099 | 0.00023 | 0.00175 | 0.01100 | pooled better |

Decision words as in the specification: 'pooled better' if CI95 lies above 0; 'equivalent' if CI95 lies inside +-2% of mean RMSE(own); otherwise 'inconclusive'. A CI wholly below 0 is reported as 'inconclusive' by that rule.

own = prior variance s_z^2 (primary, the specification's 'zone variance only'); own_marginal = prior variance s_c^2 + s_z^2 (sensitivity; chosen after the first run, not fixed in advance).

## RD1 by checkpoint (own minus pooled, primary)

| checkpoint | own_minus_pooled | ci_lo | ci_hi |
|---|---|---|---|
| 10:00 | -0.00330 | -0.00796 | 0.00081 |
| 12:00 | -0.00100 | -0.00243 | 0.00027 |
| 14:00 | -0.00029 | -0.00089 | 0.00037 |
| 17:00 | -0.00088 | -0.00156 | -0.00033 |
| 19:00 | -0.00096 | -0.00160 | -0.00041 |

## Moments per evaluated day (method of moments, history days only)

| day | s_c | s_z | n_base_days |
|---|---|---|---|
| 20200201 | 0.0739 | 0.1390 | 13 |
| 20200202 | 0.0673 | 0.1376 | 13 |
| 20200203 | 0.0711 | 0.1449 | 13 |
| 20200204 | 0.0741 | 0.1436 | 13 |
| 20200205 | 0.0735 | 0.1455 | 13 |
| 20200206 | 0.0736 | 0.1457 | 13 |
| 20200207 | 0.0724 | 0.1423 | 13 |
| 20200208 | 0.0721 | 0.1454 | 13 |
| 20200209 | 0.0742 | 0.1444 | 13 |
| 20200210 | 0.0691 | 0.1431 | 13 |
| 20200211 | 0.0730 | 0.1426 | 13 |
| 20200212 | 0.0742 | 0.1443 | 13 |
| 20200213 | 0.0746 | 0.1374 | 13 |
| 20200214 | 0.0289 | 0.1276 | 13 |

