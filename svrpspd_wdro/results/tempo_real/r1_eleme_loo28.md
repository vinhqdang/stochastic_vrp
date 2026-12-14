# R1 Ele.me secondary (leave-one-day-out, 28 days)

Secondary check only (section 3).

## RMSE by estimator and checkpoint (mean over days, log-factor scale)

| checkpoint | prior | own | own_marginal | pooled |
|---|---|---|---|---|
| 10:00 | 0.18949 | 0.17383 | 0.18362 | 0.16999 |
| 12:00 | 0.19550 | 0.11339 | 0.11499 | 0.11074 |
| 14:00 | 0.20649 | 0.11931 | 0.12003 | 0.11792 |
| 17:00 | 0.22796 | 0.13322 | 0.13363 | 0.13243 |
| 19:00 | 0.26730 | 0.21692 | 0.21744 | 0.21737 |

Mean RMSE: own 0.15134, own_marginal 0.15394, pooled 0.14969, prior 0.21735. Days: 28.

## Estimand RD1 (bootstrap over days, 10,000 draws, seed 20261213)

| estimand | estimate | ci_lo | ci_hi | p_two_sided | decision |
|---|---|---|---|---|---|
| own_minus_pooled | 0.00164 | -0.00048 | 0.00368 | 0.12240 | inconclusive |
| prior_minus_pooled | 0.06766 | 0.04287 | 0.09357 | 0.00010 | pooled better |
| own_marginal_minus_pooled | 0.00425 | 0.00283 | 0.00560 | 0.00010 | pooled better |

Decision words as in the specification: 'pooled better' if CI95 lies above 0; 'equivalent' if CI95 lies inside +-2% of mean RMSE(own); otherwise 'inconclusive'. A CI wholly below 0 is reported as 'inconclusive' by that rule.

own = prior variance s_z^2 (primary, the specification's 'zone variance only'); own_marginal = prior variance s_c^2 + s_z^2 (sensitivity; chosen after the first run, not fixed in advance).

## RD1 by checkpoint (own minus pooled, primary)

| checkpoint | own_minus_pooled | ci_lo | ci_hi |
|---|---|---|---|
| 10:00 | 0.00384 | -0.00348 | 0.01093 |
| 12:00 | 0.00265 | 0.00019 | 0.00528 |
| 14:00 | 0.00139 | 0.00001 | 0.00285 |
| 17:00 | 0.00079 | -0.00008 | 0.00165 |
| 19:00 | -0.00045 | -0.00188 | 0.00079 |

## Moments per evaluated day (method of moments, history days only)

| day | s_c | s_z | n_base_days |
|---|---|---|---|
| 20200201 | 0.1359 | 0.1518 | 27 |
| 20200202 | 0.1399 | 0.1516 | 27 |
| 20200203 | 0.1346 | 0.1545 | 27 |
| 20200204 | 0.1383 | 0.1537 | 27 |
| 20200205 | 0.1381 | 0.1561 | 27 |
| 20200206 | 0.1366 | 0.1552 | 27 |
| 20200207 | 0.1393 | 0.1526 | 27 |
| 20200208 | 0.1385 | 0.1570 | 27 |
| 20200209 | 0.1371 | 0.1576 | 27 |
| 20200210 | 0.1394 | 0.1541 | 27 |
| 20200211 | 0.1383 | 0.1582 | 27 |
| 20200212 | 0.1370 | 0.1585 | 27 |
| 20200213 | 0.1354 | 0.1572 | 27 |
| 20200214 | 0.1205 | 0.1556 | 27 |
| 20200215 | 0.1391 | 0.1571 | 27 |
| 20200216 | 0.1392 | 0.1569 | 27 |
| 20200217 | 0.1390 | 0.1582 | 27 |
| 20200218 | 0.1384 | 0.1580 | 27 |
| 20200219 | 0.1385 | 0.1581 | 27 |
| 20200220 | 0.1392 | 0.1538 | 27 |
| 20200221 | 0.1377 | 0.1553 | 27 |
| 20200222 | 0.1326 | 0.1560 | 27 |
| 20200223 | 0.1329 | 0.1578 | 27 |
| 20200224 | 0.1366 | 0.1577 | 27 |
| 20200225 | 0.1345 | 0.1567 | 27 |
| 20200226 | 0.1368 | 0.1552 | 27 |
| 20200227 | 0.1318 | 0.1547 | 27 |
| 20200228 | 0.1293 | 0.1535 | 27 |

