# R2 Ele.me evaluation days 15-28 (chronological)

Baselines and variances from history days 1-14 only (confirmatory Ele.me result, section 4).
Grid: eleme_cell_500m_x2, units: 778.

## RD2, primary orientation (0): saving of TEMPO (hier_eb) over per-vehicle learning (route), % of fixed-law cost

| family | instances | days | rd2_saving_pct | ci_lo | ci_hi | p_two_sided | holm_p | decision | gap_closed_route | gap_closed_hier_eb |
|---|---|---|---|---|---|---|---|---|---|---|
| City | 19 | 14 | 0.3682 | -2.2801 | 3.1685 | 0.7604 | 1.0000 | inconclusive | 0.1850 | 0.3010 |
| Dethloff | 40 | 14 | 1.0201 | -0.9227 | 3.0574 | 0.2932 | 0.8796 | inconclusive | 0.4306 | 0.5236 |
| SalhiNagy | 14 | 14 | -0.7606 | -4.9665 | 3.2402 | 0.6814 | 1.0000 | inconclusive | 0.7323 | 0.6766 |

Cost means per day (orientation 0):

| family | fixed_mean | route_mean | hier_eb_mean | known_mean |
|---|---|---|---|---|
| City | 136.371 | 135.230 | 134.515 | 130.206 |
| Dethloff | 297.907 | 282.121 | 278.712 | 261.250 |
| SalhiNagy | 174.068 | 158.497 | 159.682 | 152.805 |

## Secondary: four map orientations

| orient | family | rd2_saving_pct | ci_lo | ci_hi | decision | gap_closed_route | gap_closed_hier_eb |
|---|---|---|---|---|---|---|---|
| 0 | City | 0.3682 | -2.2801 | 3.1685 | inconclusive | 0.1850 | 0.3010 |
| 0 | Dethloff | 1.0201 | -0.9227 | 3.0574 | inconclusive | 0.4306 | 0.5236 |
| 0 | SalhiNagy | -0.7606 | -4.9665 | 3.2402 | inconclusive | 0.7323 | 0.6766 |

