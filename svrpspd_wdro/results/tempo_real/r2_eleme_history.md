# R2 Ele.me, history days only (leave-one-day-out within days 1-14)

Pipeline and history check only; evaluation days 15-28 were NOT read. Not the confirmatory Ele.me result.
Grid: eleme_cell_500m_x2, units: 778 cells with >= 5 pickups/day on history days.

## RD2, primary orientation (0): saving of TEMPO (hier_eb) over per-vehicle learning (route), % of fixed-law cost

| family | instances | days | rd2_saving_pct | ci_lo | ci_hi | p_two_sided | holm_p | decision | gap_closed_route | gap_closed_hier_eb |
|---|---|---|---|---|---|---|---|---|---|---|
| City | 19 | 14 | 0.4281 | -1.6339 | 3.0833 | 0.6726 | 1.0000 | inconclusive | -0.6362 | -0.1603 |
| Dethloff | 40 | 14 | 0.1301 | -2.3594 | 2.5294 | 0.9036 | 1.0000 | inconclusive | 0.0110 | 0.0512 |
| SalhiNagy | 14 | 14 | -3.5080 | -8.6072 | 1.1511 | 0.1468 | 0.4404 | inconclusive | 0.9723 | 0.5754 |

Cost means per day (orientation 0):

| family | fixed_mean | route_mean | hier_eb_mean | known_mean |
|---|---|---|---|---|
| City | 59.353 | 59.578 | 59.410 | 58.999 |
| Dethloff | 193.955 | 193.799 | 193.229 | 179.773 |
| SalhiNagy | 95.139 | 88.266 | 91.071 | 88.070 |

## Secondary: four map orientations

| orient | family | rd2_saving_pct | ci_lo | ci_hi | decision | gap_closed_route | gap_closed_hier_eb |
|---|---|---|---|---|---|---|---|
| 0 | City | 0.4281 | -1.6339 | 3.0833 | inconclusive | -0.6362 | -0.1603 |
| 0 | Dethloff | 0.1301 | -2.3594 | 2.5294 | inconclusive | 0.0110 | 0.0512 |
| 0 | SalhiNagy | -3.5080 | -8.6072 | 1.1511 | inconclusive | 0.9723 | 0.5754 |

