# R2 Meituan (leave-one-day-out, 8 days)

Replay of the bike-share machinery on Meituan restaurants (see ev/real_r2.py). Leave-one-day-out;
no untouched days exist (disclosed). Units: restaurants with >= 5 usable pickups/day and a pickup on every day.
Units: 2210 restaurants. Orientation 0 is primary; orientations 1, 2, 4 are secondary.

## RD2, primary orientation (0): saving of TEMPO (hier_eb) over per-vehicle learning (route), % of fixed-law cost

| family | instances | days | rd2_saving_pct | ci_lo | ci_hi | p_two_sided | holm_p | decision | gap_closed_route | gap_closed_hier_eb |
|---|---|---|---|---|---|---|---|---|---|---|
| City | 16 | 8 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | equivalent | 0.0000 | 0.0000 |
| Dethloff | 40 | 8 | -1.2826 | -4.4234 | 1.7696 | 0.3620 | 1.0000 | inconclusive | 0.1379 | -0.1256 |
| SalhiNagy | 14 | 8 | -1.4822 | -6.9259 | 2.0646 | 0.4502 | 1.0000 | inconclusive | 0.5483 | -0.2107 |

Cost means per day (orientation 0):

| family | fixed_mean | route_mean | hier_eb_mean | known_mean |
|---|---|---|---|---|
| City | 35.716 | 35.716 | 35.716 | 35.410 |
| Dethloff | 169.360 | 168.541 | 170.106 | 163.423 |
| SalhiNagy | 75.752 | 74.509 | 76.230 | 73.484 |

## Secondary: four map orientations

| orient | family | rd2_saving_pct | ci_lo | ci_hi | decision | gap_closed_route | gap_closed_hier_eb |
|---|---|---|---|---|---|---|---|
| 0 | City | 0.0000 | 0.0000 | 0.0000 | equivalent | 0.0000 | 0.0000 |
| 0 | Dethloff | -1.2826 | -4.4234 | 1.7696 | inconclusive | 0.1379 | -0.1256 |
| 0 | SalhiNagy | -1.4822 | -6.9259 | 2.0646 | inconclusive | 0.5483 | -0.2107 |

