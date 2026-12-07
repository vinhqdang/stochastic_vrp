# G1 summary (data sufficiency)

Pass condition: >= 3 cities with >= 10 regions having >= 120 days with both deliveries and pickups (region-day level).

**Verdict: FAIL** (0 of 5 cities pass).

## Per city

| city | regions (pickup file) | regions (delivery file) | regions in both files | regions with any both-day | regions >= 120 both-days | city passes | both-days per region: p25 / median / p75 / max | courier-days in both files | couriers |
|---|---|---|---|---|---|---|---|---|---|
| sh | 30 | 52 | 9 | 9 | 9 | no | 148 / 153 / 154 / 161 | 2826 | 241 |
| hz | 31 | 51 | 9 | 9 | 9 | no | 183 / 184 / 184 / 184 | 2971 | 242 |
| cq | 30 | 48 | 1 | 1 | 1 | no | 178 / 178 / 178 / 178 | 2107 | 151 |
| jl | 15 | 4 | 0 | 0 | 0 | no | 0 / 0 / 0 / 0 | 34 | 3 |
| yt | 30 | 17 | 4 | 4 | 4 | no | 176 / 181 / 184 / 184 | 607 | 27 |

## Per region (both-days >= 120 first; full list in g1_regions.csv)

| city | region | both-days | AOIs | median deliveries | median pickups |
|---|---|---|---|---|---|
| sh | 54 | 161 | 614 | 174 | 584 |
| sh | 17 | 156 | 339 | 164 | 137 |
| sh | 8 | 154 | 402 | 329 | 170 |
| sh | 5 | 153 | 1058 | 165 | 902 |
| sh | 6 | 153 | 384 | 196 | 539 |
| sh | 42 | 153 | 473 | 423 | 26 |
| sh | 61 | 148 | 378 | 211 | 96 |
| sh | 21 | 147 | 568 | 172 | 391 |
| sh | 20 | 120 | 295 | 166 | 120 |
| hz | 4 | 184 | 391 | 184 | 375 |
| hz | 34 | 184 | 560 | 254 | 459 |
| hz | 82 | 184 | 400 | 269 | 278 |
| hz | 98 | 184 | 952 | 118 | 130 |
| hz | 94 | 184 | 531 | 330 | 284 |
| hz | 100 | 184 | 530 | 72 | 558 |
| hz | 14 | 183 | 821 | 59 | 309 |
| hz | 99 | 183 | 503 | 238 | 136 |
| hz | 75 | 161 | 204 | 167 | 171 |
| cq | 70 | 178 | 644 | 118 | 120 |
| yt | 111 | 184 | 1149 | 220 | 820 |
| yt | 115 | 184 | 443 | 70 | 107 |
| yt | 102 | 178 | 514 | 64 | 76 |
| yt | 118 | 172 | 437 | 16 | 156 |

## Data anomalies (counts, handled explicitly)

Missing times give NaN minutes (and are dropped by the leakage guard and the booked-count rule). Cross-day = the time's date differs from `ds`; kept with a day offset, never silently shifted.

- sh pickup: rows 1424406, ds 177, cross-day accept 60711 (before ds 60711, after ds 0), event cross-day 0, duplicate order_id 0, missing key fields none, missing times {'pickup_gps_time': 441333, 'accept_gps_time': 654425}
- sh delivery: rows 1483864, ds 184, cross-day accept 0 (before ds 0, after ds 0), event cross-day 6174, duplicate order_id 0, missing key fields none, missing times none
- hz pickup: rows 2130456, ds 184, cross-day accept 104101 (before ds 104101, after ds 0), event cross-day 0, duplicate order_id 0, missing key fields none, missing times {'pickup_gps_time': 747022, 'accept_gps_time': 1086734}
- hz delivery: rows 1861600, ds 184, cross-day accept 3 (before ds 0, after ds 3), event cross-day 14815, duplicate order_id 0, missing key fields none, missing times none
- cq pickup: rows 1172703, ds 184, cross-day accept 45951 (before ds 45951, after ds 0), event cross-day 0, duplicate order_id 0, missing key fields none, missing times {'pickup_gps_time': 322742, 'accept_gps_time': 547340}
- cq delivery: rows 931351, ds 184, cross-day accept 13 (before ds 0, after ds 13), event cross-day 41197, duplicate order_id 0, missing key fields none, missing times none
- jl pickup: rows 261801, ds 184, cross-day accept 7696 (before ds 7696, after ds 0), event cross-day 0, duplicate order_id 0, missing key fields none, missing times {'pickup_gps_time': 42053, 'accept_gps_time': 81832}
- jl delivery: rows 31415, ds 163, cross-day accept 0 (before ds 0, after ds 0), event cross-day 19, duplicate order_id 0, missing key fields none, missing times none
- yt pickup: rows 1146781, ds 184, cross-day accept 52941 (before ds 52941, after ds 0), event cross-day 0, duplicate order_id 0, missing key fields none, missing times {'pickup_gps_time': 239712, 'accept_gps_time': 412040}
- yt delivery: rows 206431, ds 184, cross-day accept 0 (before ds 0, after ds 0), event cross-day 2987, duplicate order_id 0, missing key fields none, missing times none
