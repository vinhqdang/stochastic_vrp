# G-R1: online value of re-sequencing and the planning-versus-recourse control

Routes: 62 (all eligible), 500 test days each (seed 3026 + position), one-factor lognormal demand (a = 0.3, rho = 0.5), c = 0.9 $/km for extra travel. Runtime 12.5 min.

## Pre-stated rule and verdict

GO iff (c) beats (b) by at least 3% of (b)'s pooled cost with the 95% route-bootstrap CI of the difference excluding 0.

- All routes: (c)-(b) = -0.50% of (b) (CI [-1.32%, 0.37%]). **NO-GO (not a recourse-paper result)**.
- Routes with breach rate in [5%, 50%] (42 routes): (c)-(b) = -0.76% (CI [-1.56%, -0.06%]). NO-GO.

## Pooled costs per route-day

| quantity | per route-day | ratio to BATON |
|---|---|---|
| BATON online (planned order) | 24.3314 | 1.000 |
| none (planned order) | 35.5073 | 1.459 |
| fixed-order clairvoyant R(planned) | 19.2958 | 0.793 |
| (a) planned order fixed | 26.7733 | 1.100 |
| (b) static peak-aware order | 25.4397 | 1.046 |
| (c) dynamic re-sequencing | 25.3129 | 1.040 |

## Paired contrasts (ratio of sums, route-bootstrap 95% CI, 2000 draws, seed 1)

| contrast | relative to | point | CI low | CI high | breach band point | breach band CI |
|---|---|---|---|---|---|---|
| (b)-(a) vs (a) | (a) | -4.98% | -9.27% | -1.09% | -2.67% | [-6.32%, 1.00%] |
| (c)-(b) vs (b) | (b) | -0.50% | -1.32% | 0.37% | -0.76% | [-1.56%, -0.06%] |
| (c)-(a) vs (a) | (a) | -5.45% | -9.70% | -1.71% | -3.41% | [-6.75%, -0.08%] |
| (a)-BATON vs BATON | BATON | 10.04% | 7.85% | 12.71% | 13.89% | [10.92%, 17.37%] |

## Re-ordering, breaches and handoffs

| variant | breach share | handoff share | adopted re-order share | final order differs from plan | mean extra km when it differs |
|---|---|---|---|---|---|
| (a) | 0.058 | 0.426 | 0.000 | 0.000 | nan km |
| (b) | 0.042 | 0.426 | 0.000 | 0.516 | 1.640 km |
| (c) | 0.042 | 0.424 | 0.571 | 0.528 | 1.168 km |

Shares are route averages of day shares. Breach share is the route-day share with W_k > B in the realised order.

## Share of the clairvoyant gain captured

Clairvoyant re-sequencing gain (G-R0 quantity at c = 0.90, on these days, exact for m <= 9 and heuristic otherwise): 5.0091 per route-day.
- Captured by (b) relative to (a): 26.6% of the gain.
- Captured by (c) relative to (a): 29.2% of the gain.
Captured = (cost(a) - cost(v)) / clairvoyant gain. A value above 100% is possible, since the online policy can benefit from its own decisions in ways the clairvoyant G-R0 gain does not bound; it is a ratio, not a proof of dominance.

