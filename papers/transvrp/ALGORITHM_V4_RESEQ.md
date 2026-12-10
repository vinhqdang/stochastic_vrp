# TRANSVRP v4: peak-aware re-sequencing recourse (design, 2026-12-10)

Chosen by the author on 2026-12-10 from `LIT_GAPS_SYNTHESIS.md` (direction D1).

## 1. Problem
A planned route visits m customers; at stop j the vehicle unloads a random delivery d_j and
loads a random pickup p_j (revealed on arrival). Engine convention: with slack B, the route
breaches at the first stop k with Σ_{j≤k}(p_j − d_j) > B (emergency cost E_k); before that the
dispatcher may hand off the rest of the route (H_k). New: after any stop the dispatcher may
also **re-sequence the remaining stops**. In pure delivery the load only falls, so order
affects travel only; with simultaneous pickups the order sets the load peak, so a new order
can avoid an overflow without a standby vehicle, at the price of extra travel.

## 2. Structure to establish
- Deterministic min-peak order (all p, d known, start load L): stops with p_j ≤ d_j first in
  increasing p_j, then stops with p_j > d_j in decreasing d_j (Johnson-type exchange
  argument; Abdel-Wahab & Kameda type result, to be checked against the literature and
  against brute force).
- Stochastic version: an exchange argument for the order that minimises the overflow
  probability (or expected recourse cost) of the remaining stops under independent or
  one-factor demand: when does the index rule stay optimal, and when not.
- Value of re-sequencing versus handoff: conditions under which re-sequencing dominates.

## 3. Go/no-go G-R0 (before any policy is designed)
Clairvoyant value of re-sequencing on the benchmark routes, with full demand of the day
known at the depot:
- fixed-order clairvoyant: min(no-handoff cost, cheapest handoff before the first breach)
  (the existing "oracle");
- re-sequencing clairvoyant: best over orders of (extra travel cost + fixed-order
  clairvoyant recourse cost of that order); exact by brute force for m ≤ 9, otherwise a
  heuristic (min-peak order, planned order, and travel-aware local search), which gives a
  lower estimate of the true clairvoyant gain; an upper bound ignoring travel is also
  reported.
- Travel priced at the engine's c_km = 0.10 $/km and at a time-priced c_km = 0.90 $/km
  (driver wage 20 $/h at 25 km/h added), because the engine price makes extra travel nearly
  free and would flatter re-sequencing.
- Rule: if the travel-aware clairvoyant gain at the time-priced c_km is below 3% of the
  expected online BATON recourse cost on the same routes, D1 is dropped.
