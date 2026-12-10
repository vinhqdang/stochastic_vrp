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

## 4. G-R0 result (2026-12-10): GO, with caveats

`code/results/reseq/gr0_summary.md` (62 routes × 1,000 days, one-factor lognormal, a = 0.3).
- **Min-peak rule.** The rule stated in §2 is wrong (fails on 17% of random instances; e.g.
  p = (4, 7), d = (5, 9)). Under the engine convention the peak after stop k is the prefix
  sum of g_j = p_j − d_j, so the exact deterministic rule is simply ascending g (verified on
  2,000 brute-force instances). This is elementary; the deterministic case carries no
  theorem. The theory must be about the stochastic order (random g, revealed online).
- **Clairvoyant value.** Mean per route-day: BATON online 24.29, fixed-order clairvoyant
  19.12, re-sequencing clairvoyant gain 4.93 at 0.90 $/km (6.11 at 0.10 $/km, 6.91 ignoring
  travel). Pooled gain / BATON = 20.3% (95% CI over routes 15.6–24.8%); 16.0% on routes with
  breach rate 5–50%. Exact search agrees with the heuristic on 99.3–100% of days (m = 8, 9).
- Only 10.7% of breach days can avoid the breach by re-ordering; the rest of the gain comes
  from moving the breach or the handoff to a cheaper position (E_k and H_k fall along the
  route). The chosen order differs from the plan on 22% of days, +2.9 km on those days.
- Caveat: a clairvoyant quantity divided by an online cost. GO means "worth an online
  policy", not "an online policy will pay".

## 5. G-R1: online value, and the control that decides novelty
The gain could come from better *planning* (the plan is travel-optimal, not peak-aware)
rather than from *recourse*. G-R1 separates the two with one common decision engine.
- Decision engine (same for every variant): one-step rollout. At each stop, with the
  revealed demands, draw S = 256 scenarios of the remaining stops from the posterior
  predictive of the one-factor model; for each candidate action estimate
  extra travel + cost of the base policy "continue in this order, never hand off" (E at the
  first breach), and compare with handing off now (H_k). Pick the cheapest.
- Variants: (a) planned order fixed; (b) static peak-aware order chosen once at the depot
  (scenario-average objective, local search), then fixed; (c) dynamic re-sequencing:
  candidates at each stop = current order, ascending conditional-mean g, and a travel-aware
  local search on the scenario average.
- Reference: BATON on the planned order; fixed-order clairvoyant.
- Rule (stated before the run, 0.90 $/km): GO for a recourse paper iff (c) beats (b) by at
  least 3% of (b)'s cost, pooled, with a 95% route-bootstrap CI excluding 0. If (b) captures
  most of the gain, the finding is "peak-aware planning", and the paper changes shape.

## 6. G-R1 result (2026-12-10): NO-GO for re-sequencing as recourse

`code/results/reseq/gr1_summary.md` (62 routes × 500 days; one-step rollout engine shared by
all variants; 0.90 $/km). Mean cost per route-day: BATON (planned order) 24.33; rollout with
(a) planned order 26.77, (b) one peak-aware order chosen at the depot 25.44, (c) dynamic
re-sequencing 25.31.
- (c) vs (b): −0.50% of (b), 95% CI [−1.32%, +0.37%]; on routes with breach rate 5–50%
  −0.76% [−1.56%, −0.06%]. Pre-stated rule (≥ 3% and CI below 0): **not met**.
- (b) delivers 91% of (c)'s improvement over (a). Online re-sequencing captures 29% of the
  clairvoyant gain of G-R0, a static order 27%.
- The value is in planning (a plan that accounts for the load peak), which the planning
  layer of BATON's paper (CVaR peak gates) already addresses. Re-sequencing as a new recourse
  action is not supported.
- Caveat: the shared rollout engine is 10% worse than BATON on the planned order, so the
  comparison is made with a weaker decision engine than BATON.
