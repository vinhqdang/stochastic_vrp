# TRANSVRP v3: recourse with a limited standby fleet (design, 2026-12-09)

Status: **design, before any code.** Supersedes `ALGORITHM_V2.md` as the main direction
(v2's predictive training may survive as a component; its G0 is still running).

## 1. Problem

A depot runs R planned routes on the same day. Route r has m_r stops, slack B_r, handoff
prices H_{r,k} and emergency prices E_{r,k} (as now). New: the depot holds **K standby
vehicles**. A handoff consumes one for the rest of the day. Emergency (surge) vehicles are
unlimited and expensive. Routes run in parallel on a common clock: route r finishes stop k
at time t_{r,k} (planned travel and service times). At each such event the dispatcher sees
every route's records so far and decides: continue, or hand off (only if a standby vehicle
is left). Objective: minimum expected total recourse cost of the day.

Handing off now is a stochastic investment: it removes a vehicle that a later, more
valuable handoff on another route may need. With K ≥ R the problem separates into the R
single-route stopping problems of the current paper; with K = 0 it is "never hand off".
The joint state (all routes' records, vehicles left) is too large for backward induction.

## 2. Bounds on the company's expected cost

Let V*(K) be the optimal expected cost.

- **Lower bound (Lagrangian).** Price each standby use at λ ≥ 0 and drop the constraint.
  The problem separates: route r solves its own stopping problem with handoff prices
  H_{r,k} + λ, value V_r^λ. Then for every λ ≥ 0
      V*(K) ≥ L(λ) = Σ_r V_r^λ − λK,
  and L is concave in λ, so the best bound is a one-dimensional maximisation.
- **Envelope.** V_r^λ is a minimum of functions affine in λ, hence concave, with slope
  π_r^λ = probability that route r hands off under price λ. The best λ therefore solves
  the **clearing condition** Σ_r π_r^λ = K: expected demand for standby vehicles equals
  supply.
- **Upper bound.** The simulated cost of any feasible policy. The reported gap
  (policy cost − L(λ*)) is a certificate on every instance: no policy can be better than
  the policy by more than this gap.
- **Tighter lower bound (optional).** Information relaxation with the Lagrangian values as
  penalty (clairvoyant dispatcher charged a martingale penalty), evaluated per day.
- **Asymptotics (target theorem).** With R routes and K = κR, the gap of the clearing
  policy below is o(R) (expected O(√R) when routes are independent given the day factor).

Regression error makes the computed V_r^λ approximate, so the lower bound is estimated,
not exact; the paper must report it with its simulation error and say so (the same
caveat as low-biased/high-biased estimators in option pricing).

## 3. Algorithm: clearing-price handoff

Offline, per route (independent, cheap):
1. On a grid of prices λ_1 < … < λ_G, run the paper's backward induction with handoff
   prices H + λ_g on the same training paths (common random numbers). Store, for each
   stage and λ_g, the fitted continuation value Ĉ_r^λ(k, s) and the fitted handoff
   probability π̂_r^λ(k, s) (regression of the future-handoff indicator on the state).
   The rich state of the current paper is kept: the deviations so far inform about the
   day's common factor, hence about fleet-wide scarcity later in the day.
2. Enforce the shape in λ (concave value, slope in [0, 1], π non-increasing) by isotonic
   projection across the grid.

Online, at event (r, k) with j vehicles left and current states s_1..s_R:
1. **Clear:** find λ† ≥ 0 with Σ_{r' still running} π̂_{r'}^{λ†}(s_{r'}) = j (bisection on
   the interpolated grid; λ† = 0 if demand at price 0 is below j).
2. **Decide:** hand off route r iff j ≥ 1 and Ĉ_r^{λ†}(k, s_r) − H_{r,k} ≥ λ†
   (the saving from handing off now exceeds the vehicle's current market value).

Policies compared:
- FCFS: per-route BATON, first come first served until vehicles run out (today's method
  under scarcity);
- static price: λ* from the day-start clearing, fixed all day;
- **clearing price (proposed)**: λ† re-cleared at every event;
- reserve-level heuristics (keep the last vehicle unless saving > threshold);
- lower bound L(λ*) and the information-relaxation bound; exact DP on tiny cases
  (R ≤ 3, short routes) to check the policy and the bounds.

## 4. Theory targets (prove or drop)

- T1 weak duality and concavity (§2). T2 envelope and clearing characterisation of λ*.
- T3 monotonicity: λ† is non-increasing in j and the handoff region shrinks as vehicles
  run out.
- T4 limits: K ≥ R gives the single-route policy; K = 0 gives none.
- T5 asymptotic optimality of the clearing policy for K = κR, with a day factor common
  to the routes (conditional independence given the factor).
- T6 value of a vehicle: V*(K) is convex non-increasing in K and −ΔV*(K) ≈ λ*(K): the
  dual price tells the operator what one more standby vehicle is worth (fleet sizing).

## 5. Experiments (outline; a full pre-specification follows if G-A passes)

- The benchmark instances have only 4 routes each, so fleets are built at city scale:
  R ∈ {10, 20, 40} routes drawn from the eligible routes, K/R ∈ {5%, 10%, 20%, ∞},
  simulated days with a common factor (experiments A–C generator) and recorded days
  (LaDe, Divvy: the same city-day for every route of the fleet, so bad days are common).
- Clock: stop times from planned distances and a service time.
- **G-A (go/no-go, cheap):** simulated days, R = 20, K = 2. Pass if FCFS is at least 3%
  above the lower bound (scarcity matters) and the clearing policy closes at least half
  of that gap. If FCFS is already within 1% of the bound, the direction is dropped.

## 6. Nearest prior work (first search 2026-12-09; all to be verified)

- Ak & Erera (2007), paired-vehicle recourse, Transportation Science,
  doi 10.1287/trsc.1060.0180; Erera, Savelsbergh & Uyar, fixed routes with backup
  vehicles: backup capacity is planned per pair/route, not a shared pool allocated online.
- Brown & Smith (2020), index policies and performance bounds for dynamic selection
  problems; finite-horizon restless bandits (Hu & Frazier, arXiv:1707.00205): the general
  Lagrangian-index theory. Our problem is a new instance (stopping arms, continuous rich
  states, common day factor, simulation-regression values) and the re-cleared price via
  envelope slopes is the algorithmic step to position against their dynamic policies.
- Multiple stopping / swing options (Meinshausen–Hambly; Bender; Schoenmakers duality):
  one process with several rights; here many processes share the rights.
- Revenue management bid prices and re-solving heuristics: same economics, different
  problem.
- No paper found on a limited standby pool shared online across VRPSD/VRPSPD routes.
- TEMPO (own, under review) shares information across the fleet; here the fleet shares a
  resource. No shared code or results.

## 7. Extension adopted 2026-12-09: standby vehicles return, at a random time

The author's model: a standby vehicle is **reusable**. After a handoff at (r, k) it is
busy for a random duration T_{r,k} (drive to the handoff point, serve the remaining stops,
drive back; travel and service times are random, with a congestion factor common to the
day). It may be back in time to take a second handoff, or not. Holding a vehicle in
reserve for a more valuable later call can end the day with the vehicle unused.
The one-shot model of §1–§3 is the special case T = rest of day.

**Constraint.** At every time t, vehicles in use ≤ K.

**Lower bound.** Price occupancy with a time-varying rate λ(t) ≥ 0. A handoff at (r, k)
is charged H_{r,k} plus the rent ∫ λ(u) du over its (random) busy interval. The problem
again separates by route, and for every λ(·) ≥ 0
    V*(K) ≥ L(λ) = Σ_r V_r^λ − K ∫ λ(t) dt,
concave in λ(·). On a time grid (e.g. 30-minute bins) λ is a vector; a subgradient of L is
(expected vehicles in use in each bin under the decoupled policies) − K. λ* is found by
projected subgradient ascent, each step re-running the per-route backward inductions
(fractions of a second per route). Complementary slackness reads: the rent is positive
only in the hours when expected use reaches K. The upper bound and the gap certificate are
as in §2; T6 becomes "K ∫ λ*(t) dt is the daily value of the standby fleet and λ*(t) is
the hourly value of one more vehicle".

**Policy (scaled clearing price).** Online re-solving of a whole price curve at every
event is too slow, so the curve keeps its offline shape and only its level is re-cleared:
1. Offline: λ*(t) from the dual; then, for scales θ on a grid, per-route backward
   induction under rent θ·λ*(t), storing the continuation value Ĉ_r^θ(k, s) and the
   expected future occupancy profile ô_r^θ(k, s; bin).
2. Online at event (r, k), time t: the supply profile is K minus the vehicles expected to
   be still busy in each later bin (from the return-time law of the vehicles now out).
   Find the smallest θ† such that Σ_{r'} ô_{r'}^{θ†} ≤ supply in every later bin.
   Hand off iff a vehicle is free and
   Ĉ_r^{θ†}(k, s_r) − H_{r,k} ≥ θ† · E[∫ λ*(u) du over the busy interval | t, r, k].
   Late in the day expected demand falls below supply, θ† → 0, and a held vehicle is
   released to any profitable handoff: the "kept it all day for nothing" loss is priced.
3. If no vehicle is free but one is due back, an optional "wait" action (continue now,
   re-decide at the next stop) is already the continue branch; nothing is added.

**What changes in theory.** T1/T2 hold with λ(t). T3 (monotone in vehicles free) is to be
re-examined. T5 needs the reusable-resource fluid argument; nearest prior work to position
against: revenue management with reusable resources (Levi & Radovanović 2010; later
re-solving and mean-field results, e.g. arXiv:2610.19038 seen in search, unverified).

**Extra modelling input.** A travel-time model for the busy duration: lognormal leg times
with a day-common congestion factor (CV to be fixed in the pre-specification; no recorded
travel times are available for these sources, so this part is simulated and stated as
such).

**G-A updated.** R = 20, K = 2, simulated days; three variants: one-shot vehicles,
deterministic return, random return. Same pass rule (FCFS ≥ 3% above the bound; the
clearing policy closes at least half of that gap), judged on the random-return variant.

## 8. Staging of the go/no-go (2026-12-09)

- **G-A1 (first, prototype `code/transvrp/fleet/`):** one-shot vehicles, scalar state W,
  simulated lognormal one-factor days, R = 20, K ∈ {1, 2, 4, 20}. Policies: none, FCFS,
  static price, clearing price. Bounds: clairvoyant top-K (valid, loose) and the estimated
  Lagrangian bound. Pass rule as in §5, at K = 2.
- **G-A2 (only if G-A1 passes):** reusable vehicles with deterministic and random return
  (§7), time-binned dual.

## 9. G-A1 result (2026-12-09): FAIL as pre-stated; scarcity is real, the clearing rule is wrong

R = 20, a = 0.3, 2,000 joint test days (`code/results/fleet/ga1_summary.md`). At K = 2:

| | mean cost |
|---|---|
| none | 660.4 |
| FCFS | 625.9 |
| static price | 610.2 |
| clearing (as specified) | 621.5 |
| clairvoyant top-K bound (valid, loose) | 568.6 |
| Lagrangian estimate, test / train | 555.6 / 579.9 |

- Scarcity matters: FCFS is 10.1% above the only guaranteed bound (the unlimited policy
  wants 7.4 handoffs a day, 16 at the 90th percentile).
- The pass rule fails: the clearing policy closes 6–9% of the gap; the static price closes
  22–34% depending on the reference. At K = 1 clearing is worse than FCFS.
- Cause (design error in the brief, not in the code): the rule "smallest λ with the other
  routes' expected demand ≤ j − 1" reserves a whole vehicle for the others and prices far
  too high when j is small. §2's clearing condition is Σ π = j over all running routes.
- The regression-based Lagrangian estimates are not bounds: the test-day estimate falls
  below the clairvoyant bound at K = 1, 2. A guaranteed tighter bound needs the
  information relaxation with penalties.

**G-A1b (decided after seeing G-A1; disclosed as such).** Two corrected dynamic policies,
same data, same pass rule, no other change:
- `clearing_all`: λ† = smallest grid λ with Σ over all running routes (the deciding route
  included, its own term being 1{Ĉ − H > λ}) of expected demand ≤ j;
- `resolve`: λ† = argmax over the grid of Σ over running routes of the fitted value at the
  current state under λ (for the deciding route, min(Ĉ^λ, H + λ)) − λ·j, i.e. the dual is
  re-solved at every event.
If neither closes half of the FCFS gap to the clairvoyant bound, the remaining lever is
the bound (it may simply be loose), to be checked by exact DP on tiny fleets before the
direction is dropped.

## 10. G-A1b result (2026-12-09): pass rule fails again; the reference bound is the problem

Same data (`code/results/fleet/ga1b_summary.md`). Mean cost per day, paired gain over FCFS
(standard error):

| K | FCFS | static price | resolve | clearing_all |
|---|---|---|---|---|
| 1 | 645.0 | 633.7, 11.3 (0.8) | 631.7, 13.3 (0.9) | 647.5, −2.6 (0.9) |
| 2 | 625.9 | 610.2, 15.7 (1.1) | 608.4, 17.4 (1.1) | 621.5, 4.3 (1.1) |
| 4 | 584.5 | 570.8, 13.8 (1.2) | 571.5, 13.0 (1.0) | 579.0, 5.5 (1.2) |

- A price on standby use is worth it: at K = 2, FCFS recovers 34.5 of the 660.4 no-recourse
  cost and the static price recovers 50.2 with the same two vehicles (+46%).
- Re-solving the dual at every event adds little over the static price (1.7 ± 0.6 at
  K = 2, nothing at K = 4). The slope-clearing rule is dropped.
- Share of the FCFS gap to the clairvoyant bound closed: static 27%, resolve 30%: FAIL
  against the pre-stated 50%. But the clairvoyant bound is known to be loose (24% below the
  optimal policy at K = R, where no coupling exists), so this share says little about how
  far the price policies are from the optimum.

**Next (G-A1c): a guaranteed and tighter lower bound.** Lagrangian decomposition plus a
dual martingale per route (Rogers; Haugh–Kogan; Andersen–Broadie), valid for policies
that see the whole fleet's records: for any λ ≥ 0 and any martingale M_r adapted to the
fleet filtration,
    V*(K) ≥ Σ_r E[ min over admissible stopping stages k of (Z_{r,k}^λ − M_{r,k}) ] − λK.
M_r is built from the fitted values with one-step inner simulation; under the lognormal
factor model the factor posterior given all records so far is Gaussian, so the inner
draws are exact. Decision after G-A1c: if the price policies are within about 3% of this
bound, the paper's claim becomes "a price on standby use, with a certificate of
near-optimality, against FCFS"; if a large gap remains, better policies are worth
designing; if FCFS itself is within 1–2%, the direction is dropped.

## 11. G-A1c result (2026-12-09): the Lagrangian dual-martingale bound is valid but loose

`code/results/fleet/ga1c_summary.md`. Guaranteed bounds and policies, mean cost per day:

| K | clairvoyant top-K | Lagrangian + martingale (se) | static | resolve | FCFS |
|---|---|---|---|---|---|
| 1 | 606.3 | 578.5 (12.8) | 633.7 | 631.7 | 645.0 |
| 2 | 568.6 | 523.0 (12.1) | 610.2 | 608.4 | 625.9 |
| 4 | 509.2 | 438.6 (10.7) | 570.8 | 571.5 | 584.5 |
| 20 | 325.7 | 386.0 (6.7) | 429.0 | 429.0 | 429.0 |

- For small K the Lagrangian bound is *below* the clairvoyant top-K bound: relaxing a hard
  limit of one or two vehicles to a price loses more than the martingale recovers. It wins
  only without scarcity (K = 20).
- Best guaranteed gap at K = 2: resolve 7.0%, static 7.3%, FCFS 10.1% above 568.6.
- At K = 20 (no coupling) the per-route policy is still 11% above the bound: either the
  scalar-state regression policy is that far from optimal or the martingale is weak.
  The certificate cannot yet tell near-optimal from improvable.

**G-A1d:** keep the hard limit and add the penalty (information relaxation of the coupled
problem, Brown–Smith–Sun): per day, with the same martingales M_r,
    bound_day = Σ_r b_r − (sum of the K largest positive (b_r − a_r)),
    a_r = min over voluntary stages of (H_{r,k} − M_{r,k}),  b_r = Z_term − M_term.
With M = 0 this is the clairvoyant top-K bound; with a good M it dominates both bounds
above.

## 12. G-A1d result (2026-12-09): hard-limit penalty bound

`code/results/fleet/ga1d_summary.md`. The coupled information-relaxation bound dominates
both earlier bounds for K < R and equals the Lagrangian-martingale bound at K = R.

| K | bound (se) | resolve, gap | static, gap | FCFS, gap | share of FCFS gap closed by resolve |
|---|---|---|---|---|---|
| 1 | 615.1 (12.4) | 631.7, 2.7% | 633.7, 3.0% | 645.0, 4.9% | 44% |
| 2 | 582.0 (11.9) | 608.4, 4.5% | 610.2, 4.8% | 625.9, 7.5% | 40% |
| 4 | 530.3 (10.7) | 571.5, 7.8% | 570.8, 7.6% | 584.5, 10.2% | 24% |
| 20 | 386.0 (6.7) | 429.0, 11.1% | same | same | n/a |

Paired policy-minus-bound differences are 16 to 54 with standard errors 2.6 to 3.8; the
maximising penalty price is the same on both halves of the days.

Reading: (i) the pre-stated pass rule (half of the FCFS gap closed) is still not met;
(ii) the 11% gap at K = R has nothing to do with scarcity, it is the single-route gap
between the scalar-state regression policy and the bound, and it is present inside every
row; (iii) a price on standby use recovers 46% more recourse value than FCFS at K = 2.
Decision (2026-12-09): continue to G-A2 (the author's reusable-vehicle model), because
that is where the model departs from known one-shot index results; the one-shot stage is
reported as it is, including the failed rule.

## 13. G-A2 specification (reusable standby vehicles, random return)

- Routes leave the depot in waves: start offset s_r uniform on [0, 2·(mean planned route
  duration)], seeded; clock t_{r,k} = s_r + cumulative planned distance.
- A handoff at (r, k) keeps one vehicle busy for T = base_{r,k}·F·exp(σζ − σ²/2),
  base = distance depot → stop k plus the remaining distance to the depot, ζ ~ N(0,1)
  per handoff, F a day-common lognormal with mean 1. Variants: one-shot (T = ∞),
  deterministic return (σ = σ_F = 0), random return (σ = 0.3, σ_F = 0.2). T is revealed
  only when the vehicle is back.
- Policies: FCFS; per-use price λ; duration rent (surcharge ρ·E[T_{r,k}] at stage k);
  both tuned on separate tuning days. A handoff needs a vehicle that is free at that time.
- Bound: per-day clairvoyant interval-packing LP (each route at most one handoff, at most
  K busy vehicles at any time), with and without the martingale penalty.
- Pass rule (stated before the run): random return, K = 2: FCFS at least 3% above the
  bound, and the better price policy recovers at least 25% more recourse value
  (none − cost) than FCFS. Also reported: how often a vehicle is reused, and the cost of
  ignoring return-time randomness (policy tuned on deterministic return, run on random).

## 14. G-A2 result (2026-12-09): FAIL

`code/results/fleet/ga2_summary.md` (R = 20, routes leaving in waves, 2,000 test days;
prices tuned on separate days). Recourse value V = none − cost.

| variant | K | FCFS cost | V(price)/V(FCFS) | V(rent)/V(FCFS) | FCFS above best bound | best price policy above bound |
|---|---|---|---|---|---|---|
| one-shot | 2 | 626.5 | 1.35 (0.04) | 1.31 (0.04) | 7.6% | 5.6% |
| deterministic return | 2 | 579.5 | 1.07 (0.02) | 1.09 (0.02) | 9.2% | 7.9% |
| random return | 1 | 615.1 | 1.14 (0.03) | 1.15 (0.03) | 7.8% | 6.6% |
| random return | 2 | 576.8 | 1.08 (0.01) | 1.09 (0.02) | 12.8% | 11.2% |
| random return | 4 | 515.9 | 1.02 (0.01) | 1.03 (0.01) | 17.2% | 16.3% |
| any | 20 | 429.0 | 1 | 1 | 10.7% | 10.7% |

- Pass rule (random return, K = 2): FCFS ≥ 3% above the bound: met (12.8%). Price policy
  recovers ≥ 25% more value than FCFS: **not met** (9%).
- Once vehicles return (about half of all handoffs are served by a reused vehicle), a
  static price or rent adds little to FCFS; the one-shot gain of 31–35% does not carry
  over.
- Randomness of the return time does not matter measurably: a policy tuned on
  deterministic return loses 0.9 ± 0.8 at K = 2 and nothing at K = 4.
- The remaining gaps to the bound (11–17%) cannot be attributed: the same bound is 10.7%
  below the policy at K = R, where there is no scarcity at all.

Standing after one day: G0 (predictive training) failed; G-A1 (one-shot) failed its
pre-stated rule although a price on standby use is clearly useful there; G-A2 (reusable)
failed. What holds: scarcity of standby vehicles costs money under FCFS; a per-use price
helps when vehicles are one-shot; guaranteed lower bounds are computable and valid.
What does not hold: a new policy that is demonstrably near-optimal, or a material gain
in the reusable-vehicle model. No further stage is started without the author's decision.

## 15. G-A3 result (2026-12-10): headroom by direct policy search

`code/results/fleet/ga3_summary.md`. Price tables indexed by the number of free vehicles
and the time of day (and, for random return, a "vehicle nearly back" flag), and reserve
rules, tuned by coordinate descent on tuning days, evaluated once on test days. K = 2:

| variant | FCFS | static price | best table (family) | gain over static (paired se) | V(best)/V(FCFS) | best above bound |
|---|---|---|---|---|---|---|
| one-shot | 626.5 | 614.7 | 609.2 (free × time) | 5.5 (0.6), 9.5 se | 1.51 | 4.6% |
| random return | 576.8 | 569.8 | 568.7 (free × time × busy) | 1.2 (0.7), 1.6 se | 1.10 | 11.2% |

- One-shot vehicles: a price that depends on vehicles left and time of day recovers 51%
  more recourse value than FCFS and 12% more than the static price, with almost no
  overfitting (tuning gain 5.8, test gain 5.5). At K = 4 the table gains 6.5 (0.5) over
  static.
- Reusable vehicles with random return: no family in this search beats the static price
  significantly (K = 2: 1.6 se; K = 4: 2.9 (0.6)), and the tuning gain shrinks by 60% on
  test days. The 11% distance to the bound is therefore most likely looseness of the
  bound, not room for a better dispatch rule.
- Reserve rules ("protect the last vehicle") are worse than a price in both variants.

Reading: dispatch policy matters when a standby vehicle is effectively irrevocable for
the day (all routes in one departure wave), and stops mattering once vehicles come back
within the day (departures spread over two route durations, as in §13).
