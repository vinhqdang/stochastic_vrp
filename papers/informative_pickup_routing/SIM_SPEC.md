# Semi-synthetic study S2: when does choosing the visit order for information pay?

Written 2026-12-19, before any S2 run. Context: on LaDe the value of revealed pickup
volumes is 2.4 % of cost and the order-for-information part is at most 0.1 % (G2, S1 in
`SEQ_MODEL.md` §8). S2 keeps LaDe's geometry, clocks and time windows and replaces the
volume law by a parametric one whose spread, cross-area correlation and help price are
varied on a fixed grid. The paper reports the whole grid and places LaDe on it; no cell of
the grid is dropped or chosen after the run.

## 1. Instances (real geometry, synthetic volumes)

- Source: the G2 instance pool (`run_seq_g2` cells, `seq_dp.make_instances`), restricted to
  **4–7 tasks and 2–4 known areas**; tasks with an unknown area keep volume 1.
  Sample 50 per city, numpy `default_rng(0)` over sorted indices, the same instances in
  every setting. Courier position, depot, task stops, opened/due times, n_α as in G2.
- Base area mean μ_α: the LaDe training mean of X_α for that instance (real calibration).

## 2. Volume law (discrete, mean-preserving, correlated)

- Day state D ∈ {L, M, H}, uniform.
- Area level ℓ_α ∈ {L, M, H}, independent across areas given D:
  P(ℓ_α = D | D) = 1/3 + 2ρ/3, each other level (1 − ρ)/3. ρ ∈ [0, 1] is the cross-area
  correlation strength (ρ = 0 independent areas, ρ = 1 all areas share the day's level).
  The marginal of ℓ_α is uniform for every ρ.
- X_α = μ_α · m(ℓ_α), m(L) = 1 − c, m(M) = 1, m(H) = 1 + c, so E X_α = μ_α for every
  (c, ρ): the spread c changes the spread only (fixes the S1 clipping confound).
- Volumes v_j = 1 + X_α / n_α (the submitted construct). Visiting any task of α reveals ℓ_α.
- Scenario support: all (D, ℓ_1..ℓ_m) combinations with their exact probabilities
  (3^(m+1) ≤ 243 rows); conditioning is exact Bayes on this table. The solver therefore
  takes **row weights** (generalise `seq_dp` from equal weights; equal weights must
  reproduce G2/S1 bit for bit).

## 3. Capacity and costs

- Capacity Q = the q-quantile of the courier's total route load under the law of §2
  (exact, from the table), q ∈ {0.5, 0.8}, rounded up to a whole parcel.
- Costs as G2 (courier km 0.10, late 1.5, overflow detours, preemptive returns), driver fee
  F and 1.2 × 0.10 per km.
- **New action: area hand-off.** At any epoch the courier may hand all its unvisited tasks
  of one area (known or not yet revealed) to an on-demand driver (driver_cost on that set
  at the current time) and continue. Kept alongside the existing "hand off everything".
  This is the action through which information about one area changes what happens to
  another area before it is visited.

## 4. Grid (54 settings, all reported)

| Factor | Levels |
|---|---|
| spread c | 0.25, 0.6, 0.9 |
| correlation ρ | 0, 0.5, 0.9 |
| driver fee F | 8, 1, 0.25 |
| capacity quantile q | 0.5, 0.8 |

LaDe calibration point: c and ρ fitted to the LaDe area counts (c from the pooled
coefficient of variation of X_α, ρ from the mean pairwise correlation of X_α across areas of
the same instance, both over training days); F = 8, q = 0.5. Reported next to the grid.

## 5. Quantities and policies (all evaluated exactly on the scenario table)

Bounds and references, as G2/S1: V_PI, V_DP (optimal adaptive), V_FIX (best fixed order,
adaptive recourse), V_OL (best open-loop plan), V_FV (submitted first-visit model).

Implementable policies, each a deterministic rule from (state, posterior) to an action,
valued by exact recursion over the table:

| Id | Rule |
|---|---|
| P2 | Restocking rollout (Goodson et al. 2013, 2016): one-step look-ahead over all actions; each successor valued by the base policy "EDD order with optimal returns and hand-offs computed under the **independent prior marginals**" (no learning across areas). |
| P3 | Fixed-sequence recourse (BATON type): EDD order; returns and hand-offs chosen optimally with the posterior (V_FIX restricted to the EDD order). |
| P4 | Certainty-equivalent rollout: one-step look-ahead; successors valued by the deterministic optimum at posterior-mean volumes. |
| P5 | **Information-aware rollout (ours):** one-step look-ahead; successors valued by the base "EDD order with optimal returns and hand-offs under the **current posterior, updated as areas are revealed**". This is the only policy whose base values what a visit teaches about other areas. |
| P6 | First-visit model (= V_FV). |

## 6. Outputs and contrasts (fixed now)

Per setting, pooled over instances, as shares of Σ V_DP with day-cluster bootstrap 95 %
intervals (10,000 resamples, seed 0, clusters = LaDe calendar dates):
value of information V_OL − V_DP; order adaptivity V_FIX − V_DP; perfect-information gap
V_DP − V_PI; and the policy gaps P2, P3, P4, P5, P6 minus V_DP.

**Primary contrast:** P2 − P5 (positive = ours better), per setting. Secondary: P3 − P5,
P4 − P5 (value of learning in the base), P6 − P5 (value of the sequence).

The paper states, from the grid: the region of (c, ρ, F, q) where P2 − P5 exceeds 1 % of
V_DP with the interval above zero; where it does not; and where LaDe sits. Whatever the
outcome, all 54 settings are reported.

## 7. Compute

Exact recursion; per-solve budget 120 s; skips reported per setting. If the full grid would
exceed about 8 hours wall on 3 workers, reduce to 30 instances per city (decided from a
pilot on a fixed set of 20 instances, before any contrast is computed).

## 8. Study S2b: spike law at the LaDe spread (specified 2026-12-19, after S2, before any S2b run)

Reason: the S2 grid (c ≤ 0.9) is far milder than LaDe (pooled CV of X_α/μ_α = 4.82), so LaDe
could not be placed on it. S2b replaces the three-level law by a mean-preserving spike law
calibrated to LaDe; everything else (instances, costs, area hand-off, policies, outputs,
bootstrap, 1 % criterion, report all settings) is as in S2.

- Day state D ∈ {normal, spike}, P(spike) = p = 0.04.
- Area level ℓ_α ∈ {base, spike}: P(ℓ_α = spike | D = spike) = s1 = p + ρ(1 − p),
  P(ℓ_α = spike | D = normal) = s0 = p(1 − s1)/(1 − p). Every area is a spike with
  probability p for every ρ; the correlation between two areas' indicators is ρ².
- X_α = μ_α · K if spike, μ_α · b if base, with b = (1 − pK)/(1 − p) so E X_α = μ_α.
  K is set so the CV of X_α/μ_α equals the target: CV = √(p/(1 − p)) · (K − 1)... solved
  exactly from Var = p(1 − p)(K − b)²; target CV = 4.82 (LaDe) and 2.41 (half), requiring
  b ≥ 0.
- Table: (D, ℓ_1..ℓ_m) rows with exact probabilities (≤ 2^(m+1) = 32 rows), merged over D.
- Grid (48 settings): CV ∈ {4.82, 2.41} × ρ ∈ {0, 0.17 (LaDe), 0.5, 0.9} × F ∈ {8, 1, 0.25}
  × q ∈ {0.5, 0.8}. LaDe point: CV 4.82, ρ 0.17, F 8, q 0.5.
- Same 150 instances as S2 (30 per city, seed 0).

## 9. Study S2c (manuscript E5): base order × treatment of uncertainty (specified 2026-12-20, after S2 and S2b, before any S2c run)

Reason: in S2 and S2b the certainty-equivalent look-ahead P4 beats the posterior rollout P5 everywhere, but P4 and P5
differ in the order of their base (all orders vs EDD) and in how the base treats volumes (posterior means vs the
posterior distribution). S2c crosses the two factors so the manuscript can attribute the gap.

Policies (one-step look-ahead over the full action set with area hand-off, exactly as P4/P5 in §5; only the base
value of the successor state changes):

| Id | Base order | Volumes in the base | Base value of a successor state |
|---|---|---|---|
| P5 (existing) | EDD | posterior distribution | EDD recourse under the posterior S (`fixed_value` on the EDD order) |
| P5o (new) | best fixed order | posterior distribution | min over all orders of the remaining tasks of `fixed_value` under S (V_FIX from that state) |
| P4e (new) | EDD | posterior means | deterministic optimum at posterior-mean volumes with the visit order restricted to EDD (returns, hand-offs and area hand-offs free) |
| P4 (existing) | all orders | posterior means | deterministic optimum at posterior-mean volumes (all orders) |

Contrasts (as shares of Σ V_DP, day-cluster bootstrap as before), per setting:
- order effect: P5 − P5o (distribution) and P4e − P4 (means);
- uncertainty effect: P4e − P5 (EDD) and P4 − P5o (optimised order); positive = the distribution-based base is better;
- interaction: (P5 − P5o) − (P4e − P4).

Settings: S2b at q = 0.5 (24 settings) first; then S2 at q = 0.5 (27 settings) if the time rule allows. Same 150
instances. Each solve recomputes V_DP, P4, P5 (checked against the S2/S2b CSVs: must agree within 1e-9) plus P5o and
P4e. Ordering checks: every policy ≥ V_DP; P5o ≥ V_DP. Budget per solve 300 s; skips reported.
Time rule: a pilot on 20 fixed instances at the S2b LaDe point decides; if S2b alone would exceed 10 h on 3 workers,
reduce to 15 instances per city (decided before any contrast is computed). Report all settings run.

## 10. Study S3 (manuscript E6): cost of ignoring cross-area dependence, with a certified bound (specified 2026-12-21, after S2c, before any S3 run)

Reason: the manuscript needs a theory result that explains why cross-area learning is worth little, and a cleaner
measure of it than P2 − P5 (P2 also ignores an area's own revealed value). Theory (manuscript Section "Theory"):

- P = law of X (finite table, rows merged by value). Q = product of its marginals, Q = ⊗_α P_α (rows: all value
  combinations of the marginal supports; weights: products of marginal probabilities).
- π^P = the optimal DP policy under P (V_DP). π^Q = the optimal DP policy under Q, same action set and instance.
  Both are deterministic maps from information states to actions; ties broken by the fixed order of PolicyEngine.choose
  (visits by task index, then return, then hand-off of all, then area hand-offs by area index; strict improvement).
- c(π, x) = realised cost of policy π when the true vector is x (deterministic). For x not in supp P, π^P is extended
  to π̃^P: follow π^P while its posterior row set is non-empty; from the first stage where it would be empty, follow
  π^Q (whose information state is tracked along the same path) to the end.
- V_IND = Σ_{x ∈ supp P} P(x) c(π^Q, x): expected cost under the true law of the policy that is optimal when areas are
  independent. V_IND − V_DP = cost of ignoring cross-area dependence (π^Q still uses each area's own revealed value).
- Theorem: 0 ≤ V_IND − V_DP ≤ TV(P,Q) · osc(D), with D(x) = c(π^Q,x) − c(π̃^P,x) and osc = max − min over
  supp P ∪ supp Q. Lemma: if areas are conditionally independent given a latent day D, 1 + χ²(P‖Q) =
  E_{D,D'} Π_α (1 + κ_α(D,D')), and TV ≤ ½ √χ². Closed forms: three-level law 1 + χ² = (1/3)(1+2ρ²)^m + (2/3)(1−ρ²)^m;
  spike law 1 + χ² = p²(1+u₁²)^m + 2p(1−p)(1−ρ²)^m + (1−p)²(1+u₀²)^m, u₁² = ρ²(1−p)/p, u₀² = ρ²p/(1−p); m = number of
  non-degenerate areas (μ_α > 0).

Samples and settings:
- (a) LaDe empirical law: the S1 sample (300 tours, 60 per city), F = 8, λ = 1, the S1 action set (no area hand-off),
  P = the day-aligned empirical table (rows merged by value). Skip (reason "product") if Q has more than 4,096 rows.
- (b) E3 law: the 150 S2 instances, q = 0.5, all 27 (c, ρ, F) settings, area hand-off on; Q = the table at ρ = 0.
- (c) E4 law: the same 150 instances, q = 0.5, all 24 (CV, ρ, F) settings, area hand-off on; Q = the table at ρ = 0.
Budget 300 s per solve; state limit as before; skips reported with reasons.

Per solved instance record: V_DP, V_Q (optimal value under Q), V_IND, TV, χ², osc_D, bound = TV·osc_D, rows of P and Q,
m. Checks (tolerance 1e-9; any failure is a bug, not a result): V_DP reproduces the S1 / S2 / S2b checkpoint; V_IND ≥
V_DP; V_IND − V_DP ≤ bound; Σ_x P(x) c(π^P,x) = V_DP and Σ_x Q(x) c(π^Q,x) = V_Q (path simulation against recursion);
for (b) and (c) χ² equals the closed form; TV ≤ ½√χ².
Report per setting: pooled share Σ(V_IND − V_DP)/Σ V_DP with day-cluster bootstrap interval, pooled bound share
Σ bound/Σ V_DP, mean TV, share of instances with V_IND > V_DP. Report all settings run.

## 11. Study S4 (manuscript E7): information-relaxation certificates of the order-adaptivity gap on longer tours (specified 2026-12-21, before any S4 run)

Reason: exact V_DP limits E1–E6 to tours of at most 7 tasks. Information-relaxation duality (Brown, Smith & Sun 2010)
gives a lower bound on V_DP that needs only one deterministic problem per scenario, so the order-adaptivity gap can be
bounded on longer tours.

Theory (manuscript Section "Theory"):
- For any function W on states, LB(W) = E_ξ min_{action sequences} Σ_t [ g(s_t,a_t) + E[W(s_{t+1}) | s_t,a_t]
  − W(s_{t+1}(ξ)) ], where the conditional expectation is under the posterior of the state s_t (the rows consistent with
  what was revealed so far) and s_{t+1}(ξ) is the successor in scenario ξ. Weak duality: LB(W) ≤ V_DP for every W.
  Strong duality: LB(V*) = V_DP when W is the optimal value function. LB(0) = V_PI.
- The penalty is non-zero only at the first visit to an area (other actions have a deterministic successor, and once
  an area is revealed a visit to it has a single outcome), so the inner problem is the perfect-information recursion of
  seq_dp.perfect_information_row with an additive penalty at first visits.
- Certificate: for any fixed order o with exact fixed-order value U_o (seq_dp.fixed_value; returns and hand-offs
  adaptive), V_FIX − V_DP ≤ U_o − LB(W) for every W.

Choices: W = W_o, the fixed-order value function of the same order o (fixed_value with o restricted to the unvisited
tasks, from the state, under the state's posterior). o = the best order found by local search from the EDD order and
from the nearest-neighbour order: first-improvement over swap and insertion moves, objective U_o, at most 3,000 order
evaluations or 120 s per tour (shared fixed_value memo). Also record LB(0) = V_PI for comparison.

Samples (LaDe, empirical law, F = 8, no area hand-off, capacity and volumes as in G2):
- (a) validation: the S1 sample (300 tours, 3–6 tasks, F = 8, λ = 1), where V_DP and V_FIX are known (s1_instances.csv
  and g2): check LB(W_o) ≤ V_DP, U_o ≥ V_FIX, report (V_DP − LB)/V_DP and (U_o − V_FIX)/V_FIX.
- (b) long tours: couriers with 8–10 pending tasks and at most 3 known areas at the G2 snapshots (same cities, regions,
  days, hours), 20 per city sampled with seed 0 (100 tours; all if fewer are eligible).
Budget: 900 s per tour, state limit 2,000,000 per inner recursion; skips reported with reasons.

Per tour record: n, areas, R, U_EDD (EDD order value), U_o, LB(W_o), LB(0), cert = U_o − LB(W_o), evaluations,
seconds. Checks (tolerance 1e-9): LB(0) ≤ LB(W_o)? (not guaranteed; report count), LB(W_o) ≤ U_o, on (a) LB ≤ V_DP and
U_o ≥ V_FIX; a strong-duality test on toy instances in the test suite (LB(V*) = V_DP).
Report: pooled certified share Σ cert / Σ LB(W_o) with day-cluster bootstrap, per city and by n; pooled Σ(U_o −
LB(0))/Σ LB(0) for comparison; share of tours with cert ≤ 1 % of LB; on (a) the tightness of LB.

### 11.1 Amendment (2026-12-21, before any S4 run)

The implementation found that the strong-duality claim above is false for the inner problem with the realised
immediate cost: a visit's cost depends on the volume that the visit reveals, and the penalty E[W(s')] − W(s'(ξ))
does not correct it (counterexample: one task, capacity 1, volumes 0..5, fee 0: LB(V*) = 2.8585 < V_DP = 2.9583).
Corrected definitions (both are martingale-difference penalties, so weak duality holds for both):
- LB_r(W) (realised): inner cost g(s_t,a_t; ξ) + E[W(s') | s_t,a_t] − W(s_{t+1}(ξ)). LB_r(0) = V_PI. Not tight in general.
- LB_e(W) (expected): inner cost E[g(s_t,a_t) + W(s') | s_t,a_t] − W(s_{t+1}(ξ)), i.e. the penalty also absorbs the
  noise of the immediate cost. LB_e(V*) = V_DP (strong duality).
- LB(W) = max(LB_r(W), LB_e(W)) ≤ V_DP; certificate U_o − LB(W_o). Record LB_r(W_o), LB_e(W_o), LB_r(0) = V_PI and
  LB_e(0). Tests: weak duality for both; LB_r(0) = V_PI; LB_e(V*) = V_DP within 1e-9; LB_r(V*) ≤ V_DP.
Only the first visit to an area carries a penalty in either variant (otherwise the successor and the cost are
deterministic).

### 11.2 Amendment (2026-12-20, before any full S4 run): long part

The long pilot as specified (8–10 tasks, 900 s, 2,000,000 states per inner recursion) solved 0 of 10 tours
(3 over time, 7 over the state limit; `s4_long_pilot_*`). The inner per-row recursion keys on the realised
arrival time, so its state count grows quickly with the number of tasks. No change to the recursion or the
bounds is made. Instead:

1. Feasibility pilot at 7 tasks (`--n-range 7,7`), 2 tours per city, 1 worker, budget 1800 s, state limit
   10,000,000 (`--budget 1800 --state-limit 10000000`). 7 tasks is one more than the largest validation tour.
2. If at least 6 of 10 pilot tours solve, the full long part is 7 tasks, 10 tours per city, same budget and
   limit, run after S3 finishes. Otherwise the long part is reported as the pilot only, and the manuscript
   states that certificates were computed for tours up to the size the inner recursion can handle.
3. Skipped tours are counted and reported; the solved subset is not described as representative of
   longer tours.

Note to 11.2 (2026-12-20, before the pilot was rerun). The first attempt at the 7-task pilot ran alongside S3,
whose workers were killed by the kernel when the machine ran out of memory; the S4 pool then waited for a lost
result and was stopped after one solved tour. The pilot is rerun alone, with the same budget and state limit,
2 workers and an address-space cap of 5.5 GB per worker (`--mem-gb 5.5`); a tour that reaches the cap is recorded
as a skip with reason MemoryError and counts as unsolved in the 6-of-10 rule.

Second note to 11.2 (2026-12-20). With the 5.5 GB cap the pilot solved 1 of 10 tours; the other 9 stopped with
MemoryError. A probe of one of them (cq, courier 5579) without a cap solved it in 205 s with a peak of 9.0 GB,
so the cap, not the time budget or the state limit, decided the outcome. The pilot is rerun once more, after the
validation run has finished, with 1 worker and a 12 GB cap (`--workers 1 --mem-gb 12`), same budget and state
limit. The 5.5 GB attempt is kept as `s4_long_pilot_n77_cap55_*`. The 6-of-10 rule applies to the 12 GB rerun;
whatever it gives, the manuscript reports the memory needed per tour, since memory is what limits the method.

Third note to 11.2 (2026-12-21, 05:20 GMT+7). The 12 GB rerun of the 7-task pilot solved 9 of 10 tours (mean 214 s
per solved tour, peak resident memory 12.0 GB; the jl tour of courier 10781 reached the cap after 43 s, although it
solved in the 5.5 GB run: the local search stops at 120 s, so the order it returns, and hence the memory, can vary
between runs). The rule is met, so the full long part runs now: 7 tasks, 10 tours per city, 1 worker, 1800 s,
10,000,000 states, 12 GB (`--per-city 10 --workers 1 --mem-gb 12`), outputs `s4_long_n77_*`, resident memory
sampled every 15 s in `s4_long_n77_rss.log`. The pilot outputs are kept as `s4_long_pilot_n77_*`.
