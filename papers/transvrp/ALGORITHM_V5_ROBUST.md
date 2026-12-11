# TRANSVRP v5: robust recourse with advice (design, 2026-12-11)

Author decision 2026-12-11 (direction D2 of `LIT_GAPS_SYNTHESIS.md`); target venue
Computers & Operations Research.

## 1. Model
One route, stops k = 1..m, load W_k = Σ_{j≤k} g_j, g_j = p_j − d_j revealed after stop j.
Breach at the first f with W_f > B costs E_f; a handoff after stop k < f costs H_k; finishing
without breach costs 0. The clairvoyant cost is OPT(g) = min(c_0(g), min_{k<f} H_k) with
c_0 = E_f (breach) or 0. The dispatcher receives **advice**: a predicted law P̂ of g (in
practice BATON's fitted model, or BATON's policy itself).

Measures of a (possibly randomised) policy π:
- **robustness** R(π) = sup over sequences g in the support box Π_j [ℓ_j, u_j] of
  E_π[cost(π, g)] − OPT(g) (additive regret; ratios are meaningless because OPT can be 0);
- **consistency** C(π) = E_{P̂}[cost(π)] − V*(P̂) (excess over the Bayes policy when the
  advice is right).
Frontier F(r) = min{C(π) : R(π) ≤ r}, r ≥ r* = min_π R(π).

## 2. What is known for one decision (ski-rental-like)
One danger stop: handing off costs H; continuing costs E if the adversary breaches, else 0.
Randomising with handoff probability q gives worst regret max(qH, (1−q)(E−H)), so
q* = (E−H)/E and r* = H(E−H)/E. With advice π̂ = P̂(breach), the frontier is attained by
clipping the Bayes action into the interval of q with regret ≤ r:
q ∈ [1 − r/(E−H), r/H]. Elementary.

## 3. Questions that decide whether there is a paper (G-H0)
Q1 Multi-stage structure: is the optimal frontier policy Markov in (k, W) plus a scalar
   "regret budget" state? Is per-stage clipping of the Bayes action (each stage treated as
   the one-decision game) optimal, and if not, how large can its loss be (an instance
   family with a provable gap)?
Q2 Minimax regret r* for multi-stage first passage: closed form or a DP; how does it scale
   with m and with the support width?
Q3 Lower bound: a matching impossibility result for the frontier (no policy with
   consistency below F(r) at robustness r), ideally on an explicit instance.
Q4 Is the frontier useful in practice: on benchmark routes with P̂ fitted from history and
   a drifted true law (the LaDe situation where BATON cost more than never handing off),
   does a frontier policy at a small consistency price remove most of the loss?
Go if Q1 yields a non-trivial structure or algorithm (budget-state DP that beats
per-stage clipping by a margin on some instance family) and Q4 shows a material effect;
drop otherwise.

## 4. G-H0 result (2026-12-11)

Theory notes: `THEORY_V5.md` (claims labelled PROVED / CHECKED NUMERICALLY / CONJECTURE);
code `code/transvrp/robust/`, tests `code/tests/test_robust_v5.py`.
- **Constant handoff cost H (any breach cost):** solved. Robustness ≤ r is a per-state box on
  the survival probability (T1); r* = H(E−H)/E for constant E, independent of m (T2); an
  exact DP over (k, W, survival level), equivalently one coin drawn at the start of the day
  followed by a deterministic (k, W) rule (T3); with constant E the frontier policy mixes
  three rules (stubborn, Bayes, cautious) and F(r) has a closed form (T4); per-stage
  clipping is not robust (robustness → H with the number of danger stages, P5). The
  sequence-form LP grows as |G|^m (0.19 s at m = 6); the DP takes 0.02–0.14 s at m = 22
  on a 451-point load grid. Assessment: close to ski rental plus bookkeeping; T4 may be
  seen as folklore.
- **Handoff cost varying along the route:** open. r* has no two-path formula (counterexample
  5/3 vs 4/3); the exact policy needs a two-dimensional budget; no polynomial method and no
  hardness proof found; certified bounds exist but are loose near r*.
- **Benchmark check (62 eligible routes):** H varies within a route by a median 51% (max
  119%), E by a median 104% (max 204%). The solved constant-H case does not describe the
  benchmark; the realistic case is the open one.

## 5. Varying-H attack (2026-12-11, inside the time box): conditional GO

`THEORY_V5.md` §10; code `code/transvrp/robust/{varh,pl,fast2,sddp,sddp_grid,realistic}.py`.
- Benchmark structure (62 routes): H_k and E_f depend on the stop only, both non-increasing
  along the route, E_{k+1} ≥ 1.57 H_k.
- PROVED: a summation-by-parts reduction puts every robustness constraint on one prefix and
  two state coordinates (survival c and a monotone resource Φ); **exact r* in polynomial
  time** by one backward pass of convex piecewise-linear requirement functions,
  O(m·|W|·|G|·(n_E + n_H)) (checked against the exact LP on 700 instances, error ≤ 4e−15);
  the optimal frontier policy is Markov in (k, W, c, Φ) and a one-dimensional budget is
  provably insufficient; a greedy budget policy (clip the Bayes survival into the exact
  robust interval) is robust by construction; a polynomial box relaxation gives a certified
  lower bound on the frontier.
- CHECKED: greedy exact on 98% of benchmark-like frontier points (max gap 0.015 H̄); at
  realistic scale (m = 8–22, 402 load points) r*, greedy and the lower bound take ≈ 0.07 s
  per route; certified gap at r = r* + 0.1 H̄: median 0.015 H̄, max 0.051 H̄.
- OPEN: exact polynomial frontier; no hardness (r* and robustness checking are polynomial).
- Next: Q4 (material effect on drifted real days and simulated misspecification).

## 6. Q4 result (2026-12-11): NO material effect

`code/results/robust/q4_summary.md` (62 routes; simulated misspecification A0–A4, 20,000
paths each; recorded dev days of hz, cq, sh, Divvy with advice fitted on the full history).
- With correct advice the robust policy costs 13% (r = r* + 0.5 H̄) to 44% (r = r*) more
  than Bayes; no r on the grid is within the pre-stated 2%.
- Under simulated misspecification (pickups ×1.2, ×1.4, deliveries ×0.8, unmodelled common
  factor) Bayes still beats never handing off by 29–32%; the robust policy only moves cost
  toward the cautious rule.
- On recorded days where Bayes loses to never handing off (hz: 1279 vs 1118; sh: 1462 vs
  1352), every robust policy is worse than both (1630–2253).
- Reading: regret against the clairvoyant over a support box is the wrong notion of
  robustness for this problem. The adversary can always make a handoff look wasted or a
  continuation look fatal, so the minimax-regret policy hedges by handing off at random,
  which is expensive; the failure under drift is the opposite one (too many handoffs).
- The pre-stated rule fails at every r. The theory of §4–§5 stands, but without a material
  effect it does not support a computational C&OR paper.
