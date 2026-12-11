# TRANSVRP v5 — theory for Q1–Q3 and computability (2026-12-11)

Companion to `ALGORITHM_V5_ROBUST.md`. Code: `code/transvrp/robust/` (`model.py`, `lp.py`,
`policies.py`, `rstar_pairs.py`, `fast.py`, `experiments.py`); tests:
`code/tests/test_robust_v5.py` (10 tests, ~1 s). Every number below is printed by
`PYTHONPATH=. python -m transvrp.robust.experiments [dp rstar clip markov q3 timing]`
run from `code/`.

Claim labels: **PROVED** (proof here), **PROOF SKETCH**, **CHECKED NUMERICALLY**
(instances named), **CONJECTURE**.

---

## 0. Verdict in one paragraph

With a **constant handoff cost H** (breach cost E arbitrary, even state dependent), the
multi-stage game has an exact structure. Robustness ≤ r is equivalent to a **box on the
survival probability** at each (k, W) state. The optimal frontier policy draws **one uniform
coin θ at the start** and then follows a deterministic stopping rule that is Markov in
(k, W). Both the frontier and r* follow from a DP that is polynomial in m and the
load-grid size. It runs in milliseconds on realistic grids, where the exact LP is
exponential. When E is also constant, everything collapses to the one-decision
ski-rental picture. r* = H(E−H)/E, whatever m or the support width. The frontier is
F(r) = (1−r/H)₊ΔS + (1−r/(E−H))₊ΔC, where ΔS and ΔC are two constants given by DPs.
The worst-case lower bound is the one-decision bound. **That part has nothing new
beyond ski rental and bookkeeping.**

The multi-stage problem is genuinely harder in two cases:
- **E varies by state.** Clipping the Bayes action at each stage then fails, and the
  layered DP is needed.
- **H varies by stage or state.** r* is then no longer the best two-path value. The
  correct budget is two-dimensional, and I found no exact polynomial method; I only
  have certified sandwich bounds.

Recommendation: **no-go for a theory-led paper; conditional go as a supporting
contribution** of an applied paper (§9).

---

## 1. The game (formal)

- Stops k = 1..m; increments g_k ∈ G_k (finite sets of integers); W_0 = 0 ≤ B,
  W_k = Σ_{j≤k} g_j.
- The breach stop is f(g) = min{k : W_k > B} (∞ if none). A breach costs E(f, W_f) and ends the route.
- Decision points are the non-breached prefixes h = (g_1..g_k) with 1 ≤ k ≤ m−1.
  - After observing stop k, the dispatcher may hand off at cost H(k, W_k).
  - There is no decision before stop 1, after the last stop, or after a breach.
- The dispatcher observes the prefix and may randomise (behavioural strategy).
- The adversary is **oblivious**: it fixes g ∈ Π_k G_k in advance and does not see the
  dispatcher's coins.
- Advice P̂ is a product law on the same sets.
- Clairvoyant cost: OPT(g) = min(E_f, min_{1≤k<f} H(k, W_k)) if f ≤ m, and
  min(0, …) = 0 otherwise.

**Sequence form.** For every non-breached prefix h with |h| = 0..m−1, let c(h) be the
probability that the dispatcher is still on the route *after* the decision at h. So c(h)
is the mass exposed to stop |h|+1. Then:
- c(∅) = 1;
- x(h) = c(parent h) − c(h) ≥ 0 is the handoff mass at h;
- 0 ≤ c ≤ 1.

Behavioural strategies and plans c are equivalent (Kuhn; perfect recall). Each full
sequence g ends in exactly one terminal history t: the breach prefix of length f, or the
full safe sequence. Its expected cost is linear in c:

  cost_t(c) = Σ_{k=1}^{L} (c(h_{k−1}) − c(h_k)) H(k, W_k) + [f ≤ m]·c(h_{f−1})·E(f, W_f),

where L = f−1 for a breach and L = m−1 for a safe sequence.

**LP (implemented in `lp.py`, HiGHS):**

  F(r) = min_c Σ_t P̂(t)·cost_t(c) − V*(P̂)
  s.t.  cost_t(c) − OPT(t) ≤ r for every terminal t;  c(h) ≤ c(parent h);  c(∅) = 1;
        0 ≤ c ≤ 1.

r* is the same LP with r as a variable and objective min r. Here V* comes from the
Bayes DP over (k, W). Sizes: one variable per prefix (≈|G|^{m−1}) and one constraint
per terminal (≤ |G|^m). The LP is exact but exponential in m.

Note: r* = max_μ [V*(μ) − E_μ OPT] over *arbitrary* (correlated) laws μ on sequences.
This is minimax for the finite game, and it gives the lower-bound technique used below.

---

## 2. Constant handoff cost: the survival box

Let H(k, W) ≡ H, with E(f, W) arbitrary. For a decision state (k, w), let:
- 𝓔⁺(k,w) be the breach costs E(k+1, w+g) > H over breaching g;
- 𝓔⁻(k,w) be those < H;
- S(k,w) say whether (k,w) is *safe-completable*: some continuation never breaches.

**Theorem 1 (survival box). PROVED.** A plan c has robustness ≤ r iff for every
non-breached prefix h at a decision state (k,w) = (|h|, W_{|h|}):

  L(k,w) ≤ c(h) ≤ U(k,w),
  U = min(1, min_{E∈𝓔⁺} r/(E−H)),
  L = max( (1 − r/H)·[S(k,w)],  max_{E∈𝓔⁻} (1 − r/(H−E)), 0 ).

*Proof.* With constant H, the handoff mass before a terminal telescopes:
Σ x H = (1 − c(h_L))H.
- Safe sequence: regret = (1 − c(h_{m−1}))H ≤ r ⟺ c(h_{m−1}) ≥ 1 − r/H.
  - Prefixes of a safe sequence are exactly the safe-completable ones, and c is
    monotone. So the constraint holds for every safe sequence iff c(h) ≥ 1 − r/H at
    every safe-completable h.
- Breach at f = k+1 through g with cost E from h:
  - OPT = min(E, H), since k ≥ 1 gives a handoff opportunity.
  - Regret = (1−c)H + cE − min(E,H). That is c(E−H) if E > H, and (1−c)(H−E) if E < H.
  - A breach at f = 1 has regret 0.

Both cases are one inequality on c(h). ∎

Consequence: the robust set is a box intersected with the monotonicity cone. Every
constraint depends on h only through (k, W_k).

---

## 3. Q2 — minimax regret r*

**Theorem 2 (r* for constant H). PROVED.**

  r* = max over pairs (s, s') of decision states, with s' = s or s' reachable from s
  through safe moves, of

  - H(Ê−H)/Ê, if s is safe-completable, where Ê = max 𝓔⁺(s);
  - (H−Ě)(Ê−H)/(Ê−Ě), where Ě = min 𝓔⁻(s').

r* = 0 if no such pair exists.

In particular, for constant E > H: r* = H(E−H)/E if some reachable decision state
(k ≥ 1) is both a danger state and safe-completable, and r* = 0 otherwise. **r* does not
depend on m or on the support width**, beyond that existence condition.

*Proof.* By Theorem 1, the robust set is non-empty iff there is a monotone c with
c(∅)=1 inside the boxes.
- Floors propagate to ancestors (c is non-increasing along paths) and caps to
  descendants. So feasibility ⟺ every cap at a state is ≥ every floor at that state or
  at a safe-reachable successor.
- Setting c(h) = min over ancestors-or-self of U is then feasible.
- Each cap/floor comparison is linear in r and gives the two expressions.
∎

The one-decision value is attained by the policy "survival 1 until the first
danger-and-safe-completable state, then H/E; 0 at doomed states".

**Variable handoff cost H(k, W): no pair formula.**

- **Proposition 3 (two-path lower bound). PROOF SKETCH.**
  - Fix a prefix h at depth k. Let h̲ = min of H along h. Take two distinct next
    increments a ≠ b, and let O_a (O_b) be the max (min) over continuations of the
    clairvoyant cost restricted to stages ≥ k+1.
  - Restrict the adversary to the two sequences through h attaining O_a and O_b, and
    give the dispatcher the knowledge of which one it is on after stop k+1 (this only
    helps it).
  - It is a one-decision game: hand off mass x at cost h̲ before the split. Regrets are
    (1−x)(O_a−h̲) and x(h̲−O_b).
  - So r* ≥ (h̲−O_b)(O_a−h̲)/(O_a−O_b) whenever O_b < h̲ < O_a.
  - Implemented in `rstar_pairs.py`. For constant H it reduces to Theorem 2.
- **CHECKED NUMERICALLY.**
  - 300 random instances with H(k,W) ∈ U[1,5] and E(f,W) ∈ U[2,15], m = 3..6.
  - The bound is always valid, and **not tight on 37/300** (max gap 0.350).
- **Smallest counterexample:** G = ({0},{0,2},{1,2}), B = 1, H_1 = 4, H_2 = 2, E = 6.
  - Three sequences, with x_1, x_2 the handoff masses at stops 1 and 2:
    - A breaches at stop 2, OPT = 4, regret 2(1−x_1);
    - B breaches at stop 3, OPT = 2, regret 4x_1 + 2x_2 + 6(1−x_1−x_2) − 2;
    - C is safe, regret 4x_1 + 2x_2.
  - Each two-path subgame has value 4/3, but r* = 5/3.
  - Mechanism: the safe path C pays for both hedges, and the two threats have different
    cheapest handoff stages. The regret already spent cannot be summarised by the
    survival c. The dispatcher needs the pair (c, s), with s = Σ x_k H_k.
- **CONJECTURE:** no closed form in general. r* is computable exactly by the LP.
  Polynomial sandwich bounds are in §7.

---

## 4. Q1 — structure of the frontier policy

### 4.1 Finite budget levels (constant H). PROVED

Let 𝓛 = {0, 1} ∪ {all L(k,w), U(k,w)} (|𝓛| ≤ 2 + 2·#states; |𝓛| ≤ 4 for constant E).

**Theorem 3 (budget-level DP).** F(r) equals the value of the DP over (k, w, c_in):

  V_k(w, c_in) = min_{c ∈ (𝓛∪{c_in}) ∩ [L(k,w), min(c_in, U(k,w))]}
                 (c_in − c)H + Σ_g P̂_{k+1}(g)·( c·E(k+1,w+g) if breach else V_{k+1}(w+g, c) ),

with V_m ≡ 0 and no decision at k = 0. An optimal plan uses survival levels in 𝓛 only.
So it is Markov in (k, W, level).

*Proof.*
- The problem is an LP (§1). By Theorem 1 its constraints are state-wise boxes.
- Under a product advice law, the continuation problem from a prefix with incoming
  survival c_in depends only on (k, W_k, c_in). The future objective and constraints are
  positively linear in the masses, with a constant offset.
- Backward induction: V_{k+1}(w', ·) is convex piecewise linear with breakpoints in 𝓛.
  This is true at k+1 = m.
- So the inner objective in c is convex PL with breakpoints in 𝓛, and its minimum over
  an interval whose ends lie in 𝓛 ∪ {c_in} is attained at a point of 𝓛 ∪ {c_in}.
- Minimising a convex PL function over [L, min(c_in, U)] yields a convex PL function of
  c_in, again with breakpoints in 𝓛.
- Starting from c_in = 1 ∈ 𝓛, induction keeps every chosen level in 𝓛. ∎

**CHECKED NUMERICALLY.** DP = LP on 300 random instances (m = 2..6, |G_k| ≤ 3, constant H,
random E(f,W) including E < H): 1200 frontier points, max |F_LP − F_DP| = 5.3e−15.

### 4.2 Single-coin form

**Theorem 3′.** Write c(h) = ∫₀¹ 1[θ < c(h)] dθ. Layer θ is a deterministic stopping rule
with:
- forced stops at {U ≤ θ};
- forbidden stops at {L̃ > θ}, where L̃ is the floor propagated to ancestors.

Status:
- (i) F(r) ≥ ∫ (optimal constrained-stopping excess of layer θ) dθ. **PROVED**: any
  feasible plan decomposes into feasible layers, and the objective is linear.
- (ii) Equality holds, so the optimal policy is *"draw θ ~ U(0,1) once, then follow a
  deterministic (k, W)-Markov rule"*:
  - **PROVED for constant H, E** (Theorem 4 below);
  - **CHECKED NUMERICALLY for constant H and variable E** (`layered_frontier` = LP on
    1200 points with random E and on 1200 with constant E; max error 7e−15).

At most |𝓛|−1 distinct layers occur.

### 4.3 Constant H and E: a three-rule mixture

**Theorem 4. PROVED.** Let H < E and r ≥ r*. Put a = min(1, r/(E−H)) and
b = max(0, 1 − r/H). Define three rules:
- **Stubborn S**: never hand off at a safe-completable state; act optimally elsewhere.
- **Bayes B**.
- **Cautious C**: always hand off at a danger state; act optimally elsewhere.

Then the frontier policy follows S with probability b, B with probability a−b, and C with
probability 1−a, using one coin at the start, and

  **F(r) = (1 − r/H)₊·ΔS + (1 − r/(E−H))₊·ΔC**,  with ΔS = cost(S) − V*, ΔC = cost(C) − V*.

*Proof.* With constant E the box is L = b·[S(k,w)] (no 𝓔⁻) and U = a·[danger]. All
ancestors of a safe-completable state are safe-completable, so L̃ = L. The three layer
types are:
- θ < b: forbidden = safe-completable states, nothing forced. The optimum is S. On doomed
  states the subtree is unconstrained, so S agrees with Bayes there.
- b ≤ θ < a: no constraints, so the optimum is B.
- θ ≥ a: forced = danger states, nothing forbidden. The optimum is C.

Nesting τ_C ≤ τ_B ≤ τ_S pathwise:
- S stops only at doomed states where Bayes would stop.
- Forcing stops only raises continuation values, because V_B ≤ H at decision states.
  So wherever Bayes stops, C stops.

Hence the layers assemble into a feasible plan attaining the lower bound (i). ∎

**CHECKED NUMERICALLY**: closed form = LP on 300 random constant-cost instances
(1200 points, max error 5.3e−15).

**Corollary (survival clipping).** The greedy rule "target survival = c_parent if Bayes
continues, 0 if Bayes hands off; clip into [L, min(c_parent, U)]" is frontier-optimal
for constant H, E. It is the same policy written behaviourally.
- PROVED via Theorem 4.
- CHECKED: 0.000 gap on 300 random points (`experiments clip`).

### 4.4 Q1(i): Markov in (k, W)? No; Markov in (k, W, level), or one coin plus (k, W): yes

**Diamond instance** (`experiments.diamond`): G = ({0},{0,1},{0,1},{0,1}), B = 1, H = 1, E = 2.
- The danger states are (2,1) and (3,1).
- (3,1) is reached both from (2,1), where survival is already cut, and from (2,0),
  where it is not.

At r* = 0.5 every safe-completable danger visit requires survival exactly 1/2.
- A Markov-(k,W) policy gives (2,1)→(3,1) survival u(1−q₂₁)(1−q₃₁) = 1/2 and
  u(1−q₂₁) = 1/2, so q₃₁ = 0.
- Then (2,0)→(3,1) forces u(1−q₂₀) = 1/2.
- So the policy must hand off half the mass *pre-emptively* on paths through (2,0) that
  never meet danger. The frontier policy waits.

Best Markov-(k,W) policy found by multi-start SLSQP (an upper bound on the Markov
optimum) versus F(r):

| advice p | r = 0.5 (r*) | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|
| 0.05: F / Markov | 0.0415 / 0.4928 | 0.0332 / 0.1320 | 0.0249 / 0.0339 | 0.0166 / 0.0234 |
| 0.20: F / Markov | 0.0760 / 0.3960 | 0.0608 / 0.1440 | 0.0456 / 0.0658 | 0.0304 / 0.0458 |

The minimal robustness of Markov policies equals r* here: pre-emptive handoff is robust,
only costly. **Answer:**
- the behavioural (conditional) handoff probability is history dependent;
- but the policy is Markov in (k, W, survival level), equivalently Markov in (k, W)
  given one start-of-route coin θ.

The diamond Markov numbers are **CHECKED NUMERICALLY** (local optimiser). The analytic
argument above is a PROOF SKETCH of strict suboptimality at r*.

### 4.5 Q1(ii): per-stage clipping of the conditional handoff probability

**Rule.** At each state, take the Bayes q ∈ {0,1} and clip it into the one-decision
interval [1 − r/(E−H), r/H]. Use lower end 0 at non-danger states and E = the worst local
breach cost.

**Proposition 5. PROVED.** Take D_n: g_k ∈ {0,1}, B = 0, so every decision state is
danger and safe-completable, with n decision states on the all-zero path.
- Per-stage clipping at its most robust parameter r = r* hands off q* = 1 − H/E at each
  stage.
- Its robustness is H(1 − (H/E)ⁿ). This tends to H, the regret of always handing off,
  while r* = H(1 − H/E).
- The reason is compounding: survival (H/E)ⁿ, so cumulative handoff mass 1 − (H/E)ⁿ
  on a safe path.
- **Per-stage clipping cannot guarantee any robustness level below H(1−(H/E)ⁿ).**

CHECKED: H = 1, E = 2 gives 0.5, 0.75, 0.875, 0.9375, 0.969 for n = 1..5.

**"Repaired" clipping** (largest parameter r′ whose robustness ≤ r, found by bisection),
versus F(r) on D_n with H = 1, E = 2:
- p = 0.05, n = 4: infeasible for r < 0.75. At r = 0.75: F = 0.149 vs 0.445; at r = 0.9:
  0.060 vs 0.227.
- p = 0.4, n = 4: infeasible for all r ≤ 0.9.
- Random constant-cost instances (150 instances, 300 points): repaired clipping is
  infeasible on 77 points, and its max consistency excess is 0.524·H.

**Survival clipping vs per-state E.** Survival clipping (§4.3) is optimal for constant E
but **not** when E varies.
- Counterexample (`test_greedy_fails_with_variable_breach_cost`): G = ({0},{1,2},{0,2}),
  B = 1, H = 1.
  - A breach at stop 2 costs 2, with advice probability 0.33.
  - A breach at stop 3 costs 4, with advice probability 0.12.
  - r = 1.05.
- The cap at the later, costlier danger state (survival ≤ 0.35) makes continuing at
  stop 1 worth 1.33 > H in the forced layers. The optimum hands off 0.65 at stop 1.
  Survival clipping waits and pays the forced cut after exposure.
- Consistency: 0.2265 (clipping) vs 0.0120 (optimal).
- Over random variable-E instances (900 points): clipping is strictly worse on 20, by up
  to 0.087·H.

So for state-dependent E the layered DP (Theorem 3/3′) is needed. Clipping, even of
survival, is not enough.

---

## 5. Q3 — lower bound / worst-case frontier

**Theorem 6. PROVED.** Constant H < E, r ≥ r* = H(E−H)/E.
- (a) For every instance and every advice, F(r) ≤ Φ(r) := max{(E−H)(1−r/H), H(1−r/(E−H)), 0}.
- (b) For every ε > 0, a one-danger-stage instance has F(r) ≥ Φ(r) − ε. Use advice
  π̂ → 1 for the first term and π̂ → 0 for the second.
- Hence on that family no policy with robustness r has consistency below Φ(r) − ε. The
  three-rule policy of Theorem 4 attains ≤ Φ(r) everywhere.

*Proof of (a).*
- Generic fact: for any policy, C(π) ≤ R(π). Indeed
  E_P̂ cost(π) ≤ E_P̂ OPT + R(π) ≤ V* + R(π).
- Apply it to the single-coin mixture M = (H/E)·S + (1−H/E)·C:
  - its survival is H/E at danger-and-safe-completable states and ≥ H/E at
    safe-completable states;
  - so by Theorem 1, R(M) ≤ H(E−H)/E.
- Hence (H/E)ΔS + (1−H/E)ΔC ≤ H(E−H)/E, i.e. **ΔS/(E−H) + ΔC/H ≤ 1**.
- Insert this into F(r) = bΔS + (1−a)ΔC from Theorem 4. A convex combination gives
  F ≤ max(b(E−H), (1−a)H) = Φ(r).

*Proof of (b).* One danger stage is the classical one-decision game. ∎

**CHECKED**:
- max ΔS/(E−H) + ΔC/H = 0.995 on 300 random instances;
- random search over advice on D_n and random structures reaches Φ(r) to 3 decimals
  (`experiments q3`).

**Candour.** The worst-case lower bound is exactly the one-decision (ski-rental) bound.
Multi-stage structure adds nothing to Q3 when H and E are constant. The instance-specific
frontier is new, but it consists of two DP constants.

---

## 6. Computability (coordinator's requirement)

### 6.1 Polynomial exact methods (constant H, any E(f, W)). PROVED (Theorems 1, 3)

- **Budget-level DP:** O(m·|W|·|G|·|𝓛|²).
- **Layered form:** O((|𝓛|−1)·m·|W|·|G|). It is vectorised in `fast.py`: one Bayes-type
  DP per layer.
- Size of 𝓛: |𝓛| ≤ 4 for constant E. Otherwise it is at most 2 + the number of distinct
  caps and floors, which is ≤ 2 + 2·m·|W|. In practice it is the number of distinct
  breach-cost levels. Distinct cap values can be rounded down to a grid to bound
  |𝓛|: that is a safe inner approximation, and its gap is computable by the same DP.
- **r***: closed form (Theorem 2), O(m·|W|·|G|).
- The robustness constraints are per-(k,W) boxes. So the exponential LP is never needed.
  Theorem 1 *is* the "LP with constraints only per (k, W) state".

### 6.2 Timings (CHECKED, `experiments timing`, one core)

| instance | prefixes / sequences | exact LP | level DP | layered |
|---|---|---|---|---|
| m=4, \|G\|=5 | 128 / 513 | 0.01 s | 0.0004 s | 0.0003 s |
| m=5, \|G\|=5 | 588 / 2 353 | 0.04 s | 0.0004 s | 0.0004 s |
| m=6, \|G\|=4 | 1 320 / 3 961 | 0.07 s | 0.0006 s | 0.0004 s |
| m=6, \|G\|=5 | 2 729 / 10 917 | 0.19 s | 0.0008 s | 0.0006 s |

All agree with the LP to ≤ 5e−15.

The LP has |G|^m terminal constraints. For m = 22 and |G| = 81 that is 81²² ≈ 10⁴², so
the LP is infeasible beyond m ≈ 7.

Realistic grids (`fast.Grid`, increments −40..40 with drift +8, B = 150, loads −300..150
(451 grid points), H = 1, r = 0.8):

| m | constant E (3 layers) | E growing with overflow (42 layers) |
|---|---|---|
| 8 | 0.01 s | 0.05 s |
| 15 | 0.01 s | 0.10 s |
| 22 | 0.02 s | 0.14 s |

The cost is linear in the number of layers and in m. A few hundred load units with up
to ~10³ layers stays under a few seconds per route and r.

### 6.3 Variable handoff cost H(k, W): no exact polynomial method found

- **PROVED (Markov sufficiency).** Under product advice the continuation problem depends
  on (k, W, c, s), where s = Σ x_j H_j is the spent handoff cost. If H depends on W, the
  minimum H along the path also matters, because it enters OPT.
- So the exact policy is Markov in a **two-dimensional continuous budget**. The
  Theorem 3 argument fails because the constraints are no longer boxes in c.
- I have no polynomial exact algorithm and no hardness proof.

**Certified sandwich (Proposition 7). PROVED.** Let Hmax_k / Hmin_k be the max / min of H
over reachable decision states at stages ≤ k.
- **Inner box** (sufficient): s ≤ (1−c)Hmax_k and OPT ≥ min(E, Hmin_k).
- **Outer box** (necessary): s ≥ (1−c)Hmin_k and OPT ≤ min(E, H(k, W_k)).

Both are per-state boxes, so the Theorem 3 DP applies. The inner box yields a **robust
policy** (upper bound U(r)); the outer box yields a **lower bound** L(r) ≤ F(r), since it
is a relaxation. Both are polynomial, and they coincide with F when H is constant.
`sandwich_frontier`.

**CHECKED.** Random instances, H(k,W) = H₀·U[1, 1+spread], 80 instances × 2 values of r
per spread:

| spread | inner feasible | mean F | mean lower | mean (upper − F) when feasible |
|---|---|---|---|---|
| 0.1 | 82 % | 0.120 | 0.106 | 0.0075 |
| 0.3 | 61 % | 0.145 | 0.099 | 0.013 |
| 1.0 | 39 % | 0.174 | 0.072 | 0.008 |
| 4.0 | 45 % | 0.137 | 0.013 | ~0 |

Near r* the inner box is often empty, because the policy would have to be robust against
the worst H at every stage.

A heuristic "calibrated" upper bound (the outer-box DP plan at the largest r′ ≤ r whose
true robustness ≤ r) is exact whenever it is feasible (99–100 %). It is feasible on only
~50 % of points, and its robustness check uses the tree here.

**PROOF SKETCH, not implemented:** for stage-only H, the exact robustness of a level-DP
plan is a longest-path DP over (k, W, level, argmin-H stage). This gives a polynomial
separation oracle for a cutting-plane scheme over level-DP policies.

**Candour.** For constant H the *only* non-trivial part is computational:
- Theorem 1 turns an exponential LP into per-state boxes.
- Theorems 3/3′ give a layered DP.

The mathematics is elementary once the sequence form is written down.

---

## 7. What is proved, checked, conjectured: index

| # | Statement | Status |
|---|---|---|
| T1 | Robustness ≤ r ⟺ survival box (constant H, any E) | PROVED |
| T2 | r* closed form; = H(E−H)/E for constant E, independent of m and width | PROVED; CHECKED 300 inst. |
| P3 | Two-path lower bound on r* for variable H | PROOF SKETCH; CHECKED valid 300/300, not tight 37/300 |
| T3 | Budget-level DP exact; levels in 𝓛 | PROVED; CHECKED 1200 points |
| T3′ | Single-coin layered form, lower bound | PROVED |
| T3′ | Layered form exact for variable E | CHECKED 1200 points |
| T4 | Three-rule mixture and closed form F(r) (constant H, E) | PROVED; CHECKED 1200 points |
| C4 | Survival clipping optimal for constant H, E | PROVED |
| C4 | Survival clipping not optimal for variable E | CHECKED (explicit counterexample; 20/900) |
| Q1(i) | Markov-(k,W) behavioural policies strictly suboptimal | PROOF SKETCH + CHECKED (diamond) |
| P5 | Per-stage conditional clipping: robustness H(1−(H/E)ⁿ) on D_n | PROVED; CHECKED |
| T6 | sup F(r) = Φ(r) (one-decision bound) | PROVED; CHECKED |
| §6.3 | Variable H: state (k,W,c,s); sandwich bounds valid | PROVED (validity); CHECKED (quality) |
| — | No closed form / no polynomial exact method for variable H | CONJECTURE (open) |

---

## 8. Literature (confidence flagged)

Confident:
- Karlin, Manasse, McGeoch, Owicki, *Competitive randomized algorithms for nonuniform
  problems*, Algorithmica 11 (1994) — randomized ski rental (e/(e−1)).
- Purohit, Svitkina, Kumar, *Improving online algorithms via ML predictions*, NeurIPS 2018
  — consistency/robustness for ski rental.
- Wei & Zhang, *Optimal robustness-consistency trade-offs for learning-augmented online
  algorithms*, NeurIPS 2020 — tight frontier for ski rental (ratio form).
- Lykouris & Vassilvitskii, *Competitive caching with machine learned advice*, ICML 2018
  (JACM 2021).
- Koller, Megiddo, von Stengel, *Efficient computation of equilibria for extensive
  two-person games*, GEB 14 (1996); von Stengel, *Efficient computation of behavior
  strategies*, GEB 14 (1996) — sequence form.
- Riedel, *Optimal stopping with multiple priors*, Econometrica 77 (2009) — robust (maxmin)
  stopping, not regret.
- Antoniadis, Gouleakis, Kleer, Kolev, *Secretary and online matching problems with
  machine learned advice*, NeurIPS 2020.

Fairly confident:
- Diakonikolas, Kontonis, Tzamos, Vakilian, Zarifis, *Learning online algorithms with
  distributional advice*, ICML 2021. Distributional advice for ski rental is the closest
  "advice = distribution" setting; it optimises expected cost under samples, not a
  regret–consistency frontier. **Must check** whether they discuss robustness.
- Gollapudi & Panigrahi, *Online algorithms for rent-or-buy with expert advice*, ICML 2019.
- Angelopoulos, Dürr, Jin, Kamali, Renault, *Online computation with untrusted advice*,
  ITCS 2020.
- Bamas, Maggiori, Svensson, *The primal-dual method for learning augmented algorithms*,
  NeurIPS 2020.
- Shin, Lee, Lee, An, *Improved learning-augmented algorithms for the multi-option ski
  rental problem…*, ICML 2023. Multi-option ski rental is related to the variable-H case
  of §3. **Must check** whether time-varying buy prices with an oblivious adversary are
  already solved there or in older "rent-or-buy with varying prices" work. If so, the
  variable-H content may also be known.
- Christianson, Shen, Wierman, *Optimal robustness-consistency tradeoffs for
  learning-augmented metrical task systems*, AISTATS 2023.

Uncertain (do not cite without checking):
- Additive-regret (minimax regret) optimal stopping with oblivious adversaries.
- Bayesian–minimax "best of both worlds" stopping papers.

I do not know a paper with exactly the multi-stage first-passage version. But Theorem 4
is a direct consequence of ski-rental clipping plus layering, so a referee may regard
it as folklore.

All of these go into `VERIFY_CITATIONS.md` before any use.

---

## 9. Recommendation

- **Q1 (structure): partially non-trivial.**
  - Per-stage clipping is not merely suboptimal; it is *not robust* (P5). That is a good
    cautionary result.
  - The right object is the survival plan with a single coin.
  - For constant H and E it collapses to a three-rule mixture (T4). For variable E it
    needs the layered DP (T3′), and survival clipping fails.
- **Q2 (r*): trivial for constant H.** It is the one-decision value, and nothing scales
  with m. For variable H it is genuinely multi-stage, but I could neither characterise it
  nor compute it polynomially.
- **Q3: inherits the ski-rental bound exactly**, so no new lower-bound technique.
- **Computation:** for constant H, exact polynomial algorithms that run in milliseconds
  versus an exponential LP. For variable H, only certified sandwich bounds, loose near r*.

**No-go for a theory-led C&OR paper.** The constant-cost theory is too close to
ski-rental clipping, and the one genuinely hard case (variable handoff cost) is
unsolved.

**Conditional go** for an applied paper where the single-coin frontier policy is a
cheap, provably r-robust safety layer around BATON. Two conditions:
1. Q4 shows a material reduction of the LaDe-type loss at a small consistency price.
2. Realistic H is close enough to constant (spread ≲ 0.3) that the sandwich gap is
   small, or H is taken constant per route.

A cheaper alternative check before Q4: measure the spread of H(k, W) and the number of
distinct E levels on the benchmark routes. If H varies a lot, the theory that applies
is the unsolved part.

---

## 10. Variable handoff cost (the benchmark case), added 2026-12-11

**Scope.** The author's question: on the 62 benchmark routes, H_k and E_f vary along the
route.

**Checked on the routes (`route_specs`):**
- H_k is non-increasing in k on 62/62 routes.
- E_f is non-increasing on 62/62 routes.
- Both depend on the stop only, not on the load.
- E_{k+1}/H_k ≥ 1.57 everywhere.
- The within-route H spread has median 51% and max 119%.

Then OPT for a breach at f is H_{f−1}.

**Headline.**
- **(A) holds for r\*.** r* is computable exactly in polynomial time, for stage-only H of
  any shape. With an augmented state it also works for fully general H(k,W) and E(f,W).
  Monotonicity is not needed.
- **(A) does not fully hold for the frontier.** The exact frontier policy needs a
  two-dimensional continuous budget. I give an exact-in-the-limit cutting-plane DP that
  converged to the LP optimum within 4 iterations on all 170 small instances tested, with
  polynomial work per iteration. I also give a polynomial robust policy and a certified
  lower bound with a small gap. I have no polynomial bound on the exact frontier.
- **(B) hardness: none found, and none of the subset-sum type is possible for r\***,
  because r* is polynomial.

Code:
- `code/transvrp/robust/varh.py`: exact recursion, greedy budget policy, relaxations;
- `pl.py`: exact piecewise-linear arithmetic;
- `fast2.py`: vectorised grid version;
- `sddp.py`, `sddp_grid.py`: cutting-plane DP;
- `realistic.py`: scale check on the 62 routes.

Tests: 6 more in `code/tests/test_robust_v5.py` (16 total, about 2 s).

### 10.1 Answer to (i): the counterexamples are monotone

The 3-path counterexample of §3 (H_1 = 4 ≥ H_2 = 2, E = 6, r* = 5/3 against a two-path
value of 4/3) **is monotone in H**. So monotonicity does not make the two-path formula
tight, nor does it make the survival c a sufficient budget. CHECKED: random monotone
instances also show non-tight pair bounds (`test_three_path_counterexample_monotone_H`).

Monotonicity matters in two places only:
- it makes OPT local (OPT = min(E, H_{f−1})), which removes the "path minimum of H" state
  when H depends on the load;
- it appears in the conjecture of §10.4.

### 10.2 The Abel resource. PROVED

Fix a path and write H_j for H(j, W_j) along it, with c_0 = 1. Abel summation gives

  Σ_{j≤k} (c_{j−1} − c_j) H_j = H_1 − c_k H_k − Φ_k,   Φ_k := Σ_{j<k} (H_j − H_{j+1}) c_j.

Every robustness constraint therefore sits at **one** prefix h of depth k, on the pair
(c, Φ) = (c(h), Φ(h)). Let hmin = min_{j≤k} H_j along the path.

| terminal | constraint |
|---|---|
| breach via g from h | Φ ≥ H_1 − min(E_g, hmin) − r + c (E_g − H_k) |
| safe sequence ending after h (k = m−1) | Φ ≥ H_1 − r − c H_{m−1} |

Φ updates locally: Φ(child) = Φ(h) + (H_k − H_{k+1}) c(h). Φ only appears on the larger
side of these inequalities, so **Φ is a resource: more is never worse.**

Interpretation: Φ is the cost saved by having kept mass on the route while handing off
got cheaper. A handoff now "spends" future savings. This is why the survival c alone is
not a sufficient budget, which explains the 3-path counterexample.

### 10.3 Exact r* in polynomial time. PROVED; CHECKED

**Theorem 8 (requirement functions).** For stage-only H, define req_k(W, c) as the least
Φ(h) for which a robust continuation exists from a prefix at (k, W) with c(h) = c.

(a) req depends only on (k, W) and c. It satisfies the backward recursion

  req_k(W, c) = max( { breach lines at (k,W) },  [k = m−1] safe line,
                     max over safe children W' of  runmin(req_{k+1}(W', ·))(c) − (H_k − H_{k+1}) c ),

where runmin f(c) = min_{c'≤c} f(c').

(b) A robust plan with robustness r exists iff, for every reachable stage-1 load W_1,
min_c req_1(W_1, c) ≤ r. Every local term is affine in r with slope −1, so
**r\* = max(0, max_{W_1} min_c req_1(W_1, c; r = 0))**, obtained in one backward pass.

*Proof of (a).*
- With product advice and an oblivious adversary, the set of robust continuations from a
  prefix depends only on (k, W, c, Φ).
- That set is upward closed in Φ, because Φ is a resource. It is closed, because it is a
  projection of a polyhedron. So feasibility ⟺ Φ ≥ req_k(W, c).
- A choice c' ≤ c at the child is possible iff Φ + Δ_k c ≥ req_{k+1}(W', c') for some
  c' ≤ c, which is the running minimum.
- The adversary picks any child, hence the max over children.

(b) follows by evaluating at the root. ∎

**Lemma 9 (size). PROVED.**
- req_k(W, ·) is convex piecewise linear: lines are convex, running minima of convex
  functions are convex, and maxima of convex functions are convex.
- Its slopes telescope. A slope that originates at stage j and is carried to stage k
  becomes X − H_k, with X ∈ {breach costs} ∪ {handoff costs} ∪ {0}.
- So req_k has at most n_E + n_H + 1 pieces, where n_E and n_H count the distinct breach
  and handoff costs. That is O(m) for the benchmark structure.
- Total time: **O(m·|W|·|G|·(n_E + n_H))**.

**Theorem 8′ (general H(k, W), E(f, W)). PROVED.** Augment the state with hmin, which takes
at most n_H values. Use the resource Ψ = Φ − H(1, W_1). Then r* = max_{W_1} [min_c req_1 +
H(1, W_1)]. Time: O(m·|W|·n_H·|G|·(n_E + n_H)).

**CHECKED NUMERICALLY:**
- `rstar_varh` equals the LP r* on 400 random stage-H instances (200 monotone, 200 not),
  max error 4e−15. Max breakpoints are 5.
- `rstar_general` equals the LP on 300 random H(k,W), E(f,W) instances (error 4e−16).
- The slope lemma holds on random instances (test).
- `fast2.StageGrid` is an exact vectorised implementation that stores req as max-affine
  functions on the slope set. It agrees with the tree recursion to 6e−13.

**Scale (CHECKED, `realistic.py`).**
- Setup: 62 benchmark routes, real H_k and E_f, an illustrative product demand law (cv 0.3,
  load grid 402 points), |G| = 79–146, m = 8–22.
- r* per route takes median 0.07 s and max 0.24 s.
- r*/H̄ has median 0.67, range 0.53–0.78.

### 10.4 The frontier

**Proposition 10 (structure). PROVED.**
- Under product advice the frontier policy is Markov in (k, W, c, Φ). Add hmin for
  general H.
- V_k(W, c_in, Φ) is jointly convex and piecewise linear: it is a parametric LP in its
  right-hand side.
- The survival c alone is not sufficient. The 3-path instance shows histories that end in
  the same (k, W, c) but need different decisions through Φ.

A one-dimensional budget therefore does not exist in general (PROVED by that instance).

**Greedy budget policy (Proposition 11). PROVED robust.**
- Rule: target survival = c_parent if Bayes continues, 0 if Bayes hands off. Clip it into
  the exact robust interval {c ≤ c_parent : req_k(W, c) − r ≤ Φ}. This set is an interval
  because req is convex.
- It is robust for every r ≥ r*: by definition of req, the interval is non-empty whenever
  the state is feasible, and any choice inside keeps every child feasible.
- Cost: O(1) per step after the backward pass.

**CHECKED (optimality):**
- On benchmark-like instances (H non-increasing with spread ≤ 50%, E ≥ 1.6 H), the greedy
  is exactly optimal on 98% of 600 frontier points. The max gap is 0.015 H̄ at r = r* + 0.5.
- **At r = r\* it is exact on 150/150 monotone-H instances, but on only 145/150 non-monotone
  ones** (max gap 0.149).
- CONJECTURE: for non-increasing H the greedy budget policy is frontier-optimal at r = r*.
- Smallest failure: G = ({0},{1,2},{0,2}), B = 1, H = (2, 1), E = 4. Bayes hands off at
  stop 1, and the greedy cuts survival to its floor there. The optimum keeps more mass at
  stop 1 (0.633 instead of 0.483) and hands off at the cheaper stop 2. Keeping mass
  "earns" Φ, which relaxes the stop-2 floor.

**Exact-in-the-limit algorithm: budget-state dual DP (`sddp.py`, `sddp_grid.py`).**
- The node LP at (k, W; c_in, Φ) decides c, with:
  - its own robustness constraint (the pieces of req_k ≤ Φ + r);
  - exact child feasibility (the pieces of runmin req_{k+1} ≤ Φ + Δ_k c + r, for every
    child in the support);
  - cut models θ_g ≥ a + u c + v (Φ + Δ_k c) for V_{k+1}.
- Cuts come from the LP duals, as in SDDP (Pereira & Pinto 1991) on a Markov state space.
- Valid at every iteration (PROVED):
  - the lower bound, because cuts under-estimate a convex V;
  - the robustness of the cut policy, because feasibility is exact.
- Finite convergence holds for PL convex values when the forward pass visits all states.
  This is a PROOF SKETCH via Philpott & Guan (2008). The iteration count has no polynomial
  bound.
- CHECKED on full-tree forward passes:
  - 80 benchmark-like instances: LB = UB = LP F(r), max gap 4e−16, mean 1.0 iterations.
  - 90 harder instances (m ≤ 6, |G| ≤ 5, non-monotone H, E sometimes below H): all closed
    to 1e−14 in at most 4 iterations (mean 1.4).
- Sampled version on grids: on 6 synthetic grid instances (m = 5), LB is within 0.0008 of
  F after 6 iterations.

**Certified polynomial lower bound (`fast2.StageGrid.lower_bound`). PROVED valid.**
- Relaxation: Φ(h) ≤ Φmax_k(W), from a forward max-DP. So c(h) lies in {c : req(c) − r ≤
  Φmax}, which gives per-state boxes.
- The box problem is then solved by the layered DP with binned θ. Coarse bins only relax
  further.
- CHECKED: valid on 120 small points. Mean gap to F is 0.007; max is 0.07.

**Scale (CHECKED, 62 routes, r = r* + 0.1 H̄).**
- Consistency/H̄: greedy (Monte Carlo, se ≤ 0.007) median 0.257; certified lower bound
  median 0.241.
- Certified gap: median 0.015 H̄, max 0.051 H̄.
- Time per route: r* 0.07 s, greedy 0.07 s, lower bound 0.07 s.
- DDP on three routes (short, median, long): see §10.6 (slow, weak lower bound).

### 10.5 What remains open

- A **polynomial bound for the exact frontier** with varying H. The value is a 2-D convex
  PL function per (k, W); the number of its pieces is unbounded so far.
  - CONJECTURE (weak): polynomially many pieces, since only ≤ 4 cut iterations were needed
    on every tested instance.
- **Hardness.** Exact r* is polynomial, and deciding R(π) ≤ r for a Markov (k, W, level)
  policy is a longest-path DP. So a subset-sum reduction cannot work for r* or for
  robustness checking. For the frontier I see no reduction either. NP-hardness of the
  exact frontier is unlikely to be provable by grid encodings, and I make no claim.

### 10.6 Cutting-plane DP at scale (CHECKED; disappointing)

Setup (`realistic.ddp_demo`): three routes (m = 8, 15, 22), r = r* + 0.1 H̄, 10 iterations
with 20 sampled forward paths each, 3–6 minutes per route.

| m | DDP lower bound | box lower bound | DDP policy | greedy |
|---|---|---|---|---|
| 8 | 0.000 | 0.0004 | 0.0005 | 0.0005 |
| 15 | 0.034 | 0.235 | 0.258 ± 0.007 | 0.251 ± 0.007 |
| 22 | 0.056 | 0.164 | 0.169 ± 0.009 | 0.166 ± 0.008 |

All values are consistency/H̄; the two policy columns are Monte Carlo estimates with
common random numbers. Findings:
- With sampling, the cut lower bound converges far too slowly to be useful.
- The DDP policy is statistically indistinguishable from the greedy.
- **The practical tool at scale is greedy + box lower bound.** It certifies a gap of
  about 0.006–0.023 H̄ on these routes, and median 0.015 H̄ (max 0.051 H̄) over all 62.
- DDP is only an exactness check on small trees.

### 10.7 Literature that may already cover parts (confidence flagged)

- **Sequence form:** Koller–Megiddo–von Stengel (1996); von Stengel (1996), GEB 14.
  Confident.
- **SDDP:**
  - Pereira & Pinto, Math. Programming 52 (1991). Confident.
  - Philpott & Guan, Oper. Res. Letters 36 (2008), finite convergence. Confident.
  - Markov-chain SDDP: Philpott & de Matos, EJOR 218 (2012). Fairly confident.
- **Multi-option ski rental:**
  - Shin, Lee, Lee & An, ICML 2023 (learning-augmented, multi-option). Fairly confident.
  - Older competitive multi-option / multislope ski rental: Lotker, Patt-Shamir & Rawitz,
    "Rent, lease or buy: randomized algorithms for multislope ski rental", STACS 2008 /
    SIAM J. Discrete Math. Fairly confident.
  - These have **one** unknown end time and ratio objectives. Our multi-stage first
    passage with load-dependent breach and additive regret is not, to my knowledge, there.
  - "Ski rental with time-varying buy prices": I believe work exists, but I cannot name a
    reference with confidence. **Must search.**
- **Regret constraints carried as a resource in DP:**
  - Poursoltani & Delage, "Adjustable robust optimization reformulations of two-stage
    worst-case regret minimization problems", Oper. Res. (2022). Fairly confident. Two
    stages only.
- **Minimax-regret / robust stopping:** Riedel (2009) for maxmin. I know no multi-stage
  additive-regret first-passage result; flagged as uncertain.

### 10.8 Recommendation for the varying-H case

- **Theory: now a modest but genuine contribution.**
  - The Abel resource and exact requirement functions give a polynomial r* for the
    realistic case. The answer is a DP over (k, W) with convex PL functions whose slopes
    telescope. It is not the ski-rental formula, and the two-path game is provably
    insufficient.
  - The frontier is a 2-D budget DP with exact feasibility: exact-in-the-limit with
    certified bounds, plus a one-pass robust policy with a polynomial certified lower bound.
- **Missing:** a polynomial exact frontier algorithm, and any hardness result.
- **Go/no-go:** this lifts the earlier no-go to a **conditional go** for a C&OR paper whose
  computational core is "exact robust certification and near-exact frontier policies for
  multi-stage first-passage recourse". That still requires Q4 to show a material effect.
  If Q4 fails, the theory alone is too thin for C&OR: the frontier is not closed and the
  constant-cost case is folklore-adjacent.
