# TRANSVRP v2: predictive recourse (design, 2026-12-09)

Status: **superseded as main direction by `ALGORITHM_V3_STANDBY.md` (2026-12-09); G0 kept as a component test.** Nothing here is in the manuscript yet.

## 1. Why a new algorithm

Two editors rejected the paper for lack of contribution. The current method is BATON's
backward induction with a richer state; its gain is 0.82%. Experiment D (dev, first run)
then showed a failure that no method in the paper handles: when the operator's history is
short or the city's volumes drift, every learned policy (BATON, THR, boosting) is trained
on a fitted demand model that it treats as exact, and on hz it cost about 10% more than
never handing off. All published recourse methods we compare to share this plug-in step.

## 2. Problem restated

A route with m stops, slack B, handoff prices H_k, emergency prices E_k. The operator holds
n recent days of recorded pickups and deliveries per stop, 𝒟 = (p_t, d_t), t = 1..n, with
n small (28) relative to the 2m marginals and the 2m × 2m dependence. The law θ of
tomorrow's day is unknown and may have moved since 𝒟 was recorded. Decide after each stop:
continue or hand off.

Plug-in recourse: estimate θ̂(𝒟), solve the stopping problem under θ̂. Its error has two
parts that the plug-in policy ignores: estimation error of θ̂, and drift between the
window and the evaluated days.

## 3. The idea

**Predictive reduction.** Demands are exogenous: the decision does not change what is
observed. So the Bayes-adaptive recourse problem (unknown θ, prior π) has no exploration
term and reduces exactly to an ordinary optimal stopping problem under the *posterior
predictive* law P(· | 𝒟) = ∫ P_θ(·) π(dθ | 𝒟), with the information state (k, records so
far today). Backward induction by regression on paths drawn from the predictive law
therefore returns the Bayes-optimal policy in the limit, and the within-day records carry
the posterior update of θ automatically (they are regressors). Plug-in recourse is the
special case of a point-mass posterior.

**Hierarchical drift prior, learned from the operator's own past.** The posterior has two
levels:
1. sampling uncertainty of the window: Bayesian bootstrap of the n days, refit of the
   marginals and copula on each draw;
2. drift between the window and the evaluated period: a random log-scale shift
   (z_d, z_p) ~ N(0, Σ) of the delivery and pickup levels, with Σ estimated from how the
   same route's totals moved between consecutive windows earlier in the record.

**Algorithm (PRED-LSM), per route:**
1. From the days before the window, estimate Σ (rolling: next-horizon mean over previous
   window mean, log scale, second moment about zero).
2. For s = 1..S: bootstrap the window, fit the generator, draw (z_d, z_p), sample N/S
   paths, scale deliveries by e^{z_d} and pickups by e^{z_p}.
3. Run backward induction on the pooled N paths with the rich state (totals and
   deviations so far), any learner.

**Amortised version (the transformer, stage 2).** Steps 1–3 cost one refit per route and
window. A set transformer that reads the window 𝒟 (days as tokens, stops as tokens,
permutation-equivariant over stops as in OR-Transformer) together with today's partial
record and outputs the continuation value is a prior-data fitted network for this stopping
problem: trained once on routes and generators drawn from the prior, it needs no refit and
gives a decision in one forward pass. Stage 2 is built only if stage 1 passes G0–G2.

## 4. What is claimed (targets, to be proved or dropped)

- T1 (reduction): with exogenous demand, the Bayes-adaptive handoff problem equals optimal
  stopping under the posterior predictive law; the regression minimiser at each stage is
  the Bayes continuation value.
- T2 (cost of plug-in): in a one-factor model with n window days, a bound on the excess
  expected cost of the plug-in policy over the predictive policy that grows with the
  posterior variance of the level and with the price gap E − H; in particular plug-in can
  be worse than never handing off while the predictive policy never is beyond a stated
  margin.
- T3 (consistency): as n → ∞ and Σ → 0 the predictive policy converges to the plug-in
  policy, so nothing is lost in the stationary, data-rich case (experiments A–C).

## 5. Go/no-go

- **G0 (running, dev days only):** all 62 routes, mapping q = 0, N = 2·10⁴, S = 40. Arms:
  none, oracle, BATON and Boost-F3 each trained on (a) plug-in, (b) bootstrap only,
  (c) bootstrap + drift prior. Pass: (c) cheaper than (a) pooled on at least three of four
  sources for both learners, and (c) not worse than none on any source.
- G1: full dev (5 mappings, N = 10⁵), pre-specified margin; ablation (b) vs (c).
- G2: frozen commit, test days (the same protocol as experiment D).
- If G0 fails the design is dropped and recorded here.

## 6. Prior work to separate from (to verify before any claim)

- Florio, Hartl, Minner et al., arXiv:2302.02538: Bayesian learning of an unobserved state
  for correlated demands *within* a route, model parameters known. We address parameter
  and drift uncertainty across days.
- Optimal stopping under parameter uncertainty in finance (Bayesian updating inside the
  stopping problem; robust stopping under model ambiguity, arXiv:1405.2240): known in
  principle; not used for routing recourse and not with a drift prior learned from
  rolling windows.
- Prior-data fitted networks and in-context decision transformers (bandits, Bayesian
  optimisation): no stopping/recourse application found in a first search (2026-12-09).
- TEMPO (own, under review): learns today's day factor from the fleet's records within the
  day, model parameters fixed. Here: uncertainty about the model itself from a short
  window, one route, no fleet pooling. No shared code or results.

All of these go through `VERIFY_CITATIONS.md` before they are cited.

## 7. G0 result

**FAIL (2026-12-09). Design dropped.** Dev days, 62 routes, mapping q = 0, N = 2·10⁴,
28-day window. Pooled cost as a fraction of "none":

| source | BATON plug-in | BATON bootstrap | BATON bootstrap+drift | F3 plug-in | F3 bootstrap | F3 bootstrap+drift |
|---|---|---|---|---|---|---|
| hz | 0.993 | 0.981 | 0.990 | 1.009 | 1.012 | 1.008 |
| sh | 0.802 | 0.799 | 0.806 | 0.810 | 0.821 | 0.810 |
| cq | 0.930 | 0.936 | 0.925 | 0.935 | 0.943 | 0.935 |
| divvy | 0.812 | 0.806 | 0.811 | 0.828 | 0.823 | 0.818 |

Predictive training changes the cost by less than 1% in either direction on every source:
no gain. (The single-route smoke result that looked large was not representative.)
Side observation: on these dev days Boost-F3 is not cheaper than BATON on any source.
