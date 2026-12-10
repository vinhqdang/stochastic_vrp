# Literature gaps B: optimal stopping and coupled sequential decisions

Scope: regression Monte Carlo (RMC) for optimal stopping, duality, multiple stopping, robust stopping,
signatures, prophet inequalities, weakly coupled MDPs. Searched 2026-12-10 via Crossref (metadata check) and
arXiv abs. Limits of the search: Crossref title matching only, no full-text reading of any paper, so "what a
paper covers" below is from my memory of the abstracts and is marked where uncertain. "Verified" = the DOI/arXiv
record exists with the title/author/year shown; it does NOT mean I confirmed the claimed content.

## 1. Reference table

| # | Reference | ID (status) | Problem | Algorithm | Guarantee | Limitation / open question |
|---|---|---|---|---|---|---|
| 1 | Tsitsiklis & Van Roy (2001) Regression methods for pricing complex American-style options. IEEE TNN | 10.1109/72.935083 (verified) | Bermudan stopping | Backward regression on basis | Convergence of fitted-value iteration (Markov) | Error compounds backwards; basis choice ad hoc |
| 2 | Clement, Lamberton, Protter (2002) An analysis of a least squares regression method for American option pricing. Finance Stoch. | not looked up (unverified) | LSM | Longstaff-Schwartz | A.s. convergence in basis size and paths | Asymptotic only |
| 3 | Stentoft (2004) Convergence of the LSM approach. Mgmt Sci | 10.1287/mnsc.1030.0155 (verified) | LSM | polynomial regression | Convergence in basis and paths | No explicit finite-sample rate |
| 4 | Glasserman & Yu (2004) Number of paths versus number of basis functions. Ann. Appl. Probab. | 10.1214/1050516040000008461 (verified, as returned by Crossref) | LSM | LSM | Paths needed grow exponentially in basis size in worst case | Worst case is for Brownian-type states |
| 5 | Egloff (2005) MC algorithms for optimal stopping and statistical learning. AAP | 10.1214/105051605000000043 (verified) | Dynamic programming with learning | Empirical-risk DP | Finite-sample bounds via VC / covering numbers; error accumulates across stages | Rates depend on function class; no structure used |
| 6 | Belomestny (2011) Rates of convergence of simulation-based optimization algorithms for optimal stopping. AAP | 10.1214/10-aap692 (verified) | Stopping | Regression and Egloff-type | Rates, margin-type conditions give faster rates | Needs smoothness; compounding remains |
| 7 | Zanger (2013) Quantitative error estimates for LSM. Finance Stoch. | 10.1007/s00780-013-0204-9 (verified) | LSM | LSM | Explicit L2 error bounds; Zanger (2018, Math. Finance, 10.1111/mafi.12125, verified) extends to dependent samples | Constants blow up in T; assumes Markov |
| 8 | Becker, Cheridito, Jentzen (2019) Deep optimal stopping. JMLR; Becker et al. (2021) EJAM | arXiv 1804.05394 (verified); 10.1017/s0956792521000073 (verified) | High-dim stopping | Parametrise stopping decision (not value) with NN, maximise reward directly | Consistency; lower bound by construction | No rate, no structure used; non-convex |
| 9 | Herrera, Krach, Ruyssen, Teichmann (2024) Optimal stopping via randomized neural networks. Front. Math. Finance | 10.3934/fmf.2023022 (verified) | Stopping, path-dependent | Random-feature RNN + linear regression | Approximation theorem for random features | Rate in width not sharp |
| 10 | Bayer, Hager, Riedel, Schoenmakers (2023) Optimal stopping with signatures. AAP; Bayer et al. (2025) Primal and dual optimal stopping with signatures. Finance Stoch. | 10.1214/22-aap1814 (verified); 10.1007/s00780-025-00570-8 (verified) | Path-dependent stopping | Linear functional of signature features | Universal approximation; dual bounds | Signature truncation level; learns history features (our "Bayes-adaptive" direction) |
| 11 | Rogers (2002) MC valuation of American options. Math. Finance | 10.1111/1467-9965.02010 (verified) | Duality | Martingale dual | Strong duality | Needs a near-optimal martingale |
| 12 | Haugh & Kogan (2004) Pricing American options: a duality approach. Oper. Res. | 10.1287/opre.1030.0070 (verified) | Duality | Dual bounds | Upper bound error controlled by approximation error | Nested simulation for martingale increments |
| 13 | Andersen & Broadie (2004) Primal-dual simulation algorithm. Mgmt Sci | 10.1287/mnsc.1040.0258 (verified) | Upper/lower bounds | Nested MC | Confidence interval for the gap | Nested sampling noise and cost |
| 14 | Desai, Farias, Moallemi (2012) Pathwise optimization for optimal stopping. Mgmt Sci | 10.1287/mnsc.1120.1551 (verified) | Stopping | LP over basis with dual penalty | Upper bound, performance guarantee relative to best basis combination | Bounds are on the value, policy loss not bounded |
| 15 | Belomestny, Schoenmakers, Dickmann/ others: Belomestny et al. (2020) Optimal stopping via reinforced regression. CMS | 10.4310/cms.2020.v18.n1.a5 (verified) | Stopping | Regression with iterated refinement | Improved rates | Smoothness needed |
| 16 | Belomestny, Schoenmakers et al. (2023) Solving optimal stopping via randomization and empirical dual optimization. Math. Oper. Res. | 10.1287/moor.2022.1306 (verified) | Stopping | Empirical dual | Rates for dual | Short on structure |
| 17 | Meinshausen & Hambly (2004) MC valuation of multiple-exercise options. Math. Finance; Bender & Schoenmakers (2006, AAP 10.1239/aap/1158684999, verified); Schoenmakers (2010, 10.1007/s00780-010-0149-1, verified); Bender, Schoenmakers, Zhang (2015, 10.1111/mafi.12030, verified) | 10.1111/j.0960-1627.2004.00205.x (verified) | Multiple stopping, swing | Primal/dual, iterated | Dual representation; iterative convergence | Exercise-count coupling only (our k handoffs are one per route) |
| 18 | Kolodko & Schoenmakers (2006) Iterative construction of the optimal Bermudan stopping time. Finance Stoch. | 10.1007/s00780-005-0168-5 (verified) | Policy iteration | Policy improvement iterates | Monotone improvement; stops after finite steps for finite horizon | Needs conditional-expectation estimates |
| 19 | Riedel (2009) Optimal stopping with multiple priors. Econometrica | 10.3982/ecta7594 (verified) | Stopping, ambiguity | Backward induction under worst-case prior | Requires rectangular (time-consistent) prior set | Static unknown parameter breaks rectangularity |
| 20 | Bayraktar & Yao (2011) Optimal stopping for non-linear expectations I, II. SPA; Bayraktar & Yao (2014) On the robust optimal stopping problem. SICON (10.1137/130950331, verified) | 10.1016/j.spa.2010.10.001 (verified) | Robust stopping | Nonlinear expectations | Time-consistent case only | Same |
| 21 | Brown & Smith (2020) Index policies and performance bounds for dynamic selection problems. Mgmt Sci | 10.1287/mnsc.2019.3342 (verified) | Dynamic selection | Index policies | Information-relaxation bound | Already excluded by you |
| 22 | Brown & Zhang (2022) Dynamic programs with shared resources and signals: dynamic fluid policies and asymptotic optimality. Oper. Res. | 10.1287/opre.2021.2181 (verified; exists). Content from memory: shared resource plus exogenous signals, fluid re-solving policy, O(sqrt N)-type regret; unverified | Shared-resource coupling | Dynamic fluid reoptimisation | Asymptotic optimality | Coupling only through resources/signals |
| 23 | Brown & Zhang (2025) Fluid policies, reoptimization, and performance guarantees in dynamic resource allocation. Oper. Res. | 10.1287/opre.2022.0601 (verified) | same | same | Constant/sublinear regret conditions | Same |
| 24 | Adelman & Mersereau (2008) Relaxations of weakly coupled stochastic DPs. Oper. Res. | 10.1287/opre.1070.0445 (verified) | Weakly coupled DP | Lagrangian / ALP | Ordering of bounds | Excluded |
| 25 | Bumpensanti & Wang (2020) A re-solving heuristic with uniformly bounded loss for NRM. Mgmt Sci | 10.1287/mnsc.2019.3365 (verified) | Resource allocation | Re-solving | O(1) regret under non-degeneracy | Excluded |
| 26 | Gast, Gaujal, Yan (2024) LP-based policies for restless bandits. Math. Oper. Res. | 10.1287/moor.2022.0101 (verified) | Restless bandits | LP / re-solving | Exponentially fast AO under conditions | Independent arms |
| 27 | Hong et al. (2025) Unichain and aperiodicity are sufficient for AO of average-reward restless bandits. Math. Oper. Res. | 10.1287/moor.2024.0678 (verified) | Restless bandits | LP index | AO without UGAP | Independent arms |
| 28 | Goldenshluger & Zeevi (2022) Optimal stopping of a random sequence with unknown distribution. Math. Oper. Res.; Goldenshluger (2026) Optimal single-threshold stopping rules and sharp prophet inequalities. J. Appl. Probab. | 10.1287/moor.2020.1109 (verified); 10.1017/jpr.2026.10117 (verified, 2026, abstract unread) | Stopping with unknown law | Threshold rules | Regret/competitive ratios | Independent observations |
| 29 | Jiang, Ma, Zhang (2025) Tight guarantees for multiunit prophet inequalities and online stochastic knapsack. Oper. Res. | 10.1287/opre.2022.0309 (verified) | Online stochastic knapsack | Threshold / LP | Tight competitive ratios | Independent values, adversarial-order flavour, not path-dependent |
| 30 | Lazaric, Ghavamzadeh, Munos (classification-based policy iteration, 2010/2016 JMLR) | not located by Crossref (unverified) | Policy iteration by classification | Rollout labels + classifier | Finite-sample bound with VC term | Non-structural classes |
| 31 | Karlin (1968) Total Positivity; Karlin & Rinott (1980) Classes of orderings... J. Multivar. Anal. | 10.1016/0047-259x(80)90065-2 (verified for Karlin-Rinott) | Variation diminishing property | n/a | Log-concave kernels do not increase sign changes | Tool, not an application |

Not found / not confirmed: any paper on stopping where the payoff is driven by first passage of a path above a barrier with a recourse (handoff) option and an RMC error analysis. A few Crossref queries (random walk barrier regression, stopping peak constraint) returned nothing relevant. This is weak evidence of absence; run arXiv full-text searches before committing.

## 2. Open algorithmic gaps

### Gap 1. Structure plus classification: a stopping band with no approximation error and non-compounding errors

Question. With increments xi_t log-concave given the factor, the net-load state x moves by a convolution kernel.
The exit cost g(x) = E_k * 1{x outside [a_t, b_t]} is quasi-convex in x. If min(H_t, .) and convolution with a
log-concave kernel preserve quasi-convexity (min with a constant does; convolution does by the variation-diminishing
property: sign changes of f*phi - c are at most those of f - c, with the same sign order for TP2 kernels; Karlin, ref 31),
then the continuation cost C_t(x) is quasi-convex and the optimal handoff set {x : C_t(x) > H_t} is the complement
of an interval: a stopping band with two thresholds per stage (and per posterior state). Stage thresholds depend on
t, not on a basis.

Why existing methods fail. LSM and neural stopping (refs 1-9) fit C_t with generic classes, incurring approximation
error that compounds backwards (Zanger ref 7; Egloff ref 5 explicitly accumulates one stage's error into the next).
Becker et al. (ref 8) parametrise the stopping decision but with an unstructured NN and no rate. Classification-based
policy iteration (ref 30) uses generic classifiers. No structural result for exit-driven costs seen.

Solution and what can be proved. (a) Structure theorem (above; needs: kernel TP2, handoff and restock costs
constant in x, per-stage homogeneity; extend to a Gamma-Poisson posterior state where predictive of the next demand
given cumulative count is negative binomial, which is log-concave but whose kernel varies with state: must check TP2
of the count chain, a conjecture). (b) Algorithm: per stage find (a_t, b_t) minimising empirical cost by exact 1-D
search on paths (O(n log n)); policy class has VC dimension 2 per stage and CONTAINS the optimum, so approximation
error is zero and the generalisation bound is O(sqrt(T^2/n)) with no basis dependence; margin condition gives O(1/n).
(c) Policy-improvement monotonicity and a certificate (Gap 2). Testable on fixed routes with simulated or recorded
demand; compare to BATON-LSM on the same plan cache.

Risk already solved: about 35%. Searched: "optimal stopping variation diminishing", "stopping band log-concave",
"threshold structure inventory stopping" informally; structural thresholds for one-dimensional stopping are classical
(Karlin-style), so the novelty must be the two-sided band under the exit-cost recourse structure plus the
finite-sample consequences. Risk the structure theorem is "folklore" is real; the sample-complexity consequence is
what a referee would credit.

### Gap 2. Exact-expectation dual certificate with certificate-guided refit

Question. Provide a per-route and fleet-level computable optimality gap of the learned handoff rule, then use it to decide where to refit.

Why existing methods fail. Duality (refs 11-14) needs nested simulation for martingale increments (ref 13) or LP over a basis
(ref 14, bounds on value, not on policy loss). Horizon of 5 to 25 stops with integer demands means the one-step
conditional expectation E[V_hat_{t+1}(x + xi) | x] is an exact finite sum, so the Rogers dual (ref 11) can be evaluated
with zero nested noise: only outer-path noise remains.

Solution and proof. Upper bound U = E[max_t (cost_t - M_t)] with M the Doob martingale of V_hat, exact increments.
Provable: gap U - V_policy <= sum_t E|V_hat_t - V_t| style bound (Haugh-Kogan, ref 12) AND a tighter bound localised
to the margin region where the stop/continue decision is wrong; then refit only stages and states where martingale
increments are large. Fleet: sum of per-route certificates under a common-factor mixture (take factor outside).
Risk already solved: about 40%. Searched: dual bounds with exact conditional expectations in discrete models (known as a
trivial special case of Rogers); certificate-guided refinement not found. Value alone is modest; stronger paired with Gap 1.

### Gap 3. Stopping under a static, non-rectangular factor ambiguity

Question. The day factor is a single unknown (static) parameter with an ambiguity set of priors or a Wasserstein ball
around the planning prior. Prior sets of this kind are not rectangular, so the Riedel (ref 19) and Bayraktar-Yao (ref 20)
backward-induction theory does not apply; the worst case over a static factor is time-inconsistent.

Why existing methods fail. Refs 19-20 need time-consistent (rectangular) priors. Your robust gates in planning are static,
the execution layer is not.

Solution and proof. Minimax theorem (randomised stopping rules form a convex compact set, expected cost linear in the prior,
so inf-sup equals sup-inf under convex compact ambiguity), reduce to a 1-D Bayes problem against a worst-case prior
with a conjugate update (state = (t, S_t)); algorithm: fictitious play / mirror descent over prior with LSM or the Gap 1 band
for the best response; guarantee: policy is minimax-optimal for the static set and the regret of the rectangular
relaxation is quantified.
Risk already solved: about 45%. Searched: "robust optimal stopping non-rectangular", "optimal stopping Wasserstein
ambiguity" (only SSRN hits unrelated); stopping with static ambiguity via randomisation minimax is known in statistics
(Wald-type minimax sequential tests), so the OR application, not the minimax argument, would be the novelty.

### Gap 4 (weaker). Rao-Blackwellised or importance-sampled LSM targets for rare overflow

Question. Targets of the regression contain a jump E_k at overflow with probability 1e-2 to 1e-3, so regression noise
is dominated by the rare indicator. Replace the indicator by its exact one-step conditional probability (pmf sum) and optionally
tilt the factor (links to your RARECERT).
Why existing methods fail: refs 1-9 regress on raw pathwise cost. Variance reduction in LSM exists only generally (Belomestny
2018 book chapter on variance reduction, not verified for this structure).
Proof: strict variance reduction (Rao-Blackwell) and a smaller Zanger-type constant. Risk solved: about 50% as general technique; low novelty.

### Gaps examined and judged closed or not worth it
- Common-factor coupling through resources: covered by refs 21-25 (your ruling stands).
- Learning the factor from fleet evidence: this is TEMPO's territory; stopping with unknown law has literature (ref 28) but only independent observations.
- Signatures (ref 10): learns history features, equivalent to your Bayes-adaptive direction; sufficient statistic here is (t, x, conjugate stats), low dimension, so signatures offer little.
- Prophet inequalities (refs 28-29): independence and adversarial/random order; no path-dependent first-passage payoffs; correlated-value prophet results exist but I could not verify any.
- Multiple stopping (ref 17): one handoff per route, no coupling beyond a common factor.

## 3. Ranking (single author, new algorithm plus provable property, testable on fixed routes)

1. **Gap 1** (stopping band by classification; structure theorem plus finite-sample bound free of approximation error). Best match: algorithm, theorem, and a direct comparison to BATON.
2. **Gap 1 + Gap 2 combined** as one paper: band policy plus exact dual certificate and certificate-guided refinement; strengthens the guarantee into a computable per-route gap (higher payoff if Gap 1's theorem holds, otherwise Gap 2 alone is thin).
3. **Gap 3** (static non-rectangular ambiguity with minimax-by-randomisation): clear theoretical hook, moderate risk of prior art, needs conjugate-state assumption.

Caveats stated honestly: the structure theorem requires constant handoff/restock costs in the load and log-concave
(TP2) increments; with the Bayesian (Gamma-Poisson) factor the kernel depends on state and TP2 of the count chain
is unproved by me. Quasi-convexity must be checked numerically on BATON's fitted continuation costs before investing.
Not checked: Lazaric et al. exact reference, Clement-Lamberton-Protter, Nutz-Zhang, any 2025-2026 arXiv preprints.
