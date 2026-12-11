# Novelty check for an ORL note on regret-robust stopping before a barrier (2026-12-11)

Scope: claims (1)-(5) of `THEORY_V5.md` (T1-T4, P5, §10 Theorems 8/8', the (c, Phi)
budget, greedy budget policy, box lower bound) and `ALGORITHM_V5_ROBUST.md` §1, 2, 4-6.
Claim (6) (negative empirical finding) is not a theory claim and is not assessed.

Method and limits. Searches: web search, the arXiv API, Crossref. DBLP was not queried.
"VERIFIED" means title, authors, venue and year were confirmed in Crossref or arXiv (or the
publisher/proceedings page for NeurIPS/ICML papers without a DOI). I read the full text only
of Chawla et al. (Lemma 3.1), Kim-Fan (Lemma 5.1, Thm 5.2) and, by keyword search, Rigter et al.
For every other entry the note on "what it covers" comes from the abstract or search
snippet. A negative result ("NOT FOUND") means I found nothing in the sources above. It is
not a proof of absence: Google Scholar and DBLP, and a forward-citation pass on Lotker et
al. and Shin et al., should be done before submission.

---

## (a) Closest works

| # | Reference | Id | Status | What it covers |
|---|---|---|---|---|
| 1 | Lotker, Patt-Shamir, Rawitz, "Rent, lease, or buy: randomized algorithms for multislope ski rental", SIAM J. Discrete Math. 26 (2012) 718-736 (STACS 2008) | doi:10.1137/100794018; arXiv:0802.2832 | VERIFIED | Several options (setup price, rental rate), one unknown end time, **competitive ratio**. Best-possible randomized strategy for additive instances, e-competitive in general. Nearest "multiple prices" source. Not additive regret, no state process, no advice. |
| 2 | Shin, Lee, Lee, An, "Improved learning-augmented algorithms for the multi-option ski rental problem via best-possible competitive analysis", ICML 2023, PMLR 202:31539-31561 | arXiv:2302.06832 | VERIFIED | Randomized learning-augmented multi-option ski rental. Ratio consistency/robustness. One unknown horizon. |
| 3 | Shin, Lee, An, "On optimal consistency-robustness trade-off for learning-augmented multi-option ski rental" | arXiv:2312.02547 | VERIFIED (arXiv only) | Improved trade-off and first lower bound for randomized learning-augmented multi-option ski rental. |
| 4 | Wei, Zhang, "Optimal robustness-consistency trade-offs for learning-augmented online algorithms", NeurIPS 2020 | arXiv:2010.11443 | VERIFIED | Tight ratio trade-off for ski rental (and non-clairvoyant scheduling). The one-decision template that T6 reproduces in additive form. |
| 5 | Purohit, Svitkina, Kumar, "Improving online algorithms via ML predictions", NeurIPS 2018 | proceedings.neurips.cc 73a427ba... ; journal-style version arXiv:2407.17712 | VERIFIED (NeurIPS page; arXiv 2024 version) | Deterministic (1+1/lambda)-robust, (1+lambda)-consistent ski rental. |
| 6 | Kim, Fan, "Robust and consistent ski rental with distributional advice" | arXiv:2603.29233 | VERIFIED (arXiv; read) | **Closest to T1/T3/T4 in spirit.** Lemma 5.1: a randomized policy is R-robust iff per-day constraints on the CDF F and first moment mu hold. Thm 5.2 / Alg. 2: optimal consistency under those constraints is a geometric CDF / water-filling. "Clamp Policy" clips a threshold into a robust interval. Ratio robustness, one unknown horizon, constant buy price. |
| 7 | Cui, Dinitz, "Ski rental with distributional predictions of unknown quality" | arXiv:2602.21104 | VERIFIED (arXiv) | Distribution p-hat as advice; additive loss OPT + O(min(eta sqrt b, b log b)), Wasserstein-1 error. Additive-loss flavour, but no robustness frontier and one decision. |
| 8 | Diakonikolas, Kontonis, Tzamos, Vakilian, Zarifis, "Learning online algorithms with distributional advice", ICML 2021, PMLR 139:2687-2696 | proceedings.mlr.press/v139/diakonikolas21a | VERIFIED | Learning from i.i.d. samples of the instance distribution (ski rental, prophet inequalities). Sample complexity, not a regret-consistency frontier. |
| 9 | Chawla, Gergatsouli, Teng, Tzamos, Zhang, "Pandora's box with correlations: learning and approximation" (venue not checked; I recall FOCS 2020) | arXiv:1911.01632 | VERIFIED (arXiv; read Lemma 3.1) | Lemma 3.1: ski rental with **time-varying buy costs** a_1 >= a_2 >= ..., OPT = min_j (j-1+a_j), e/(e-1)-competitive by restarting Karlin et al. each time OPT changes. The only explicit "time-varying buy price" source found. Ratio, adversary chooses the stopping time, known/monotone cost sequence. |
| 10 | Bienkowski, "Price fluctuations: to buy or to rent", WAOA 2009, LNCS 5893:25-36 | doi:10.1007/978-3-642-12450-1_3 | VERIFIED (Crossref) | Rent-or-buy with a **fluctuating rental price**, competitive analysis, several knowledge models. I did not obtain the full text, so I cannot say whether a time-varying buy price is covered. |
| 11 | Ai, Wu, Huang, "The multi-shop ski rental problem" | arXiv:1404.2671 | VERIFIED (arXiv) | Optimal competitive mixed strategy over shops, closed form and linear-time algorithm. Wang, Li, Wang (arXiv:2002.05808, VERIFIED) add ML advice. |
| 12 | Karlin, Manasse, McGeoch, Owicki, "Competitive randomized algorithms for nonuniform problems", Algorithmica 11 (1994) | doi:10.1007/bf01189993 | VERIFIED | Randomized ski rental, e/(e-1). |
| 13 | Karlin, Kenyon, Randall, "Dynamic TCP acknowledgment and other stories about e/(e-1)", Algorithmica 36 (2003) 209-224 | doi:10.1007/s00453-003-1013-x | VERIFIED | Single-threshold timing problem with the e/(e-1) ratio. TCP-ack is a stop-before-deadline problem, ratio objective. |
| 14 | Fleischer, "On the Bahncard problem", Theoret. Comput. Sci. 268 (2001) 161-174 | doi:10.1016/s0304-3975(00)00266-8 | VERIFIED | Online purchase of discount cards over a trip sequence, deterministic (2-beta)-competitive. |
| 15 | Meyerson, "The parking permit problem", FOCS 2005 | doi:10.1109/sfcs.2005.72 | VERIFIED (Crossref) | Online leasing of permits of several durations, ratio. |
| 16 | Rigter, Lacerda, Hawes, "Minimax regret optimisation for robust planning in uncertain MDPs", AAAI 2021, 35(13):11930-11938 | doi:10.1609/aaai.v35i13.17417; arXiv:2012.04626 | VERIFIED (text searched only) | **Closest on contribution (2).** Regret Bellman equation and DP that is exact for independent uncertainties; notes stochastic and history-dependent policies are needed in general. Adversary chooses MDP parameters, regret against the best policy for that parameter, not against a path-wise clairvoyant. Related: Ahmed et al. JAIR 59 (2017), doi:10.1613/jair.5242; Xu & Mannor CDC 2009, doi:10.1109/cdc.2009.5400796 (both VERIFIED, not read). |
| 17 | Poursoltani, Delage, "Adjustable robust optimization reformulations of two-stage worst-case regret minimization problems", Oper. Res. (2022) | doi:10.1287/opre.2021.2159 | VERIFIED (Crossref) | Two-stage minimax regret as ARO. Two stages only. |
| 18 | Koller, Megiddo, von Stengel, GEB 14 (1996) 247-259, doi:10.1006/game.1996.0051; von Stengel, "Efficient computation of behavior strategies", GEB 14 (1996), doi:10.1006/game.1996.0050 | | VERIFIED (Crossref) | Sequence form: behavioural strategies <-> realisation plans c(h). This is the linearisation in §1. |
| 19 | Baxter, Chacon, "Compactness of stopping times", Z. Wahrsch. verw. Gebiete 40 (1977) 169-181, doi:10.1007/bf00736045; Rosenberg, Solan, Vieille, "Stopping games with randomized strategies", PTRF 119 (2001) 433-451, doi:10.1007/pl00008766; Kaneko, Kline, "Behavior strategies, mixed strategies and perfect recall", Int. J. Game Theory 24 (1995) 127-145, doi:10.1007/bf01240038 | | VERIFIED (Crossref) | Randomized stopping times (a uniform coin plus a stopping rule) and mixed = behavioural under perfect recall. This is the generic form of contribution (3). |
| 20 | Riedel, "Optimal stopping with multiple priors", Econometrica 77 (2009) 857-908 | doi:10.3982/ecta7594 | VERIFIED | Maxmin robust stopping. Not regret, not adversarial paths. |
| 21 | Philpott, Guan, "On the convergence of stochastic dual dynamic programming and related methods", Oper. Res. Lett. 36 (2008) 450-455, doi:10.1016/j.orl.2008.01.013; Pereira, Pinto, Math. Program. 52 (1991) 359-375, doi:10.1007/bf01582895; Philpott, de Matos, EJOR 218 (2012) 470-483, doi:10.1016/j.ejor.2011.10.056 | | VERIFIED (Crossref) | SDDP and finite convergence. Relevant only to the cutting-plane DP (§10.4), not to the ORL claims. |
| 22 | Bauerle, Ott, "Markov decision processes with average-value-at-risk criteria", Math. Methods Oper. Res. 74 (2011) 361-379 | doi:10.1007/s00186-011-0367-0 | VERIFIED | State augmentation by an accumulated "budget" to handle a non-additive criterion. Precedent for the technique behind the (c, Phi) state, not for the result. |
| 23 | Bertazzi, Secomandi, "Technical note: worst-case benefit of restocking for the VRP with stochastic demands", Oper. Res. 68 (2020) 671-675 | doi:10.1287/opre.2019.1901 | VERIFIED (Crossref) | Worst-case (ratio) analysis of restocking in VRPSD. The only worst-case routing-recourse paper found. |
| 24 | Kodialam, "Optimal algorithms for ski rental with soft machine-learned predictions" | arXiv:1903.00092 | VERIFIED (arXiv) | Zero-sum game view of ski rental under a constrained adversary distribution. |
| 25 | Dinitz, Im, Lavastida, Moseley, "Controlling tail risk in online ski-rental", SODA 2024 (Oper. Res. 2026) | doi:10.1137/1.9781611977912.147 | VERIFIED | CVaR-type robustness of ski rental. A different risk notion. |
| 26 | Shah, Rajkumar, "Sequential ski rental problem" | arXiv:2104.06050 | VERIFIED (arXiv) | A sequence of ski-rental problems with unknown buy costs (a learning problem). Not our model despite the name. |
| 27 | Kesselheim, Molinaro, Patton, Singla, "Online algorithms via minimax and posterior matching" | arXiv:2608.01616 | VERIFIED (arXiv) | Yao's principle with correlated priors. Same minimax-over-correlated-laws device as the note after §1 (r* = max_mu [V*(mu) - E OPT]). |
| 28 | Gollapudi, Panigrahi, ICML 2019 (PMLR 97:2319-2327); Lykouris, Vassilvitskii, JACM 68 (2021), doi:10.1145/3447579; Angelopoulos et al., JCSS 144 (2024) 103545, doi:10.1016/j.jcss.2024.103545 | | VERIFIED | Background for advice, consistency and robustness. No overlap found. |
| 29 | Rokhlin, "Minimax perfect stopping rules for selling an asset near its ultimate maximum" | arXiv:1601.00175 | VERIFIED (arXiv) | Minimax regret-type stopping for a price path. The only explicit "minimax regret stopping" item found; different objective (relative to the ultimate maximum). |
| 30 | El-Yaniv, Fiat, Karp, Turpin, "Optimal search and one-way trading online algorithms", Algorithmica 30 (2001) 101-139 | doi:10.1007/s00453-001-0003-0 | VERIFIED | Adversarial price sequences, competitive ratio. |

Not found in any search: a paper on additive-regret (or minimax-regret) stopping of a **state
process** (random walk, bounded increments, adversarial path) before a barrier with a
stage-dependent handoff cost; a paper on regret-robust recourse for VRP with stochastic
demand (the only worst-case VRPSD item is #23, ratio form).

---

## (b) Claim-by-claim

### Observation that affects every claim
When H_k and E_f depend on the stage only, and the support lets the adversary force a
breach at any stage f (or finish safely), the game reduces to **ski rental with a known
time-varying buy price, unknown end time, and additive regret**. #9 (Lemma 3.1) and #1 handle
the ratio versions. The additive version is then a two-point-style LP in m variables.
(This is my own reading of the model, not a statement found in the literature.) What the
load process adds is **reachability structure**: which breach stages and safe completions
are available depends on W, and the adversary's sequence must be consistent with it.
The (k, W) DP is what handles this. Any novelty has to be stated in terms of that
structure, not in terms of the hedging.

### (1) Robustness constraint reduces to per-state constraints
- Constant H (T1, box on survival): **PARTLY KNOWN.** The per-stop-time characterisation
  of robustness is standard for the one-decision ski rental: Kim-Fan #6, Lemma 5.1 gives
  exactly such constraints on F(x) and mu(x). The derivation in T1 is telescoping, and the
  multi-stage tree version with a state-dependent E is not in any source I found. I
  would present it as a short lemma.
- Varying H (Abel summation, pair (c, Phi)): **NOT FOUND.** The only precedents are
  technique-level: state augmentation with an accumulated quantity (#22) and the regret
  Bellman equation (#16), which uses a different regret notion.

### (2) Exact minimax regret r* in polynomial time
- Constant H, r* = H(E-H)/E: **KNOWN in substance.** It is the two-point value of the
  one-decision game. The ratio analogue is classical (#12, #13); I found no source that
  states the additive form, but it is elementary and I would not claim it.
- Stage-varying H via backward convex piecewise-linear requirement functions
  (Thm 8, 8', Lemma 9): **NOT FOUND.** Related: #16 (regret Bellman equation with a DP
  exact for independent uncertainties) and #17 (regret as an ARO). Neither addresses
  an oblivious path adversary against a clairvoyant benchmark with a resource-type
  state. Note #16's remark that history dependence and randomisation are needed, which is
  consistent with the (c, Phi) finding. This is the strongest candidate.
- Independence of horizon and support width: follows from the one-decision value, so
  **KNOWN-in-substance** as a corollary.

### (3) Single coin, three-rule mixture, closed-form frontier
- "One coin at the start, then a deterministic rule": generic equivalence is **KNOWN**
  (#18 sequence form / Kuhn; #19 randomized stopping times). T3' adds that the layers are
  (k, W)-Markov rules, nested pathwise. That is a nice structural fact but is
  **NOT FOUND** only because the setting is new. T3' for variable E is only CHECKED, not
  proved.
- Consistency-robustness frontier as a mixture with closed form (T4, T6): **PARTLY
  KNOWN.** The one-decision ratio frontier is #4, #5, #6 (the Clamp Policy and
  water-filling in #6 are the same clip-into-a-robust-interval idea). Additive, multi-stage
  first-passage version: NOT FOUND. Candidly, T6 states that the worst case equals the
  one-decision bound, so the lower-bound technique is not new.

### (4) Stage-wise clipping is not robust (P5)
**NOT FOUND**, but elementary: independent per-stage hedges compound multiplicatively
(survival (H/E)^n). It is a cautionary proposition, not a theorem.

### (5) A one-dimensional budget is insufficient when H varies
**NOT FOUND.** The 3-path counterexample (H = (4, 2), E = 6, r* = 5/3 against two-path
value 4/3) is concrete and the Abel resource explains it. This pairs naturally with (2).

---

## (c) Verdict and framing

**Is there a publishable new result for an ORL note?** Marginally yes, but only for a
narrow package. The defensible core is claims (2) and (5), supported by (1) with
varying H:

> For finite-horizon stopping before a barrier with an oblivious adversary choosing the
> whole increment sequence, minimax additive regret against the clairvoyant is computable
> exactly in polynomial time even when the handoff price varies by stage, by a backward
> pass of convex piecewise-linear requirement functions in the two-coordinate budget
> (survival, Abel resource); the survival alone is provably insufficient, and the
> two-path (ski-rental) lower bound is not tight.

Everything else is folklore-adjacent: constant-H closed forms (T2, T4, T6) are
one-decision ski rental plus bookkeeping; the single-coin statement is Kuhn/randomized
stopping times; clipping failure (P5) is a remark. Keep those as short remarks or
corollaries and do not list them as contributions.

**Risks.**
1. A referee from the online-algorithms side will say that stage-only H plus a rich
   support is time-varying ski rental (#9, #1, #2), solvable by an LP in m variables.
   The note must show that the load-process support is what forces the (k, W) DP, and
   that the LP is exponential there (|G|^m terminals, §6.2).
2. The additive-regret, clairvoyant-benchmark model must be justified as a model choice,
   because competitive-ratio versions are the norm; the note does not need to compare.
3. T3' for variable E and the 98% greedy optimality are numerical, not proved; leave them
   out or label them conjectures.
4. Claim (6) (regret-robust policies too conservative on routing data) does not belong in
   a theory note.
5. I did not read #10 (Bienkowski), #2/#3 (Shin et al.) in full. A full read of #2/#3 and
   a forward-citation search on #1 and #6 are the main checks still needed.

**Framing that minimises overlap.** Frame it as a **sequential minimax-regret problem
with a realisation-plan (sequence-form) LP and a regret-budget state**, citing
#16, #17, #18, #22, with ski rental only as the one-decision special case and
multislope ski rental (#1) as the stage-only special case. Avoid "learning-augmented",
"consistency" and "competitive ratio" in the title and abstract. State the vehicle
routing application in one paragraph (route-failure recourse; for
context see #23 and, e.g., Dror, Laporte, Trudeau, Transp. Sci. 23 (1989) 166-176,
doi:10.1287/trsc.23.3.166, VERIFIED). Lead with the two-path counterexample and Theorem 8.

---

## Follow-up checks (2026-12-11)

**(1) Shin et al. and Bienkowski.**
- Shin, Lee, Lee, An (arXiv:2302.06832): full text downloaded and keyword-searched
  (additive, regret, random walk, time-varying, first passage, adversar*). Nothing.
  Model: fixed option prices (setup price, rental rate), one unknown end time, competitive ratio, ML
  prediction of the end time. No load process, no additive regret, no stage-varying handoff
  price, no budget/Abel-type reduction, no 3-path example. The follow-up arXiv:2312.02547 was
  not read in full (abstract only).
- Bienkowski (doi:10.1007/978-3-642-12450-1_3): only the abstract was accessible (the
  Springer full text returned an HTML paywall page). It extends ski rental to a **fluctuating
  rental price**, competitive ratio, up to constant/logarithmic factors, with various
  knowledge of the duration. Nothing about additive regret, a constrained adversary or a
  buy price that varies by stage. I cannot exclude content beyond the abstract.

**(2) Forward citations** (Semantic Scholar for Lotker et al. and Poursoltani-Delage; OpenAlex for
Kim-Fan and Rigter et al.; Semantic Scholar was rate-limited for Kim-Fan and had no record of
Rigter's DOI). Titles scanned, abstracts read only for the ones below.
- Lotker et al. (about 75 citing items): all ski-rental/leasing/multislope variants (ratio
  objective). Closest by title: "To rent or to buy in the presence of statistical
  information: the constrained ski-rental problem" (2015; constrains the horizon
  **distribution** by moments, not by a state process), "Rent or buy problems with a fixed
  time horizon" (2013), "Competitive analysis of the online leasing problem with a piecewise
  price function" (2026), "Multislope ski rental: the deterministic ratio tends to 4"
  (arXiv:2612.13287, 2026, ratio). Not read beyond titles. None looks like a stopping
  problem on a load process.
- Kim-Fan (4 citing items, OpenAlex): Lee, Lee, Lee, "Optimal learning-augmented algorithm
  for online bidding" (arXiv:2605.07349, ratio, abstract read), Cardas et al. (arXiv:2610.26214),
  Banerjee et al. (arXiv:2611.15711), "Tree search with distributional predictions". Nothing relevant.
- Rigter et al. (about 25 citing items): robust RL and UMDP papers. Closest:
  Lutz, Vos, Spaan, "Optimizing minimax regret in uncertain MDPs with small sets of
  policies" (arXiv:2608.02509, 2026; abstract read: k policies, the model is revealed
  before execution), a different problem. Nothing on stopping or stage-varying handoff cost.
- Poursoltani-Delage (about 45 citing items): two-stage regret applications. Nearest by
  title: "Technical Note: Risk-averse regret minimization in multistage stochastic
  programs" (Oper. Res. 2023; not read, multistage regret with a stochastic, not
  oblivious, model) and "Protect the decision, not the disaster: regret-robust capacity
  sizing ... with transportation recourse" (arXiv:2610.33361, 2026; not read, two-stage).
  Neither is a stopping problem.

**(3) Verdict.** Unchanged. No source found for the polynomial additive-regret r* with a
constrained (load-process) adversary, the (c, Phi) reduction, or the 3-path counterexample.
Two to flag in the submission checks: read "Technical Note: Risk-averse regret
minimization in multistage stochastic programs" and arXiv:2312.02547 in full. Residual
uncertainty: Bienkowski and the 2013-2015 rent-or-buy variants were judged by abstract/title only,
and Google Scholar and DBLP were not queried.
