# Revision 1: specification of new experiments (written before any of them was run, 23 December 2026)

Existing files `engine.py`, `policies.py`, `run.py`, `instances.py` must NOT be edited: old results depend on them. New code only.

## A. `pool.py`, `run_pool.py`: all policies choose from one candidate pool
`Pool(inst)`; `Pool.at(looks, n)` returns a list of candidates that depends only on the instance, `looks` and `n`, never on the policy:
`best_sortie(inst, looks, w, _seed(0, n))` for w in PRICES = 0, .01, .02, .04, .08, .16, .32, .8; drop empty and duplicate ones (same route and same turn-back table).
Each candidate: the Sortie, g (gain), l (loss), and conditional gains g1 = E[gain | lost], g0 = E[gain | not lost], from `mc_route` with 2000 flights: g1 = mean gain of the lost flights (if fewer than 10 lost flights, g1 = g), clipped to [0, g/l]; g0 = (g - l*g1)/(1-l) so that (1-l)g0 + l g1 = g exactly (g0 = g if l > 1-1e-9).
Cache pools in a dict on the Pool object, key (looks.tobytes(), n). One Pool object is shared by all policies of an instance and T.

Value tables `Table(pool_or_inst, T, Kmax, cost, kind)`, kind in {mean, cond, samp}. Same price levels, grid (60 points) and interpolation/extrapolation as FleetPrice._recompute.
* mean: exactly FleetPrice (reuse its class: call _recompute and read _V, _M). Check: identical V.
* cond: same mean-field paths, but each path point also stores g0, g1 (as above) and the recursion is
  V(k,n,m) = max{ V(k,n-1,m), max_j [ g_j - c(1-m) l_j + (1-l_j) V(k,n-1,m+g0_j) + l_j V(k-1,n-1,m+g1_j) ] }.
* samp: as cond, but instead of the mean-field path (fractional looks), 4 sampled missions per price without fleet limit: in every slot plan at price w for the realised looks, record m = found_mass(realised looks), g, l, g0, g1, fly once (rng from _seed), add the completed looks. Then average m, g, l, g0, g1 over the 4 missions slot by slot; the averaged m is nondecreasing.
Paths do not depend on K or cost: compute once per (T, kind) and cache on the instance.

Policies, all with plan(looks,k,n) -> Sortie or None, choosing from Pool.at(looks,n) plus the empty sortie:
* gain: largest g.
* cap@d: largest g among l <= d (empty if none).
* kn: cap with d = min(1,k/n).
* const@w: largest g - w l (empty if not positive).
* state@c: largest g - w_{k,n} l, w from StatePrice formula in policies.py, Z = V_mean(K,T,0) computed with cost c.
* tmean@c, tcond@c, tsamp@c: largest one-step value Q = g - c(1-m) l + (1-l)V(k,n-1,m+g0) + l V(k-1,n-1,m+g1), compared with skipping, V(k,n-1,m). For tmean use g0 = g1 = g.
m = found_mass(inst, looks); V by linear interpolation in m; V(0,.,.)=V(.,0,.)=0.

`run_pool.py OUT.jsonl a:b[:step] K,.. T,.. METHOD,.. [KEY=VAL]`: same command line, output keys, seeds and mission() as run.py. Missions with the same instance and T share Pool and tables.
Tests in `test_pool.py` (pytest, under 2 minutes): conservation of gains; pool independent of policy; mean table equals FleetPrice; each policy returns a member of the pool or None; cap respects its bound; with cost=0 and k>=n, state behaves as gain.

## B. `small_general.py`: exact optimum for general sorties
Instance: 8 cells, q ~ Dirichlet(0.7,...), visibility classes p=(.80,.59,.33), pi=(.5,.3,.2). 6 sorties. Each is a random route of 2 to 4 distinct cells (routes overlap between sorties); loss probability log-uniform in [.02,.6]. Three outcomes: not lost; lost at one of two random stages with equal probability.
Dependence mode: `less` (survivors complete the whole route, lost drones only a prefix: length 0..len-1), `more` (lost drones complete the whole route, survivors only a prefix, 0..len-1, drawn once per sortie), `none` (whole route in every case).
f as in engine.found_mass. K in {1,2}, T in {3,5}, cost c in {0,.05}. 40 instances per mode; same instances for all K, T, c.
Exact dynamic programme over (look counts, k, n) with memoisation; reward of flying at S: E[f(S+R)-f(S)] - c(1-f(S)) lambda; skipping allowed.
Policies evaluated exactly on the same state space (ties: lowest index), empty sortie allowed:
gain (price zero); best cap (best over the 6 loss probabilities, per instance); best constant price (best over 0 and geomspace(.01,4,24), per instance); state price with Z = OPT(c=0), with Z = 1.5 OPT, and with Z = V_mean(K,T,0); tmean, tcond, tsamp as in A but choosing among all 6 sorties, tables from exact outcome probabilities (mean-field: expected looks; samp: 16 sampled missions per price), prices LV = 0 and geomspace(.01,4,24).
Also at c=0 the upper bound UB = min over prices w>=0 (same grid) and over S on the greedy path (empty set, then the expected looks are NOT used: add the whole route of the largest-gain sortie, up to T times) of f(S) + T*max(0, max_sigma[Delta_sigma(S) - w lambda_sigma]) + w K; assert UB >= OPT - 1e-9.
And assert for the state prices at c=0: value >= rho(K,T) Z - (1-(1-1/T)^T) max(0, Z-OPT) - 1e-9 (rho from theory_check).
Output: `../tables/small_general.tex`, one row per (mode,K,T) and cost, share of the optimum mean (worst) for: state Z=table, tmean, tcond, tsamp, best cap, best constant, gain; print everything, plus means of OPT/UB and of the state price with Z=OPT and Z=1.5 OPT. Use multiprocessing with 2 processes. Command line option `--n` for the number of instances.

## C. `theory_r1.py`: numerical checks
1. Index g*p/lambda for looks with joint law of completion A and loss L, with P(A=0,L=0)=0: exact dynamic programme against the index rule, 3 cells, at most 2 completed looks per cell, K = 1..4, 1000 random instances, gains nonincreasing in the number of looks. Report the largest shortfall.
2. State price with an oracle that errs: general instances as in B but 4 sorties, T=4, K in {1,2}; in every state the rule flies a random sortie whose score is within eps of the best (eps drawn per instance in [0,.05]); check value >= rho Z - (1-(1-1/T)^T)max(0,Z-OPT) - E[sum b_{n-1} * realised error] with b_n=(1-1/T)^n and Z drawn in [.5,2]*OPT; 200 instances; report smallest margin.

## D. Independent validation on synthetic missions: protocol fixed before any run
Purpose: missions that share nothing with the Yosemite incidents used in development, with one frozen version of every method. No method, grid or generator is changed after the first run. All results are reported, whatever their sign.

### `synth.py`: `synth(seed) -> (Instance, K, T, meta)`
rng = default_rng(77_000_000 + seed). Grid and energy model of `Params`, with
* K uniform on {1,2,3}; T uniform on {4,8,12,18}.
* prior shape, uniform on four types: `ring` (lognormal distance, median U(0.8,3) km, sd of log U(0.4,1), uniform bearing); `sector` (the same times exp(4 cos(bearing - b0)), b0 uniform); `clusters` (2 to 4 isotropic Gaussian clusters, centres uniform in area within 4 km, sd U(0.3,0.8) km, Dirichlet(1) weights); `corridor` (polyline of 4 legs of 1.2 km from the launch point, first bearing uniform, turns N(0,0.6), density exp(-d^2/(2*0.3^2)) in the distance d to the polyline). Origin cell gets 0. Scaled to total mass U(0.7,0.95).
* sweep hazard h_v = min(0.5, hbar * exp(a Z_v) / mean(exp(a Z))), hbar log-uniform on [0.002,0.03], a U(0.3,1.8), Z = r Z_q + sqrt(1-r^2) Z_f, r uniform on {-0.6,0,0.6}, Z_f the standardised smooth field of engine.make_hazard (own seed), Z_q the normal scores of the ranks of q_v (scipy.stats.rankdata, norm.ppf((rank-.5)/C)).
* visibility prior Dirichlet(5,3,2); gauge error sigB U(2,10); leg noise cv_leg U(0.05,0.2).
* the true cell is drawn from q (or -1 with the remaining probability).
* meta: shape, hbar, a, r.
### `run_synth.py OUT a:b[:step] METHOD,.. [reps=R]`
METHODS from run_pool (pool policies, one shared Pool per instance) and from run.py (class table C); mission seed = seed + 1_000_000*(rep+1). Same output keys plus shape, hbar, a, r, rep.
### Runs
Tuning set: seeds 0-199, one replication. Test set: seeds 10000-10599, two replications (averaged per mission before any statistics).
Pool policies: gain, kn, cap@{.02,.05,.1,.15,.2,.3,.5}, const@{.005,.01,.02,.05,.1,.2,.4}, state/tmean/tcond @{0,.005,.02,.05}, tsamp@{0,.02}.
Whole methods with their own route search: price, pricec@.02, sres@{2.5,5,10,15}, surv0@{.5,.7,.8,.9}, level@{.05,.1,.2,.4}, rkopenp@{5,10,15,20}.
### Analysis `analyse_r1.py`
* Net value F - c*lw for c in {0,.005,.02,.05}. A parameter is chosen on the tuning set only, by mean net value: (i) one parameter for all missions; (ii) one per class (K, T<=8 or T>=12).
* Paired differences to tcond (for whole methods: to `price`, at c=.02 to pricec@.02): absolute (percentage points of probability) and relative (ratio of means), 95% bootstrap over missions (5000 draws, whole missions with all their replications).
* Primary comparison: tcond against const with one parameter for all missions, c=0 and c=.02. Subgroups declared now: K; T; shape; a above/below its median; r. Everything else is secondary.
* For the Yosemite pool runs (directory pool/): the same comparisons, parameters chosen per setting on the other half of the years as in analyse.py, pooled over the 24 settings with incidents as the bootstrap unit and all settings of an incident kept together.

## Changes of scope (23 December 2026, before any result of these runs was looked at)
* Yosemite pool runs: T = 12 only (12 settings), because of computing time.
* analyse_r1.py: state, tmean and tsamp are not tuned; at cost c the version told c is used.
* Conditional gains of pool candidates are computed at first use (same seeds, same values).
* After an independent check of the code, still before any result was looked at: lower ends of the grids of the alternatives are added on the same missions (`r1b.sh`): const@0, level@.02, sres@0, surv0@.3, rkopenp@2.5. The per-class comparison also covers the whole methods. The Yosemite pool runs have c = 0 and .02 only.
* Known property of the pool: it holds sorties that are best at some price, so it may hold none below a low cap (in 200 trial missions with other seeds, none with loss at most .02 / .05 / .1 / .2 at the first launch in 57 / 28 / 12 / 4% of missions). The cap rules then skip the slot. To be disclosed.
* Added before any result was looked at: discretisation of the price table (`run_table.py`, `r1c.sh`): 4 / 13 price levels instead of 7, 15 / 30 / 240 grid points instead of 60, 50 / 800 simulated flights instead of 200; uneven hazard, T = 12, K = 1, 2, 4, all incidents; reported as the difference in mean found mass to the reference with 95% bootstrap intervals over incidents.

## Added AFTER the first analysis of the synthetic missions (post hoc, 23 December 2026)
The first analysis showed the choices of rkopenp (20), surv0 (0.9) and, at c = .05, sres (15) at the upper end of their grids. The survival bound had been run without any battery reserve, unlike in the main experiment. This made these alternatives too weak. `r1d.sh` adds, on the same missions and random numbers: rkopenp@25,30,40; closed random keys rkeyp@5,10,15,20,30; sres@20,30; the survival bound with reserves 0, 5, 10, 15 (surv0@.95,.98; surv5, surv and surv15 with .7 to .98). The survival bound is then one family over bound and reserve. The pool comparisons (tcond, const, cap, kn, state, tmean, tsamp) are not touched by this.

## E. Constant prices scaled to each mission (added after all results above were known, before the first run of this section, 23 December 2026)
Question: how much of the advantage over a raw constant price comes from adapting to the mission, and how much from following the state during the mission? `r1e.sh`, same missions, candidates and random numbers as before. Rules (one price for the whole mission, `MissionConst` in pool.py):
* constz@kappa: price kappa Z / K; constzc@kappa: the same plus 0.02; Z from the mean table without a cost; kappa in 0, .1, .2, .3, .5, .75, 1, 1.5, 2.
* launch0@kappa, launch2@kappa: kappa times the price of a drone in the conditional table (cost 0 / 0.02) at the first launch; kappa in .25, .5, .75, 1, 1.25, 1.5, 2.
Two families are reported: scaled by the value (constz, constzc) and by the launch price (launch0, launch2). The rule and kappa are chosen per family and cost on the tuning missions (synthetic: one for all missions, and per class) and per setting on the other half of the years (Yosemite, T = 12). Compared with tcond@c at c = 0 and .02, paired bootstrap as before. All results are reported.

## F. Two additions after a further review (written before the first run of this section, 24 December 2026)
Fleet pricing and all earlier results are unchanged.
1. Skipped slots. Fleet pricing does not compare the sortie it has found with an unused slot at the value of the table. `prices@c` (SkipPrice) does. All 24 settings of the main experiment, same incidents, hazard fields and random numbers, c = 0 and .02 (`r2.sh`). Reported: difference in net value and share of missions that change.
2. Other ways to build candidates. The common candidates come from a search at eight prices, which could favour price rules. `WidePool` adds up to eight sorties per state that no price has produced: insertion routes under a lower bound on the survival probability (.98, .95, .9, .8, .6; reserve 10%), and gain-only closed routes with a fixed reserve (5, 10, 20%), both flown with the reserve turn-back rule. The value tables are not changed. Synthetic missions: tuning on the 200 tuning missions, test on the first 300 test missions, two replications, every parameter tuned again. Rules: conditional table, risk level, k/n, constant price, both families of scaled constants. Reported for c = 0 and .02, whatever the result: lead of the conditional table with the usual and with the wide candidates on the same 300 missions.
Results (24 December 2026). 1: missions changed 1.7% (c=0) and 2.3% (c=.02); net value with the comparison lower by 0.14% and 0.22%, both intervals exclude zero; fleet pricing kept as it is. 2: the conditional table stays ahead of all five rules with the wide candidates (`tables/wide.tex`); its lead over the fixed risk level falls from 16.9 to 10.4% (c=0) and 7.4% (c=.02), so the usual candidates did disadvantage that rule; the other leads change by at most 2 percentage points of relative advantage.
