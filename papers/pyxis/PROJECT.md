# PYXIS: searching with drones that may not come back

Paper 13. Self-contained: no code, instances or results shared with the other papers.
The protocol of the later runs (common candidates, synthetic missions) is `code/SPEC_R1.md`.

## Problem
One missing person, hidden in cell v with prior q_v (total mass at most 1). K drones, T launch slots before the deadline, one drone in the air at a time.
A sortie visits cells and sends looks live. A look at v succeeds with probability p_{v,s}, where the visibility class s is common to the mission and unknown.
Charge is read through a biased gauge and use per leg is random; a drone is lost if it runs empty before landing or to a hazard on the way. A drone that returns flies again.
Maximise the probability of finding the person before T slots are used or K drones are lost.
Until detection the only news is "not found", so with looks S the found mass is f(S) = sum_v q_v E_s[1-(1-p_{v,s})^{n_v(S)}], monotone submodular.

## Results to prove
Sortie policy sigma: random looks R, loss indicator l, mean loss lam(sigma); independent across sorties given the policies chosen.
1. **Index rule.** Single-cell sorties, each cell once, no deadline: the order q_v/lam_v decreasing is optimal for every K. (K=1 is the classical quiz / gold-mining rule.)
2. **Fleet budget theorem.** In every slot, with looks S, fly the (possibly randomised) sortie maximising E[f(S+R)-f(S)] subject to mean loss <= K/T. While alive the gain is at least (OPT-f(S))/T, because the slot-average
   of the optimal policy is feasible. With a_t = P(Bin(t-1,K/T) < K), value >= rho_{K,T} OPT, rho = (1/T) sum_t (1-1/T)^{T-t} a_t; K=1: rho >= 1/e; K to infinity: 1-1/e. With an alpha-approximate sortie oracle replace 1/T by alpha/T.
   OPT is the best adaptive policy. The Lagrange multiplier of the constraint is the price of a drone.
3. **One risk level per flight fails.** There are instances with m scales where every rule that holds each flight to one common loss level, however tuned, gets O(1/m) of OPT, while one price gets a constant.
4. **Flight rule.** For a fixed route and price w: turn back iff the reading is below a stage-dependent level.

## Algorithm (fleet price)
Launch decision: price w = V(k,n-1,m) - V(k-1,n-1,m) from a small dynamic programme on (drones k, slots n, found mass m), where a sortie at price level w_j has gain g_j(m) and loss lam_j(m) read off mean-field greedy plans.
Sortie: route search maximising E[gain - w loss], then the exact stopping rule on the gauge.

## Gates (fixed before the full run)
G1 small exact model: fleet price within 2% of the optimum. G2 on Yosemite incidents: beats every tuned baseline (fixed reserve with random-key routes 2026, survival-constrained orienteering, per-flight risk level) with the paired
95% interval above zero in the base setting, K in {1,2}. The tuned constant price is reported as an ablation, whatever the result.
Baseline parameters are tuned on incidents that are not used for testing.

## Data
Yosemite missing-person incidents 2000-2010 (Doherty, Doke; CC BY-NC-SA 4.0; 213 incidents with both initial planning point and find location): used for priors (other years only) and true locations.
Quadcopter energy logs (Rodrigues et al., doi 10.1184/R1/12683453, CC BY 4.0): log sd of cruise power between flights 0.040, within flight 0.024; energy read from voltage has a persistent error of 1.9% of the pack.

## Protocol of the main experiment (fixed on 22 December 2026, before it was run)
Design changes after the first trials (recorded): gauge reads full at launch and capacity is uncertain; routes that need not come back were added to the sortie search; the value table is computed once before the first launch.
In the first trial, without one-way routes, the method did not beat the tuned reserve (+0.4% [-4.6, 5.3]). Trials used 12 to 53 incidents and hazard fields i; the main run uses all 213 incidents and new hazard fields and random numbers (off=100).
Cells: hazard {none, base 0.004, high 0.012, uneven 0.012 with log sd 1.5} x K {1,2,4} x T {6,12}. Every baseline has one parameter, chosen for each cell on the incidents of the other half of the years (even / odd), by the mean found mass.
Main measure: found mass F under the prior; second: probability of detection at the recorded find location. Intervals: bootstrap over incidents. The simple spare-drone rule (`mix`, `rkmix`), the constant price and the budget rule are ours and are reported as ablations.
Published families: random-key routes with reserve or open (2026), survival-constrained orienteering, per-flight risk level, fixed reserve.

## Change of the protocol (22 December 2026, evening)
The first main run (off=100) was stopped after 14 incidents. Two reasons, both seen in its partial output or while checking it:
1. The price was read at the found mass before the sortie. The value of a drone in the next slots has to be read after the gain of the sortie. The corrected rule is `price`; the first one is kept as `old`. On trial seeds (off=2, K=1, T=6, 382 missions) the two differ by +0.1% [-0.4, 0.7].
2. The method lost almost the whole fleet, because a drone had no value after the last slot. A cost c of a lost drone was added (`pricec@c`, c = 0.005, 0.02, 0.05); net value = found mass - c * expected losses before a find.
Baseline grids were widened where the best value was at the edge: reserve 2.5 for reserve, rkey, mix, rkmix; survival bound also with reserve 5; the choice is still made on the other half of the years, for each setting and each c.
The new main run uses hazard fields and random numbers with off=200, not used before.

## Second change of the protocol (22 December 2026, 22:55 GMT+7)
The off=200 run was stopped after 20 of 128 parts, following an independent check of the code. Its partial averages had been looked at. Changes:
1. The survival-bound baseline could return a route that broke its bound (high hazard, bound 0.98: 42 of 43 first sorties). The bound is now enforced at every insertion, several hazard weights are tried, and the grid goes down to 0.5. This makes the baseline stronger.
2. The reserve baseline (and `mix`) chose its route without regard to the reserve rule. It now builds routes for several energies and keeps the best one under that rule. This makes the baseline stronger.
3. The turn-back recursion used 9 bias nodes that overstated the loss probability by up to 6%. It now uses 21 cell-mean nodes, over the reachable readings only (same values as the full grid, about four times faster).
4. Grids: rkopen 5..20 (0 dropped, 20 added); rkmix dropped (never better than mix).
The rule of fleet pricing itself was not changed. The final run uses off=400; the sensitivity runs use off=500.


## Third change of the protocol (23 December 2026, 01:40 GMT+7), made while the off=400 run was in progress
A review of the manuscript and of the partial outcomes (83 to 97 incidents) found that the best value of several baseline parameters was still at the end of its grid, and that the search effort for routes differed between methods. The method itself is not changed.
Added on the same incidents, hazard fields and random numbers (`extra.sh`), all of which can only help the baselines or test our own claims:
risk level 0.4, 0.7; constant price 0, 0.005; hazard survival 0.1, 0.3, also with reserve 2.5; reserve 0 for the reserve, random-key and spare-drone methods; `sres`: fixed reserve with the route search of fleet pricing (joined to the reserve family);
`even`: the K/T mixture policy of the guarantee; `closed`: fleet pricing without one-way routes.

## Fourth change of the protocol (23 December 2026, 06:30 GMT+7), after the results on all 213 incidents were seen
A second review found that our random-key implementation was weak: with the same reserve, one of its sorties gained 3 to 5% less than a simple insertion route. Most of the 6 to 7% advantage over random keys was therefore an advantage in route construction and must not be reported as an effect of pricing.
Added on the same incidents, hazard fields and random numbers (`extra2.sh`, `sens2.sh`):
`rkeyp`, `rkopenp`: random keys with an insertion decoder, local search, several nominal energies and choice by expected gain under the reserve rule (one sortie now equals the best closed route we know at the same reserve); joined to the random-key families, the better version is kept by the tuning;
`level@0.02`; `smix`: spare-drone rule with the route search of fleet pricing; `state@c`: the state price that has the guarantee (new theorem). Fleet pricing is not changed.

## Fifth change of the protocol (23 December 2026, 09:55 GMT+7), after the results with the stronger random keys were seen
Several tunings had again reached the lowest value of their grid (closed random keys 2.5% in 15 of 48 choices at c=0, all with K=4; survival bound with a 2.5% battery reserve; risk level 0.02). Added on the same incidents, hazard fields and random numbers (`extra3.sh`): `rkeyp@0`, `rkopenp@2.5`, `level@0.01`, and the survival bound without battery reserve (`surv0`). Fleet pricing is not changed.

## Sixth change of the protocol (23 December 2026, 10:10 to 10:55 GMT+7), after the third review
Added: `sens3.sh` (ends of the grids for the rows with other gauge errors: reserves 2.5 and 20; the wrong hazard map for one and four drones, which was tested only for two); `extra4.sh` (risk level 0.005, because 0.01 was chosen without hazard, where the risk level is up to 0.6% ahead at c=0.05). Fleet pricing is not changed.

## Seventh change of the protocol (23 December 2026, evening GMT+7), after the fourth and fifth reviews
Added: `sens4.sh` (wrong hazard map on the random numbers and grids of the main experiment; random keys with ten times the budget), `r1e.sh` (constant prices scaled to each mission, `code/SPEC_R1.md` section E), and `extra5.sh` (values above the grids: with a cost of 0.02 the survival bound had chosen its largest battery reserve, 10%, in 39 of 48 cases; now also 15%, and larger reserves for the other methods). Fleet pricing is not changed.
Outcome: the wider grids changed no average by more than 0.1 percentage points. Against constant prices scaled to each mission the conditional table leads by 3.1 to 4.0% (synthetic) and 0.5 to 0.8% (Yosemite, the smallest not significant) at c=0.02.
