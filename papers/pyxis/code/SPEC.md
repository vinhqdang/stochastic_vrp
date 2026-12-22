# Engine specification (Python 3.11 + numba, single thread per process, file `engine.py`)

Units: km, battery 100 = full pack = 15 km of cruise. Launch point = origin.
**Grid**: square cells 0.25 km, centres (i*0.25, j*0.25), kept if distance to origin <= 5 km. Index 0..C-1. Arrays x,y.
**Constants** (dataclass Params, all overridable): e_km=100/15 per km; e_sweep=8.3 per swept cell; leg noise cv_leg=0.10; gauge bias sd sigB=5 truncated at +-2.5 sd; hazard per km of transit h_km=0.001;
sweep hazard h_v = hz * exp(0.8*Z_v-0.32), hz=0.004, Z a smooth standard Gaussian field (white noise smoothed with a Gaussian kernel of sd 3 cells, restandardised over the grid; seeded);
visibility classes p=(0.80,0.59,0.33) with probabilities (0.5,0.3,0.2). Transit hazard of a leg of d km: 1-exp(-h_km*d).
**Found mass** with n_v looks: F(n)=sum q_v * sum_s P_s*(1-(1-p_s)^n_v). Marginal gain of one more look at v: q_v*sum_s P_s p_s (1-p_s)^{n_v}.
Fractional n_v (mean-field plans) use the same formula.

**Flight dynamics** (`fly`): the gauge reads 100 at launch, true charge = reading - B, B~truncated N(0,sigB) fixed within a sortie (new draw for each sortie). Moving a leg of length d and then sweeping the cell uses e=(e_km*d+e_sweep)*(1+cv_leg*xi), xi~N(0,1) clipped to +-2.5
(return leg: e_km*d*(1+cv_leg*xi)). If true charge < 0 at the end of a leg the drone is lost and that cell's look does not count. Otherwise hazard: lost with probability 1-(transit survival)(1-h_v) (return: transit only); if lost to a hazard on
an outbound leg the look does not count either. Looks already made always count.

**Route evaluation and stopping** (`stop_dp(route, gain, w)`): for a fixed ordered list of L cells with marginal gains gain[i] (a cell occurs at most once in a route), compute the optimal turn-back rule and its value. State after completing cell i (i=0 is at base before
launch, decision to launch at all belongs to it): reading r on a grid of step 0.5 from -15 to 115. Keep values per bias node b (9 equally spaced nodes on +-2.5 sd with normal weights, normalised): A[i,r,b] = expected (gain still to come - w*loss) under the chosen action, G and Lm the same split into
gain and loss probability. Node b is alive at reading r iff r-b >= 0. Action home: loss probability h = 1 - P(return-leg use <= r-b)*transit survival. Action continue: expectation over 5 quadrature nodes of xi of: if r-b-e<0 lost; else with hazard probability lost; else gain[i+1] + A[i+1, r-e, b]
(linear interpolation in r). Choose continue iff sum_b wt_b*alive_b*cont_b > sum_b wt_b*alive_b*home_b. At base i=0 the reading is 100 for every b (true charge 100-b), so the path of readings has the same law for every b and the weights wt_b on the nodes still alive are the exact posterior; the choice to stay at base has value 0. At i=0 always continue if launching.
Return (value, gain, loss, policy table cont[i,r]). All numba, no allocation inside inner loops where easy.
`fly(route, policy, rng)` simulates one sortie with that table (nearest grid reading) and returns number of looks completed and lost flag. A Monte Carlo test must agree with stop_dp's gain and loss within 3 standard errors.

**Route search** (`best_sortie(nlooks, w, seed)`): cell score s_v = marginal gain - w*h_v (drop non-positive). For energy budgets beta in {55,70,85,100}: start with the best single cell by (s_v - w*h_km*2d)/(energy of out, sweep, back), then repeated cheapest insertion maximising
(s_v - w*h_km*extra km)/(extra energy) among cells that fit in beta (nominal energy, including return), then 2-opt and or-opt on length, then insert again until nothing fits. Then try reversing the route. Evaluate all candidates by stop_dp and return the best (value may be 0 = stay home).
Then up to 2 improvement rounds on the best: remove a random contiguous 30% of cells, reinsert greedily, accept if stop_dp value improves. Only consider the 300 cells of highest s_v/(energy) to keep it fast. Target <= 5 ms per call.

**Mission simulator** (`mission(policy, inst, K, T, seed)`): inst holds q (prior on grid), hazard, true cell (or -1). For slots t=1..T while k>0: policy returns (route, table) or None (skip slot). Fly, add looks. Loss: k-=1. Return: final looks array, F(looks), hit probability at the true cell
(sum_s P_s(1-(1-p_s)^n); 0 if outside), number of losses, F after each slot. Detection never stops the simulated mission (the reported values are probabilities, so this is exact); also return losses weighted by probability of not yet being found at launch, 1-F.
Use common random numbers: the randomness of slot t depends only on (seed,t).

**Policies** (`policies.py`, class with `.plan(looks,k,n)`; n = slots left including this one):
1. `FleetPrice`: price levels W = 0.25,0.5,1,2,4,8,16,32,64 (x 0.01) and 0. At the start of a mission, for each level j build a mean-field path: from the current looks, repeat T times: r=best_sortie(looks,w_j); record coverage m before, expected gain g, loss lam; add to looks the expected counts (probability that each cell is completed,
from a forward pass or from 200 simulated flights). This gives step functions g_j(m), lam_j(m) (linear interpolation in m; beyond the last point hold the last value scaled by (F_max - m)/(F_max - m_last)). Then DP on a grid of 60 values of m in [0, q total]:
V(k,n,m)=max(V(k,n-1,m), max_j [g_j(m) + (1-lam_j(m))*V(k,n-1,m') + lam_j(m)*V(k-1,n-1,m')]), m'=m+g_j(m), V(0,.,.)=V(.,0,.)=0 (value-to-go in found mass). Launch price w=V(k,n-1,m)-V(k-1,n-1,m) at the current m. Recompute the paths after every 4 slots from the current looks.
2. `ConstantPrice(w)`. 3. `Budget`: per-slot loss budget k/n: bisection on w (8 steps) so that the best sortie's loss is <= k/n (smallest such w; w=0 if already within).
4. `RiskLevel(delta)`: same bisection with constant delta. 
5. `Survival(ps)`: survival-constrained orienteering (Jorgensen, Pavone): maximise gain subject to nominal energy <= 100-reserve 10 and sum of hazard log-survival >= log ps: greedy insertion by gain/(energy + mu*hazard) with bisection on mu, 2-opt; flown as planned, turning home when reading - energy home < 10.
6. `RandomKey(reserve)`: random-key optimiser (Dantas et al. 2026) for one drone: keys sorted give the order, cells inserted while the round trip fits in 100-reserve nominal energy; objective total probability gain; biased random-key genetic algorithm plus simulated annealing on the keys restricted to the
60 best cells by gain/energy; 0.25 s limit replaced by a fixed number of decoder calls (4000) for reproducibility; replanned after each sortie with updated probabilities; in flight turn home when reading - energy home < reserve.
7. `Greedy(reserve)`: best_sortie with w=0 scores but with in-flight rule: turn home when reading - energy home < reserve.
For 5-7 the turn-home rule is checked after each cell against the energy of flying to the next cell, sweeping it and returning: go on only if reading minus that energy >= reserve.
