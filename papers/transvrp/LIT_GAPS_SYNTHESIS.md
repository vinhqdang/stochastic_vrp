# Literature gap scan: synthesis (2026-12-10)

Inputs: `LIT_GAPS_A_recourse.md` (23 papers), `LIT_GAPS_B_stopping.md` (31),
`LIT_GAPS_C_learning.md` (35). All three scans read abstracts and Crossref/arXiv metadata,
not full texts; every novelty claim below must be checked against full texts before it is
written into a paper.

Closed directions (covered by published work): shared standby fleet with Lagrangian
prices and information-relaxation bounds (Brown & Smith 2020; Brown & Zhang, OR 2022,
10.1287/opre.2021.2181; fluid/re-optimisation companion, OR 2025, 10.1287/opre.2022.0601);
generic "interpolate safe and learned policy, calibrate by conformal risk control"
(Prinster et al. arXiv 2603.02196; arXiv 2605.06479; CSPI-MT arXiv 2408.12004);
signature/Bayes-adaptive state; prophet inequalities (independent values only).

## Candidate directions

**D1. Peak-aware re-sequencing recourse (scan A, gap 1).** With simultaneous pickup and
delivery the visiting order changes the load peak (in pure delivery it does not). New
action set mid-route: continue, re-sequence the remaining stops, hand off, restock.
Nearest work: Florio et al. switch policy (successive-pair swaps, deliveries only; value of
reordering listed as open), arXiv 2201.08866. Theory targets: a minimum-peak ordering rule
for the remaining stops (Johnson / Abdel-Wahab–Kameda type, to be checked for stochastic
pickups and deliveries), a structural result on when re-sequencing dominates a handoff,
and a policy over the four actions. Risk already solved: medium-low (to verify).

**D2. Consistency–robustness frontier for multi-stage first-passage stopping (scan C,
gap B).** Handoff = buy, continue = rent, the load a random walk against capacity; optimal
cost can be 0 so ratios fail and the trade-off must be additive. Target: a Pareto frontier
with a matching lower bound and a trust-region policy that uses BATON as advice. Learning-
augmented stopping exists only for single-acceptance problems (arXiv 2511.03289, 2511.04484).
Highest novelty, hardest; a clean lower-bound instance is the crux.

**D3. Two-threshold stopping band learned from recorded days (scan B, gap 1, with scan C
gap C).** Under log-concave increments the handoff set at each stage is the complement of
an interval; an exact per-stage search over two thresholds gives a basis-free finite-sample
bound and replays exactly on recorded days. BATON already assumes one monotone threshold
(isotonic), so the new part is the two-sided band and the bound. Risk ~35%.

Recommendation: D1 as the paper's algorithmic core (new action exploiting the problem's own
structure, practical, testable on the existing routes), with D3's structure result as its
stopping component if it holds. First go/no-go: on the benchmark routes, the clairvoyant
value of re-sequencing versus handoff-only (an upper bound on what D1 can gain); if it is
below 2–3% of recourse cost, D1 is dropped before any algorithm is written.
