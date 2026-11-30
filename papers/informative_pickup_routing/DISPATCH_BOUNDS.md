# Testing the quantile bound in road-network search

This experiment implements the [reachable-dispatch relaxation](REACHABLE_DISPATCH.md)
inside branch-and-bound. Each operating route chooses one feasible
first-visit option. At dispatch, a standby can reach some options and
pays an option-specific transfer cost. A selected plan is evaluated
over the exact independent product of its fitted score laws.

## Search and comparison bounds

For each search node and route $i$, let $c_i^*$ be its cheapest
remaining primary option. Couple the remaining options by their
quantiles with an independent uniform per route. For standby $b$,
let $W_{ib}$ be the maximum available shifted score among those
options. The shift includes $c_i^*-c_{ia}$ and the transfer charge.
Idle assignments have weight zero. An upper bound on the expected
matching weight of $W$ gives a lower bound on original cost when
subtracted from $\sum_i c_i^*$.

Both search variants exploit the positive-edge components of $W$.
In each component the baseline takes the smaller of two upper bounds
on matching value.

1. **Support maximum.** Give each edge its largest possible weight,
   then optimize a deterministic matching. This preserves assignment
   feasibility and is optimistic about outcomes.
2. **Pooled capacity.** Give each route its best reachable weight in
   each outcome and keep only the component's shared capacity.
   The expected sum of its largest positive route weights is exact
   for that relaxation and fast to compute by the existing threshold
   recurrence.

The quantile variant also evaluates the matching with the coupled
row law. Each exact component value is at most both baseline upper
bounds. With a scenario limit, it retains as many uncertain rows
as fit in the limit and replaces the other rows by their componentwise
support maxima. These replacements increase every realized matching
value, so a valid bound is retained. At every node the quantile variant
keeps the better of the cheap and refined lower bounds.

Both variants start from the same original and prior-mean plans,
branch on the largest remaining menu with the same tie order, and
inherit the parent bound. The quantile variant first queues a node
with its cheap bound. It computes the expensive bound only when the
node would next be expanded. Components with one standby or deterministic
scores already have an exact quantile evaluation from a cheap bound.
A node or time limit leaves a feasible incumbent and a lower bound
from the remaining queue. The scenario limit applies to the bound only.
The incumbent's cost is evaluated exactly. Time limits are checked
between search operations.

For up to five standby vehicles, vectorized dynamic programming over
the set of occupied standbys evaluates a batch of exact matchings.
Larger matching subproblems use SciPy's assignment solver. A connected
component may still have exponentially many distinct score outcomes
and the complete menu search may still have exponentially many plans.

## Validation and setup

The checker compares the assignment evaluator with SciPy on 200
draws and checks the coupled row distribution with unequal marginal
probabilities. On 12 small problems it enumerates every visit plan
and score outcome. Both searches match the optimum. It also checks
the certificates when stopped by a node limit or time limit and
when the scenario limit is one.

The benchmark contains eight synthetic menus on geometric networks
and eight road cases. The synthetic generation uses fixed seeds and
includes both dispersed and clustered standby locations. The road
cases reuse the Hanoi and Ho Chi Minh City 200- and 400-customer plans,
pickup volume at 1.8 times nominal, fee 5, and response limits of 5
and 10 minutes. Two hundred-customer plans use three standbys, and
400-customer plans use four. Staging sites minimize total nearest
road distance to the original first stops. Each route can keep the
first stop or choose one of up to two eligible alternatives. The
largest case has 23 operating routes and 94,143,178,827 combinations.
These are fitted synthetic pickup laws on saved road geometry.

Timings exclude instance construction and include initialization,
bound evaluation, and search. Each comparison alternates the run
order across three repeats and reports the run at the median elapsed
time. The wall-time budget is soft. The results below concern the
search on the fitted optimization problem.

## Results

With a 200-node budget, both variants certify the four 200-customer
road cases. On the synthetic cases, the baseline certifies one of
eight and the quantile variant certifies three. For example, the
eight-route mixed case with seed 2 drops from 93 expanded nodes
to 29, with solve time changing from 0.041 to 0.033 seconds.
On the 12-route mixed case with seed 2, the gap improves from 10.540
to 1.530 at the same node budget, and time increases from 0.124 to
1.120 seconds. The refinement truncates scenario integration in
every call on that case. Node savings and time savings vary separately.

At the 0.5-second wall budget, the baseline certifies five of eight
road cases and the quantile variant certifies seven. Both find the
same incumbents on the two Ho Chi Minh City 400-customer cases.
The baseline leaves gaps of 0.569 and 0.063 at the 5- and 10-minute
response limits, respectively. The quantile variant closes both
gaps. The Hanoi 400-customer 10-minute case remains open under both
methods, with gaps of 1.350 and 1.388 for baseline and quantile.

The extended comparison gives each Ho Chi Minh City 400-customer
case its own 5-second budget. Both variants have the same best
feasible costs. A displayed zero is a closed gap to numerical
tolerance.

| Response limit | Baseline seconds | Quantile seconds | Baseline expanded nodes | Quantile expanded nodes | Baseline gap | Quantile gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 min | 5.0027 | 0.2471 | 8,758 | 364 | 0.468623 | 0 |
| 10 min | 2.1159 | 0.3314 | 4,278 | 396 | 0 | 0 |

The 10-minute case reaches certification about 6.4 times faster
with the quantile refinement. The 5-minute baseline run stops on
its time limit with a positive gap. Both settings share one network.
The comparison isolates the cost of preserving reachable matching in
the bound by using the same quantile row laws, warm starts, branching,
and component decomposition in both variants. It measures search on
fitted laws and benchmark geometry. General scaling and performance
against published optimization solvers remain open.

## Reproduce

Run from the repository root with the shared engine dependencies installed.

```bash
export OPENBLAS_NUM_THREADS=1
python3 papers/informative_pickup_routing/run_dispatch_bounds.py --nodes 200 --repeats 3
python3 papers/informative_pickup_routing/run_dispatch_bounds.py --nodes 100000 --seconds 0.5 --repeats 3
python3 papers/informative_pickup_routing/run_dispatch_bounds.py --nodes 100000 --seconds 5 --repeats 3 --case HCMC-400
```

The default scenario limit is 1,024 per component. Reported gaps are
absolute cost units, calculated as incumbent cost minus certified lower
bound.
