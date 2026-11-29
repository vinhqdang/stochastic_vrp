# Early visits that change which standby vehicles can help

Prior experiments with the [route-menu model](ROUTE_MENUS.md) rank
routes against a common pool of identical standby vehicles. A primary
vehicle's first stop also determines its position at dispatch. If each
handoff has a response deadline, choosing that stop can change which
standby vehicles can reach it. The research question is when a visit
is worthwhile because it changes **both** the information and the set
of feasible handoffs.

## Model

Every operating route $i$ has a set $A_i$ of feasible early-visit options.
An option $a$ specifies the planned first visit, a feasible completion
of the mandatory service sequence, expected primary cost $c_{ia}$,
and a set $E_{ia}$ of standby vehicles that can reach the handoff by its
deadline. The dispatcher chooses one option per route before the early
observations. Afterward, $Z_{ia}$ is the observed posterior expected
saving attributable to a standby assignment, before any
vehicle-specific transfer charge $d_{iab}$. Eligible edge $(i,b)$
has weight $Z_{ia}-d_{iab}$. One standby can help at most one route, and
each route can take at most one standby. An unused vehicle has value
zero. The objective is

$$
\min_{a_i\in A_i}
\left\{
\sum_i c_{ia_i}
-\mathbb E\left[
  \max_{M\subseteq E(a)\text{ matching}}
  \sum_{(i,b)\in M}(Z_{ia_i}-d_{ia_ib})
\right]\right\},
\qquad E(a)=\{(i,b):b\in E_{ia_i}\}.
$$

Route score blocks are independent. Transfer costs are deterministic
and can vary by route, option, and standby. The marginal law of each
option's score specifies the objective of every fixed plan. The model
can take its feasible options and reachability sets from a road
network, travel-time matrix, and customer or handoff deadlines.

## Geography can create a strict joint benefit

Place two standbys at positions 0 and 10 on a line. Two operating
routes originally plan to meet at position 0, and each has a known
standby value of 6. One route can serve a customer at position 5
first. It then observes a standby value of −4 or 16 with equal
probability, preserving the mean of 6. Its original closed tour is
$0\to0\to5\to5\to0$. Serving the informative stop first gives
$0\to5\to0\to5\to0$. The two stops at 5 are distinct customers, with
the last customer available only later. Both tours serve the same
three customers. At travel cost 0.7 per distance unit, reordering
adds 7 to the unit's cost. The two eligible first stops can be
served before dispatch, and transfer costs are zero in this example.

When the standby reach radius is at least 5 and below 10, the original
position can use one standby and the moved position can use either.
The following expected benefits exclude the travel premium.

| Visit feature | Expected dispatch saving | Gain over the original visit |
| --- | ---: | ---: |
| Original visit | 6 | 0 |
| Refined signal at the original position | 11 | 5 |
| New position with the original score | 12 | 6 |
| New position with the refined signal | 14 | 8 |

The last row is the only gain that exceeds the premium of 7.
A radius below 5 makes the new site unreachable. A radius of at least
10 makes both standbys reachable from the original site, so the
joint gain drops to 2. This gives a strict benefit from reordering
only in the reachability interval $[5,10)$. The model's standby-score
laws are specified directly. The example establishes the mechanism
with a mandatory tour and a physical travel premium.

## Exact valuation and optimization on a corridor

For this case, all standby vehicles lie on a line, share a reach radius,
and have zero vehicle-specific charges. The score depends on the route
and its selected option. For any fixed set of choices, sort operating
routes by their handoff positions and standby vehicles by their
positions. Each route has an interval of eligible standby indices.
Both interval endpoints are nondecreasing along the route order.

For a score threshold $t\ge 0$, call a route active if its score is
greater than $t$. Let $r(t)$ be the maximum cardinality matching of
active routes. The set of matchable operating routes is a transversal
matroid. The greedy weighted-matroid identity gives the realized
optimal dispatch saving as $\int_0^\infty r(t)\,dt$.
[Edmonds](https://doi.org/10.1007/BF01584082)

For a fixed set of active routes, visit the intervals in order and
give an active route the first free standby in its interval if
possible. This gives maximum cardinality. To see the exchange, let
$p$ be the first free eligible standby for the current active route
and let $q\ge p$ be its standby in an alternative optimal matching.
If a later route uses $p$, move it to $q$. Its left endpoint is at
most $p$ and its right endpoint is no earlier than the current
route's. If the current route is unmatched, moving an assignment
from a later route to the current route preserves cardinality. If
$p$ was also unused, assigning it to the current route improves the
alternative. Previously processed routes can therefore be fixed
without reducing the maximum. The ordered-interval setting is a
special case of classical convex bipartite matching. [Glover](https://doi.org/10.1002/nav.3800140304)

The first free standby index is a sufficient state for this greedy
process. A standby skipped for being left of the current interval
cannot serve later intervals. At each route, propagate the
distribution of the pointer using that route's independent activity
probability $\Pr(Z_i>t)$. Sum the probability of assigning each
route to obtain $\mathbb E[r(t)]$. With $L$ distinct positive score
values, the integral is evaluated by summing over $L$ constant
intervals. After sorting and indexing the data, the recurrence
takes $O(mBL)$ time for $m$ operating routes and $B$ standbys. This
avoids enumerating joint score outcomes.

For optimization, build the bipartite graph containing every edge
available under any option. Its connected components separate the
first-stage optimization exactly. Within a component, the solver
enumerates its menu combinations and values each by the recurrence.
If there are at most $q$ options per route and at most $k$ operating
routes per component, the number of valuation calls is at most
$q^k$ per component. A connected corridor can still have exponentially
many menu combinations.

## Strongest quantile relaxation with arbitrary reachability

The earlier quantile lower bound extends to changing eligibility and
vehicle-specific transfer costs. Let $c_i^*=\min_a c_{ia}$.
Couple all scores of route $i$ by a shared uniform variable $U_i$,
independent across routes, and write $Z_{ia}=Q_{ia}(U_i)$ for their
quantile functions. Give the relaxed planner advance knowledge of all
$U_i$. At the relaxed matching stage, use edge

$$
W_{ib}
=\max_{a:\,b\in E_{ia}}\{Z_{ia}+c_i^*-c_{ia}-d_{iab}\}.
$$

An unmatched route uses its cheapest option. A matched route takes the
option that attains its edge weight. Thus $\sum_i c_i^*$ minus the
expected maximum matching weight is a lower bound on the original
cost. The artificial coupling preserves the expected cost of every
fixed plan.

The quantile coupling gives the largest lower bound among relaxations
with independent route blocks and the same option marginals. Fix all
other routes' outcomes. Let $H$ be their best matching value, and
let $H^{-b}$ be their best matching value without standby $b$.
If route $i$ is added, the relaxed matching increases by

$$
\max\{0,\max_a(Z_{ia}+\kappa_{ia})\},
\quad
\kappa_{ia}=c_i^*-c_{ia}
+\max_{b\in E_{ia}}(H^{-b}-H-d_{iab}).
$$

The empty inner maximum is $-\infty$. Conditional on the other
routes, every $\kappa_{ia}$ is fixed. For any coupling of the
shifted scores, the CDF of their maximum is bounded above by the
smallest marginal CDF. Using a common quantile attains the bound at
every threshold because the sublevel events are nested. It therefore
minimizes the conditional expected increase in matching value.
Applying this argument route by route gives the global claim.

With deterministic option scores this relaxation is exact, since
advance information reveals no new uncertainty. A single maximum
matching then optimizes both the options and the allocation. The
general reachability proof concerns the bound's strength. The
prototype implements exact valuation and component search on a
corridor. Its general-network numerical check enumerates small
couplings.

## Literature and scope

Erera, Savelsbergh, and Uyar already study backup vehicles under time
constraints. Their abstract describes primary and backup customer
routes constructed in advance and moving customers between them in
recourse. That is the closest routing precedent found in this search.
The abstract was available and the publisher and author repository
did not provide accessible full text during the review.
The present question is whether changing the actual early visit is
valuable because that same visit changes both observed demand
information and feasible edges into a shared standby pool.
[Erera, Savelsbergh, and Uyar](https://doi.org/10.1002/net.20338)

Singla already studies costly information in combinatorial optimization,
including matching and constraints on simultaneous probes. The
weighted-matching model in his introduction chooses a matching from
probed edges of a given graph.
Florio et al. study demand revelation and partial changes to route
order. The corridor recurrence combines standard interval matching
and weighted matroid rank; the conditional quantile proof uses a
standard extremal coupling. The targeted search has yet to establish
publication novelty for the exact valuation or the joint
location-and-information result. [Singla](https://arxiv.org/abs/1711.00405) · [Florio et al.](https://doi.org/10.1287/trsc.2022.1129)

## Road-network screen

The screen uses four saved Hanoi and Ho Chi Minh City 100-customer
plans, with 26 operating routes in total. For each plan, choose two
standby sites from its original handoff stops to minimize the sum of
driving times from each stop to its nearest standby site. Use the saved
road-distance matrices, constant speed of 25 km/h, and the route-menu
deadline and candidate generator. Up to four alternate first stops are
allowed per route. At least one alternate is feasible for 24 routes.

| Standby response time | Routes that can change their reachable set | Routes that can add a reachable standby |
| ---: | ---: | ---: |
| 5 minutes | 13/26 | 6/26 |
| 10 minutes | 9/26 | 4/26 |
| 15 minutes | 1/26 | 0/26 |

The screen measures geometry under hypothetical placements and response
budgets. It assigns no savings to those changes and uses no measured
standby response times.

A direct empirical comparison would keep the assigned customers and
deadline fixed across all methods, then compare fixed backup routes,
early reordering using prior means, and early reordering with
signal-based standby assignments. The road-network data would need
plausible standby start positions and handoff travel-time budgets.
This would test whether the reachability mechanism appears beyond
the corridor construction.

## Reproduce

```bash
python3 papers/informative_pickup_routing/run_reachable_dispatch.py
```

The script checks exact corridor valuation against scenario
enumeration in 60 cases, component optimization against global
enumeration in 20 cases, and the quantile conclusion on a coupling
grid for 20 arbitrary eligibility examples. In a 60-route synthetic
corridor made from 30 separated copies of the example, the solver
checks 60 assignments across all components. Savings are 0, 30, 30,
and 0 at reach radii 4, 5, 9, and 10, respectively.
