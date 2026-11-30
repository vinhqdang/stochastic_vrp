# Matched road-network benchmark for reachable standby dispatch

This experiment tests the [reachability mechanism](REACHABLE_DISPATCH.md)
on four saved 100-customer plans from Hanoi and Ho Chi Minh City. Each
plan has six or seven operating routes. All policies in a comparison
use the same customer assignments, early-visit cutoff, two standby
vehicles, response deadline, and demand draws.

## Instances and costs

Each route can visit its original first customer or up to two feasible
alternatives with the lowest closed-tour distance. The remaining
customers keep their original relative order. Service at the first stop
must finish by a shared cutoff, taken as the latest original first-stop
completion. The modeled speed is 25 km/h and first-stop service takes
two minutes. A standby can help only if it can drive from its staging
site to the handoff stop within the shared response deadline.

The distributed layout chooses two original first stops to minimize
the sum of distances from each original first stop to its nearest
standby. The depot–satellite layout holds one standby at the original
depot and chooses one first stop to minimize the same objective.
The placement rule uses route geometry and is fixed across policies.

The [route-menu experiment](ROUTE_MENUS.md) supplies pickup-only
gamma demand, capacities, and travel and emergency costs. Its standby
score $Z_{ia}$ for route $i$ and option $a$ assumes the standby starts
from the depot and drives directly to the first remaining customer
$j_{ia}$. For a real staging site $s_b$ and handoff at $h_{ia}$, replace
that first leg by the drive to the handoff and then to $j_{ia}$.
The resulting adjustment is

$$
d_{iab}
= f+c_{\rm km}
\bigl[D(s_b,h_{ia})+D(h_{ia},j_{ia})-D(0,j_{ia})\bigr],
$$

where $f$ is the per-use standby fee. An eligible standby is dispatched
with score $Z_{ia}-d_{iab}$. Other costs and residual emergency detours
use the same depot-based model for all policies. The scores are fitted
on 4,096 training days per route using the observed first pickup's
side of the training median. The held-out replay uses 4,096 further
days, the trained scores, and realized costs. It shares those draws
across policies and response settings.

The full grid has 144 cases. It crosses four plans, two layouts,
nominal pickup volume and multipliers 1.4 and 1.8, fees 5 and 20, and
response deadlines 5, 10, and 15 minutes.

## Comparators and exact evaluation

1. **Fixed backups.** Keep the original first stops. Preassign each
   unfinished route to one reachable standby. Choose the exact best
   fixed map on the fitted laws. Each standby can use the observed
   scores to select at most one route under its map.
2. **Flexible dispatch, original stops.** Keep the same first stops
   and solve an unrestricted matching over reachable edges.
3. **Prior-mean reordering.** Choose the entire plan by optimizing
   matching with prior mean scores. At evaluation, use the same
   signal-based dispatch as the informative planner.
4. **Informative reordering.** Choose the plan by minimizing expected
   cost over the whole independent product of fitted score laws.

The fixed-backup comparator isolates a predetermined assignment
within this test. Erera, Savelsbergh, and Uyar also construct backup
customer routes and move customers between them in recourse.
[Erera, Savelsbergh, and Uyar](https://doi.org/10.1002/net.20338)

The access ablation solves both reorderers with each option's
reachable set intersected with the original stop's reachable set.
An option can lose an edge and can gain an edge only in the full
model. **Access gain** is the informative ablated cost minus the
informative full cost. **Interaction** is the gain of informative over
prior-mean reordering in the full model minus the corresponding gain
in the ablation. This separates additional access from changes in
signal and travel cost that remain possible under the ablation.

For exact matching with two standbys, give each standby an optional
idle slot of value zero. At least one standby can take its own
individually best route in an optimum. If their best routes differ,
giving each its own best is optimal. If they coincide, at least one
standby can take that route and the other takes its best remaining
route. Compare the two orders. The code vectorizes this calculation
across score outcomes and matches SciPy's general assignment solver
on 480 draws with blocked and negative edges. Exhaustive enumeration
over first-visit combinations gives the exact training optimum in the
candidate menus. This benchmark implements the general road-network
case with two standby vehicles.

## Held-out results

The table gives cost savings per fleet day against the specified
comparators, averaged across four saved plans at fee 5. The table
reports point estimates. The script prints all contrasts and their
paired 95% Monte Carlo margins.

| Layout | Pickup multiplier | Deadline (min) | Informative gain over prior means | Access gain | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distributed | 1.4 | 5 | 0.232 | 0.232 | 0.232 |
| Distributed | 1.4 | 10 | 0.232 | 0.232 | 0.232 |
| Distributed | 1.4 | 15 | 0.232 | 0.000 | 0.000 |
| Depot–satellite | 1.4 | 5 | 0.234 | 0.234 | 0.234 |
| Depot–satellite | 1.4 | 10 | 0.234 | 0.000 | 0.000 |
| Depot–satellite | 1.4 | 15 | 0.234 | 0.000 | 0.000 |
| Distributed | 1.8 | 5 | 1.826 | 0.555 | −0.302 |
| Distributed | 1.8 | 10 | 1.821 | 0.551 | −0.297 |
| Distributed | 1.8 | 15 | 2.070 | 0.000 | 0.000 |
| Depot–satellite | 1.8 | 5 | 1.751 | 0.504 | −0.249 |
| Depot–satellite | 1.8 | 10 | 1.807 | 0.000 | 0.000 |
| Depot–satellite | 1.8 | 15 | 2.045 | 0.000 | 0.000 |

Flexible matching on the original stops ties the optimized fixed
backup map in all 144 cases. Informative reordering improves on
prior-mean reordering in 18 cases and ties in 126. All gain cases
use fee 5 and elevated volume. Full reachability beats the access
ablation in six cases, all from HCMC-100-2. In the distributed layout
at multiplier 1.8 and the
five-minute deadline, the full method saves 1.826 ± 0.240 relative to
prior means, and the access gain is 0.555 ± 0.163. The interaction
is −0.302 ± 0.095. These margins reflect Monte Carlo variation
conditional on the four fitted plans and modeled demand.

A positive access gain can coexist with a negative interaction.
For a simple example, put both routes within reach of the first
standby, give each a prior score of 6, and allow one score to be
revealed as 0 or 12 with equal probability. With access to one
standby, the information raises the expected maximum from 6 to 9.
If the uncertain route can also use the second standby, both routes
can receive service in every positive-score outcome. The information
value falls to zero since the sum of their expected scores stays 12.
The original corridor example also has a negative interaction of
\(-3\). In that same example, increasing the competing route's known
saving from 6 to 16 makes the four savings 16, 16, 22, and 24. The
information gain then rises from 0 to 2 when access expands, giving a
positive interaction. Both versions still require the joint change
to cover the travel premium of 7.

The road experiment establishes a localized economic effect under
matched constraints. It uses road geometry with assumed placements,
pickup laws, and prices. The six access gains share one network and
training law, so they are sensitivity cases for that plan.

## Reproduce

Run from the repository root with the shared engine dependencies installed.

```bash
python3 papers/informative_pickup_routing/run_road_dispatch.py
```
