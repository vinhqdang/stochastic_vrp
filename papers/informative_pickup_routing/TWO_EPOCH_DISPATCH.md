# Holding standby capacity across two dispatch epochs

This pilot tests whether preserving standby vehicles for a later wave
improves on immediate dispatch when first visits can be planned for either
policy. It uses the fixed tour and finite posterior score laws from the
[manuscript](informative_pickup_routing.pdf).

## Model and exact benchmark

Routes are divided into two disjoint waves. Before either wave starts, the
planner chooses one feasible first visit per route. At each dispatch epoch
the dispatcher observes the wave's fitted posterior savings and can match
available standbys to reachable routes. An early assignment may occupy its
standby through the second epoch. A standby that is guaranteed to finish
and return before the second epoch is available again at its staging site.
The later score laws are independent of the first wave's observations in
this pilot. There is no reassignment after a handoff.

For fixed visits, let $S$ be the initial standby set. For any $A\subseteq S$,
let $J(A)$ be the expected optimal reward at the second epoch with only
$A$ available. The expectation is taken before second-wave signals are
observed. For a feasible first matching $m$, write $W(m;s)$ for its current
reward at first-wave observation $s$, and $D(m)$ for the subset of
standbys that will still be occupied at the second epoch. Exact early
dispatch chooses
$$
    \max_m\{W(m;s)+J(S\setminus D(m))\}.
$$
The continuation table contains one value per subset of standbys. The
benchmark enumerates the small first-visit menus and integrates the finite
fitted score laws for both waves. This yields a nonanticipating optimum.
The dispatcher sees the second-wave signals only when selecting the second
matching.

The primary comparator maximizes $W(m;s)$ at the first dispatch and uses
the same second-wave matching for the available fleet. We optimize its
visit plan over the full two-wave objective as well, using the exact
expectation of its actual greedy execution. Both planners have access to
the predicted second-wave distribution. We also compare with an independent-
wave planner that optimizes the visits for each wave as though the whole
fleet would be available. A fixed-visit replay uses the exact planner's
visits and changes only the first dispatch rule.

## Opportunity costs and a pricing certificate

The cost of occupying a set of standbys is
$$
 C(D)=J(S)-J(S\setminus D).
$$
For a single standby, a job that occupies it through the second epoch is
accepted at a positive surplus precisely when its current reward
exceeds $J(S)$. A reusable assignment pays zero opportunity cost.

With a single standby and one early route, the break-even premium for
changing to an earlier-release visit has a simple form. Hold its fitted
current reward law $Z$ fixed and let the original option block the
standby while the new option returns it in time. The expected saving
before primary visit costs is
$$
    \mathbb{E}[(Z)_+-(Z-J(S))_+]
    =\mathbb{E}[\min\{(Z)_+,J(S)\}].
$$
The faster return is worthwhile precisely when this quantity exceeds
its primary cost premium. This case separates the value of a release
time change from any improvement in the signal.

For multiple standbys, $J$ is monotone and submodular, so $C$ is
monotone and supermodular with $C(\varnothing)=0$. To see submodularity,
fix the late rewards and take optimal matchings on the union and the
intersection of two available sets $A$ and $B$. Their superposition
decomposes into alternating paths and cycles. A standby in the symmetric
difference can only be a path endpoint and its incident edge belongs to
the union matching. One path cannot contain two such endpoints. Both
endpoints would be standbys with incident edges of the same color, whereas
an alternating path between standbys has even length and opposite endpoint
colors. Recolor each component into two matchings for $A$ and $B$,
placing any exclusive endpoint in its permitted matching. This preserves the
total reward. Taking expectations proves
$J(A)+J(B)\ge J(A\cup B)+J(A\cap B)$.

Let $L(D)=\sum_{b\in D}C(\{b\})$. This is a lower bound on $C(D)$.
The marginal-price rule chooses a matching $m_L$ maximizing
$W(m;s)-L(D(m))$. For each first-wave observation, its regret relative to
the Bellman optimum is bounded by
$$
    C(D(m_L))-L(D(m_L)).
$$
Indeed, the exact advantage of the optimal matching over $m_L$ is at
most the price rule's overvaluation of $m_L$, since it maximizes the
linear-price objective and that objective upper-bounds the Bellman
objective up to the common constant $J(S)$. Immediate dispatch has a related certificate. Its regret is at most
$C(D(m_G))$ for its chosen matching $m_G$, since it already maximizes
current reward. The marginal-price rule is exact if every
feasible busy set occupies at most one standby in each connected component
of the late positive-support graph. Components are additive, and on each
such component $C$ and $L$ agree on the feasible busy sets.

An example shows why the condition matters. Two early jobs are each
reachable by just one standby, with benefits 8 and 7. Both assignments
occupy the vehicle through the second epoch. A later job is reachable by
either standby and offers 10. Each standby's single-removal price is zero,
although removing both costs 10. The immediate and marginal-price rules
earn 15, while holding one standby earns 18. This demonstrates the
mechanism under substitutable late coverage.

## Matched road replay

We use 15 saved City plans of 100 customers, across Hanoi, Ho Chi Minh
City, New York, Paris, and Shanghai. We sort routes by original round-trip
distance and allocate alternating routes to each wave. Both orientations
of this split are run. The second wave is scheduled so its first dispatch
observations cannot arrive before the first dispatch. Two standbys stage
at a pair of original first stops selected by nearest-site distance.
Each menu contains the original first visit and up to two low-distance candidate
detours from the repository's early-visit shortlist that pass the timing
screen. All comparisons use the same menus, staging sites, and fleet size.

The grid crosses load multipliers 1.4 and 1.8, response deadlines of 5
and 10 minutes, and epoch gaps of 30, 90, and 180 minutes. The two
appointment profiles are the original tight windows and the buffered
two-hour windows used in the operating study. A two-minute load transfer
must fit nominal continuation slack. We price an additional standby use
at 5 cost units and charge repositioning travel on a guaranteed return
before the second dispatch. The return test allows a depot unload before
every residual pickup after the first. With nonnegative capped pickup
volumes and the modeled emergency rule, this bounds the return time and
permits reassignment only on guaranteed reuse. Each setting uses 4,096
training and 4,096 paired test days. Pickup loads and appointment windows
are simulated on the saved road geometries. The comparators use the same
observations and actual replay draws. No second-wave outcome is available
to either first-wave rule.

## Results and decision

| Measure | Result |
| --- | ---: |
| Settings and saved road plans | 720 across 15 |
| Strict held-out cost gains over the retrained immediate rule | 9 |
| Settings tied with the retrained immediate rule | 711 |
| Settings with a gain in second-wave handoffs, retrained plans | 0 |
| Settings with a gain in second-wave handoffs, fixed visits | 9 |
| Settings where the marginal-price rule differs in held-out cost from exact dispatch on the exact visit plan | 0 |
| Settings with nonlinear continuation costs for occupying both standbys | 24 |
| Settings with at least one guaranteed reusable assignment, gaps 30, 90, and 180 minutes | 16, 56, and 96 of 240 each |

The nine wins come from two patterns. On `HCMC-100-2`, the buffered
10-minute response setting at load 1.8 gains 0.888 cost units per fleet day
over retrained immediate dispatch. The paired Monte Carlo margin is
0.504, conditional on this plan and the fitted simulation. On fixed visits,
the model gains 2.156 units and 0.354 later handoffs per day. On
`NYC-100-2`, the buffered settings at load 1.8 gain 0.0313 units per day
over the retrained baseline and 0.242 later handoffs per day at fixed
visits. Each pattern repeats over the epoch gaps. The New York outcome also
repeats across the two deadlines. These repeats share geometry and
realized draws.

Replanning the immediate rule avoids the later handoff losses in the two
winning patterns, though at higher cost. The advanced lookahead changes
one visit in each winning setting. Average savings over the full grid are
0.004 cost units per fleet day. The replay shows a local cost mechanism,
with limited evidence for sustained gains from preserving standby
capacity. For this design, the two-epoch extension does not pass the
replication gate for a stronger Transportation Science paper. The result
is conditional on the modeled wave splits, independent demand, fixed stage
locations, and conservative return rule.

## Reproduce

The [case archive](manuscript_results/two_epoch_dispatch.csv) records
held-out contrasts, the fitted gain, and the number of reusable menu
edges. Positive gain means a reduction relative to the named comparator.
`marginal_gain` is the marginal rule's cost minus the exact rule's cost
at fixed visits. `late_handoffs_change` compares the retrained plans.
`same_visits_late_handoffs` holds the exact planner's visits fixed.
`late_interaction` is the all-standby opportunity cost minus the sum of
the singleton prices. The runner verifies the substitution example,
a stochastic one-standby threshold, guaranteed reuse, and the pricing
bound on small randomized menus.

```bash
OPENBLAS_NUM_THREADS=1 python run_two_epoch_dispatch.py --output /tmp/two_epoch.csv
```
