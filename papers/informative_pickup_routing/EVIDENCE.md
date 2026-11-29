# Literature and robustness checks

## What the literature already covers

| Result or mechanism | Closest work and implications |
| --- | --- |
| Value of learning before a decision | Blackwell's ordering of experiments and expected value of sample information already establish the general comparison. Health-economic work reports value of information over willingness-to-pay thresholds. A positive or nonmonotone information value as a function of a decision price is too broad a novelty claim. [Blackwell](https://doi.org/10.1214/aoms/1177729032) · [Fenwick et al.](https://doi.org/10.1016/j.jval.2020.01.001) · [Barton, Briggs, and Fenwick](https://doi.org/10.1111/j.1524-4733.2008.00358.x) |
| Advance information as a bound and continuous fee search | Information relaxation is established in stochastic dynamic programming. Our quantile bound uses the classical extremal coupling of marginal CDFs for a maximum. The intersection search is a form of dichotomic bicriteria search. The candidate contribution is their specialization to feasible route options and shared standby capacity. [Brown, Smith, and Sun](https://doi.org/10.1287/opre.1090.0796) · [Rüschendorf](https://doi.org/10.1007/978-3-319-64221-5_12) · [Aneja and Nair](https://doi.org/10.1287/mnsc.25.1.73) |
| Information gathered through movement | Informative path planning chooses visits to gather observations. In relief routing, an aircraft surveys damage and changes the routing of ground vehicles. These are close precedents for information whose availability depends on a routing decision. [Tan, Ghuge, and Nagarajan](https://arxiv.org/abs/2311.12698) · [Escribano Macias et al.](https://doi.org/10.1007/s00291-020-00602-z) |
| Observing demand in stochastic routing | Florio et al. update correlated demand forecasts on a fixed route for restocking. Their partial-reoptimization work also permits swapping consecutive customers during execution. These are the nearest routing comparators for early service order and recourse. [Bayesian restocking](https://doi.org/10.1016/j.ejor.2022.10.045) · [Partial reoptimization](https://doi.org/10.1287/trsc.2022.1129) |
| Paying to observe choices before selecting a winner | Pandora's box with nonobligatory inspection allows selection of an unopened option and adaptive inspections. The published one-option model has a PTAS. The [existing benchmark](BENCHMARK.md) compares the committing policy and exact sequential optimum separately from the fixed batch. [Beyhaghi and Cai](https://arxiv.org/abs/2212.01524) · [Fu, Li, and Liu](https://doi.org/10.1145/3564246.3585229) |
| Bike-sharing operations | Stochastic-dynamic inventory routing studies actual inventory and redistribution decisions. Our replay applies a pickup model to return counts and leaves real inventory, truck movements, redistributive decisions, and capacity calibration outside the experiment. [Brinkmann, Ulmer, and Mattfeld](https://doi.org/10.1007/s40685-019-0100-z) |

The most specific mathematical claim is the [fee-shape distinction](FEE_FRONTIER.md)
at a shared standby cutoff. Under independent competition, revealing a
single uncertain score where the prior score is constant yields a weakly
unimodal value curve with a peak at the prior mean. Replacing a coarse
early signal with a Blackwell refinement can yield arbitrarily many
disjoint strictly profitable fee intervals, even at the same prior mean.
The targeted review found no directly matching theorem in the nearest
routing and inspection papers above. The proof uses standard stop-loss
identities. Publication novelty remains open, especially outside the
routing literature.

## Sensitivity on the four City route plans

The score laws are refit under each demand scenario. Training and test
draws are separate within that scenario. These comparisons assess
sensitivity to assumptions, with each method receiving the same law
and cost inputs. The comparator selects early visits on prior mean
scores and uses the same signal-based dispatch at evaluation. Each row
averages four saved City plans and two standby counts. The table
reports the entire configured grid.

| Pickup assumptions | Fee 0 | Fee 5 | Fee 10 | Fee 15 | Fee 20 | Positive cases at fee 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal; gamma, CV 0.30, copula 0.60 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0/8 |
| 1.4× nominal; gamma, CV 0.30, copula 0.60 | 1.150 | 0.260 | 0.000 | 0.000 | 0.000 | 2/8 |
| 1.8× nominal; gamma, CV 0.30, copula 0.60 | 1.450 | 2.552 | 0.990 | 0.000 | 0.000 | 8/8 |
| 1.8×; gamma, CV 0.20, copula 0.60 | 1.337 | 2.472 | 1.579 | 0.964 | 0.000 | 7/8 |
| 1.8×; gamma, CV 0.30, copula 0.30 | 0.575 | 1.596 | 0.787 | 0.126 | 0.000 | 7/8 |
| 1.8×; gamma, CV 0.30, independent stops | 0.529 | 0.000 | 0.000 | 0.000 | 0.533 | 0/8 |
| 1.8×; lognormal, CV 0.30, copula 0.60 | 1.909 | 2.881 | 0.935 | 0.000 | 0.000 | 8/8 |

Savings are cost units per fleet day. At fee 5, matched-mean lognormal
demands preserve the high-volume effect and weaker within-route dependence
reduces it. Moderate volume or independent stops give little or zero
gain at that fee. This supports a regime-dependent result under the
tested laws.

## Replay on observed station returns

The 2025 Jersey City Citi Bike files provide measured trip end times and
station locations. There are 192,675 accepted returns between 06:00 and
10:00 across 109 stations in the specified Jersey City and Hoboken
bounding box. Treat each station-day arrival count as a pickup request
available at the start of a hypothetical collection shift. The
repository's parcel instances supply geography, nominal demand, or
simulated scenario inputs. Its Amazon challenge data supply delivery
manifests, and neither source provides synchronized parcel pickup,
capacity breach, and standby-dispatch logs. [Citi Bike system data](https://citibikenyc.com/system-data) · [Data license](https://citibikenyc.com/data-sharing-policy)

For each chronological split, select the 36 largest stations by training
arrivals, sweep them by angle around a depot at their geographic centroid
into six routes, and order each route greedily by distance. The distance
model uses station coordinates in a local projection. The early-visit
menu contains the original stop and up to two eligible alternatives, as
in the route-menu model. Use one or two standby vehicles. Pickup and
cost outcomes for all options on a day use the same recorded return
counts. Truck capacity, dispatch fees, travel costs, and emergency
costs are hypothetical. The capacity sensitivity is 0.85, 1.00, and
1.15 times the median training route-day load, rounded to a bike.
The replay clips a single station request at truck capacity under the
same convention as the synthetic route experiment.

The **independent** planner optimizes the product of fitted route score
laws. The **aligned** planner enumerates the same route menus while
preserving the actual common-day observations in its training objective.
Both planners and the prior-mean comparator use the same route-local
posterior scores at dispatch. This keeps across-route alignment in the
evaluation and in one planner's objective without fitting a new dispatch
model. Fit the binary signal thresholds and dispatch scores on training
days only. Hold out July–September after training through June, and
October–December after training through September. Each test window has
92 days.

The table reports paired mean savings relative to prior-mean planning
with signal-based dispatch, averaged over both fleet sizes. Each cell
shows independent / aligned.

| Held-out quarter | Truck capacity | Fee 0 | Fee 5 | Fee 10 | Fee 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q3 | 41 | 0.79 / 0.09 | 0.89 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Q3 | 48 | 0.26 / 2.42 | 0.00 / 1.21 | 0.00 / 0.75 | 0.00 / 0.00 |
| Q3 | 55 | 0.00 / 2.68 | 0.00 / 1.58 | 0.00 / 0.00 | 0.00 / 0.00 |
| Q4 | 44 | 0.29 / 0.11 | 0.45 / 0.22 | 0.42 / 0.53 | −3.85 / −3.85 |
| Q4 | 52 | −5.72 / −5.72 | −3.71 / −3.71 | −1.69 / −1.69 | 0.00 / 0.00 |
| Q4 | 60 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |

The median pairwise cross-route correlation in training is about 0.80
in both splits. After removing each route's weekday means, the median
correlations are 0.652 and 0.723. The training and test median route-day
loads are 48 and 65 for the first split, and 52 and 46 for the second.
At the fitted median-load capacity and fee 0, the
aligned planner saves 2.42 in Q3 and loses 5.72 in Q4. On these two
settings, it is positive in 8 and 3 of the 13 complete seven-day
held-out groups, respectively. The adverse result persists even when
route planning uses aligned rather than independent training days.
Savings are conditional on simulated collection costs and holdout
periods. Fleet-wide operational performance still needs actual
pickup and recourse logs.

## Replay on recorded parcel pickups

LaDe-P publishes completed parcel pickups with their locations and
event times. The replay uses the pinned, SHA-256-verified Jilin CSV
and selects the busiest region in the May–July training window.
Region 109 contributes 27,127 eligible 06:00–12:00 pickup events across
210 areas of interest. The calendar year is omitted by the source.
Use completed counts per area and day as the pickup-volume inputs,
and apply the same six-route reconstruction and common dispatch rule
as for the station replay. The first split trains on 92 days and
holds out 61 days in August–September. The second trains on 153 days
and holds out 31 days in October. Training median route-day loads are
13 and 14.5 packages, and median pairwise cross-route correlations
are 0.785 and 0.689. [LaDe paper](https://arxiv.org/abs/2306.10675) · [Dataset and license](https://huggingface.co/datasets/Cainiao-AI/LaDe)

| Held-out period | Capacity in packages | Fee 0 | Fee 5 | Fee 10 | Fee 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| August–September | 11 | 0.54 / 0.09 | −0.03 / −0.48 | 0.03 / −0.26 | 0.00 / 0.00 |
| August–September | 13 | 5.63 / 6.41 | 5.50 / 6.17 | 4.78 / 5.16 | 6.87 / 4.34 |
| August–September | 15 | 1.75 / 0.96 | 1.66 / −1.83 | 1.38 / −1.54 | 0.00 / 0.00 |
| October | 12 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| October | 14 | 1.11 / 1.86 | 1.11 / 1.65 | 1.66 / 1.66 | 0.00 / 0.00 |
| October | 17 | 7.08 / 7.08 | 6.23 / 6.23 | 3.82 / 3.82 | 1.45 / 1.45 |

As in the station replay, cells are independent / aligned savings
against prior-mean planning, averaged over one and two standby
vehicles on paired days. With median-load capacity and fee 5, the
aligned planner saves 6.17 in August–September and 1.65 in October.
The gain is positive in seven of eight and two of four complete
seven-day groups, respectively. In August–September the aligned
policy can lose value at capacities 11 and 15, and it is worse than
the independent planner in several settings. Retaining day alignment
therefore has no uniform empirical advantage.

The pickup timestamps and counts are measured. Route assignments,
the depot, early information availability, parcel sizes, vehicle
capacity, and standby and emergency costs are modeled. Completed
pickup records can omit unserved demand. The replay does not establish
what the carrier knew before departure or how the counterfactual
policy would perform under its actual constraints and costs.

## Reproduce

Run from the repository root with the shared engine dependencies
installed. The replay downloads the provider's archives to the
specified cache. The repository contains aggregate results and code.

```bash
python3 papers/informative_pickup_routing/run_demand_sensitivity.py
python3 papers/informative_pickup_routing/run_bikeshare_replay.py --cache /tmp/ipr-citibike-2025
python3 papers/informative_pickup_routing/run_lade_replay.py --csv /tmp/ipr-lade-jilin.csv
python3 papers/informative_pickup_routing/run_fee_frontier.py
```
