# Informative Pickup Routing

- **Title** — *Selecting the first pickup in last-mile parcel collection with standby vehicles* (working title: Informative Pickup Routing)
- **State** — **DESK-REJECTED at OR Spectrum** (SI *Data-Driven Optimization*), recorded 2026-12-18 (GMT+7); not sent to review. Editor: decision restricted to the first visit is too narrow (no sequence, re-routing or recourse), idle standby vehicles may be unrealistic, Goodson's dynamic routing with stochastic demand and dynamic information-collection literature missing, no comparison with such policies. Letter: `reviews/orsp_decision_2026-12-18.md`. **OPEN**; author chose to extend the paper (plan: [EXTENSION_PLAN.md](EXTENSION_PLAN.md)).
- **Previous state** — under review at OR Spectrum, submitted 2026-12-13 (GMT+7), frozen.
- **Venue** — OR Spectrum (Springer, hybrid; not Open Choice), special issue *Data-Driven Optimization*, deadline 2026-12-31 (chosen 2026-12-07; plan in [SUBMISSION_PLAN_ORSP.md](SUBMISSION_PLAN_ORSP.md)). Editor requested at submission: Freight Transport and Mobility. Classifications: Routing and scheduling; Stochastic processes and stochastic programming; Logistics; Combinatorial optimization.
- **Identification result** — A synthetic construction shows that identical marginal
  distributions through order three can conceal which early visits are useful
  before a standby dispatch. The pilot computes exact minimax values and
  simulates identification from synchronized pickup records.
- **Policy optimizer** — The two-visit problem is solved from overload-labeled
  pickup records with a dispatch deadline and travel costs. The implementation
  matches exhaustive enumeration on small instances and learns the optimal
  adaptive policy in a synthetic regional example. An independent holdout can
  certify improvement over an immediate dispatch decision.
- **Fleet formulation** — The [mathematical model](FLEET_MODEL.md) covers
  arbitrary operating and standby fleets. The dispatch stage is a matching
  problem. With independent route signals, singleton information can have
  zero value while joint information has value linear in the number of standby
  vehicles.
- **Fleet batch algorithm** — The [batch model and implementation](FLEET_BATCHES.md)
  select observations with additive costs at a fixed service state. Exact
  batch evaluation and bounds on the optimal batch were checked on 36 small
  synthetic fleets. The algorithm also ran on a synthetic fleet with 256 routes.
- **Benchmark** — [Comparisons](BENCHMARK.md) cover 132 small synthetic and
  route-derived cases, including the published one-standby committing
  policy. Two-flip local search matched the batch optimum on all cases.
  Matching also attained the exact batch optimum on the separate symmetric
  construction with 256 routes.
- **Feasible early visits** — The [route-menu solver](ROUTE_MENUS.md)
  certifies choices across routes using an advance-information bound.
  It improves on two-flip in a complementary synthetic fleet and closes
  the gaps on 96 route-derived problems. Held-out gains beyond the
  prior-mean plan depend on pickup volume and the cost of activating
  standby vehicles.
- **Fee sensitivity** — The [continuous fee analysis](FEE_FRONTIER.md)
  proves that the value of reordering can peak at an interior fee and
  finds the profitable intervals of the fitted route-menu problems.
  In the elevated City scenario, the held-out gain over prior-mean
  planning peaks at 2.552 among the five evaluated fees.
- **Robustness and prior work** — The [evidence review](EVIDENCE.md)
  identifies the established ingredients and records a sharper
  fee-shape result. Demand sensitivity and chronological replays of
  recorded parcel pickups and bike returns find gains and losses
  across capacity, fee, and seasonal settings.
- **Reachable standby dispatch** — The [reachability study](REACHABLE_DISPATCH.md)
  shows that an early visit can pay through its joint effect on the signal
  and feasible standby assignments. It adds an exact corridor valuation,
  an extension of the quantile bound, and a reachability screen on four
  saved City plans. The closest identified VRP comparator is the fixed
  backup-route model of Erera, Savelsbergh, and Uyar.
- **Matched road benchmark** — [Results](ROAD_DISPATCH_BENCHMARK.md)
  compare fixed backups, prior-mean reordering, and informative
  reordering across 144 simulated cases on saved road networks.
  Benefits from newly reachable standby vehicles occur on one of four
  plans. Their interaction with information changes sign with demand.
- **Search benchmark** — The [general-network branch-and-bound](DISPATCH_BOUNDS.md)
  compares quantile refinement with support and pooled-capacity bounds.
  At a half-second budget it closes seven of eight road-derived cases,
  compared with five for the baseline. The two added certificates
  share the same Ho Chi Minh City 400-customer network. Refinement
  can use more wall time on dense synthetic cases.
- **Open questions** — Confirm publication novelty, check whether the
  interaction recurs under additional layouts and larger standby pools,
  and calibrate standby response times and costs.

See [the research note](README.md) for the model, proof, and reproduction
command.

## Submission log (OR Spectrum, special issue Data-Driven Optimization)

- **2026-12-07 (GMT+7), phase 1** — Submission version built in
  [submission_orsp/](submission_orsp/README.md): reframed manuscript `ipr_orsp.tex`
  (Springer Nature `sn-jnl` class, numbered references), Online Resource
  `ESM_1.tex`, title page, statements and declarations. The working manuscript
  `informative_pickup_routing.tex` is unchanged and remains the record. Citations
  checked in [VERIFY_CITATIONS.md](VERIFY_CITATIONS.md). Open: the TODO-PHASE2 items
  listed in the submission README, the LLM-use statement and the repository URL
  (author decisions).
- **2026-12-11 to 2026-12-13, rounds R7–R10** — internal reviews rounds 7–10 (`reviews/`), results in
  `R7_RESULTS.md`, `R8_RESULTS.md`, `manuscript_results/r9`, `manuscript_results/r10`; new title, six sections,
  method-first abstract, eight main-text figures (incl. OpenStreetMap maps of real cells and regions, LaDe GCJ-02
  converted to WGS-84 for display), LLM-use statement, BATON (C&OR 197, 107752) cited for the reused city instances.
- **2026-12-13 (GMT+7), submitted** — uploaded to Editorial Manager (`editorialmanager.com/orsp`) under the special
  issue: `ipr_orsp.pdf` (37 pp), `ESM_1.pdf` (60 pp), `cover_letter.pdf`, `title_page.pdf`; submitted version is
  commit `b67dbc44`. Status: under review.
- **2026-12-14, Code availability placeholder** — the submitted `ipr_orsp.pdf` still read "available at
  [repository URL]". Corrected in `submission_orsp/ipr_orsp.tex` (public repository
  `https://github.com/vinhqdang/stochastic_vrp`, directory `papers/informative_pickup_routing`); nothing else
  changed (word-level diff of the PDFs). Corrected PDF to be sent to the editorial office as a replacement file.
- **2026-12-18 (GMT+7), desk-rejected** — OR Spectrum, editor-in-chief Marie Schmidt, without review (problem too narrow: first visit only; standby realism; Goodson / dynamic information-collection literature missing). Letter in `reviews/orsp_decision_2026-12-18.md`. Paper open again.
