# Extension plan after the OR Spectrum desk rejection (2026-12-18)

Decision letter: `reviews/orsp_decision_2026-12-18.md`. The paper is open. This plan turns
the one-shot first-visit model into a sequential one and answers the three objections
directly. Nothing below is run yet; every gate is decided before its outcome is seen.

## 1. Objections and the answer to each

| # | Editor's objection | Answer in the extended paper |
|---|---|---|
| O1 | Only the first visit is chosen; no sequence, no re-routing, no recourse | Sequential model: at every decision epoch each courier picks its next stop, and the dispatcher may send help or order a return to unload. The first-visit model becomes the one-step look-ahead inside the policy (§3) |
| O2 | Idle standby vehicles may be unrealistic | Help comes from **neighbouring couriers** of the same region who have slack (positions and pending tasks are in LaDe), and from **on-demand / occasional drivers** (Archetti et al. 2016, already cited). Dedicated standbys stay only as a sensitivity case |
| O3 | Goodson's dynamic routing with stochastic demand ignored; no decision comparison; no information-collection literature | New related-work section (§6) and **head-to-head baselines**: restocking-based rollout (Goodson et al.), a-priori route with recourse, BATON-style optimal-stopping recourse, certainty-equivalent rollout (§4) |

The question the editor liked ("which stop first?", "current cost or information gain?")
becomes the organising question, asked at every epoch rather than once.

## 2. Model (sequential)

- Region-morning, couriers I, open pickups per courier, discrete epochs (each completed stop
  is an epoch for its courier; dispatch decisions at a fixed grid, e.g. every 10 min).
- **Information channel:** stops in the same area (AOI) share an area-day factor; visiting a
  stop reveals its volume and updates the posterior of the area's other stops (this is the
  existing booking-count construct, now updated stop by stop instead of once).
- **Actions:** courier: next stop; dispatcher: (a) transfer the rest of a route (or a
  suffix) to a helper courier with slack, (b) call an on-demand driver at a fee,
  (c) order a preemptive return to unload (classical VRPSD recourse).
- **Cost:** travel + overtime/late penalties + help fees; overflow forces a detour to unload.
- State, transitions and the MDP are written once; the current two-stage model is the
  special case "one epoch, help only by dedicated standbys".

## 3. Method

- **Policy (ours): information-aware rollout.** At each epoch, candidate next stops are
  scored by sampled posteriors; the base policy for the rollout is the existing two-stage
  dispatch model applied at the next epoch (matching of helpers to routes). The
  price-envelope bound prunes candidates (reused, now per epoch). The score separates the
  two terms the editor asked about: expected cost now vs value of the information the stop
  reveals for later help decisions.
- **Theory to add (target, not promised):**
  - T1. The sequential problem contains the two-stage one: NP-hardness carries over.
  - T2. The rollout is sequentially consistent, so it improves on its base policy
    (Goodson, Thomas & Ohlmann 2017 framework) — verify conditions.
  - T3. **When is the first stop enough?** Helper reachability shrinks over the morning;
    bound the value of the k-th observation by the matching value on edges still
    reachable at that epoch. A computable certificate that later information cannot pay
    gives a per-cell answer and links the old paper's result to the new model.

## 4. Baselines (decision-level comparison, same data, same costs)

1. Recorded order (what the courier did in LaDe).
2. A-priori route (earliest due time) + reactive recourse (help/return only at overflow).
3. Restocking-based rollout (Goodson et al. 2016-type: fixed sequence, optimal preemptive
   returns, rollout over sequences).
4. BATON-style recourse (published, C&OR 2027: optimal stopping over continue / handoff /
   restock on a fixed sequence).
5. Certainty-equivalent rollout (same rollout, information value switched off) — the
   ablation that isolates the information term.
6. Ours; plus first-visit-only (the submitted model) as an ablation.
7. Perfect-information bound; exact DP on small cells (≤ 7 stops per courier, ≤ 3 couriers).

## 5. Gates (go/no-go, decided before outcomes)

- **G1 realism:** share of snapshot cells with at least one neighbouring courier that has
  slack and can reach a handoff before its deadline. If below 20 %, on-demand drivers
  become the primary help and neighbour couriers a secondary case.
- **G2 does sequence matter:** on small cells, exact DP optimum vs best first-visit-only
  policy. If the gap is negligible (below 5 % of the perfect-information gap on pooled
  cells), the paper's answer is "the first stop is (almost) all that matters", supported
  by T3 — still a full answer to O1, but a different paper; decide with the author.
- **G3 benchmark:** ours vs the best of baselines 2–5 on realised cost, day-cluster
  bootstrap (10,000 resamples, seed 0), Holm across cities. Primary contrast fixed now:
  ours − restocking rollout, headline city set, H = 20.
- **G4 compute:** one decision epoch under 2 s median.

## 6. Literature to add (each verified before citing; unverified ones go to VERIFY_CITATIONS.md)

- **Verified 2026-12-18** (Crossref; `ext_refs_verified.bib`, `ext_refs_report.md`):
  Bertsimas (1992); Secomandi (2000, 2001); Novoa & Storer (2009); Goodson, Ohlmann & Thomas
  (2012, EJOR, cyclic-order neighbourhoods — not 2013); Goodson, Ohlmann & Thomas (2013, OR,
  rollout for the multivehicle VRPSD with duration limits — basis of baseline P2); Goodson,
  Thomas & Ohlmann (2016, TS, restocking-based rollout; 2017, EJOR, rollout framework);
  Powell & Ryzhov (2012); Frazier, Powell & Dayanik (2008); Ryzhov & Powell (2011, OR,
  information collection on a graph); Gupta, Nagarajan & Singla (SODA 2016, SODA 2017; no
  journal version); Gupta, Krishnaswamy, Nagarajan & Ravi (2015, MOR); Dayarian &
  Savelsbergh (2020, POM). Already cited: Ulmer et al. (2019, 2020), Soeffker et al.
  (2022), Yang, Mathur & Ballou (2000, preemptive restocking), Archetti et al. (2016).
- Gap found: no verified paper on choosing a route order to learn demand for later
  recourse (information collection inside vehicle routing beyond Ryzhov & Powell's graph
  model). Search again in P4 before claiming novelty.
- Help sources: occasional drivers (Archetti et al. 2016, cited), crowdsourced delivery,
  transfers between couriers.

## 7. Separation from TEMPO (open)

TEMPO pools evidence passively across a fleet to choose BATON recourse. This paper chooses
**where to go in order to learn** (active information acquisition through the route
order). No shared code, results or text; BATON is cited as a published baseline only.

## 8. Phases and roles

| Phase | Content | Who | Rough length |
|---|---|---|---|
| P0 | Verify literature (§6); fix the MDP and costs in a spec (`SEQ_MODEL.md`) | Opus | 2–3 days |
| P1 | G1 from existing snapshot machinery; exact DP on small cells → G2 | Haiku modules + tests, Sonnet review | 1 week |
| P2 | Simulator, baselines 1–5, our rollout | Haiku + tests, Sonnet review | 1.5–2 weeks |
| P3 | Replays on 5 cities, statistics, G3/G4 | background runs | 1 week |
| P4 | Theory T2/T3, rewrite (new sections: sequential model, baselines, literature) | Opus write, Sonnet review | 1–2 weeks |

Total roughly 5–7 weeks. The OR Spectrum special-issue deadline (2026-12-31) is out of
reach; target venue chosen after G2/G3 (candidates: Transportation Science, EJOR,
Computers & OR), no APC.
