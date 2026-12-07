# PICKCAST — project specification (planning, 2026-12-07)

## 1. The practical problem

A parcel courier leaves the station in the morning with the day's deliveries on board (known
addresses, known counts). During the tour the same vehicle collects parcels from senders. Pickup
volumes per area and time slot are uncertain when the tour is planned. The vehicle (in China
usually an electric tricycle) has a hard capacity. Deliveries free space and pickups use it, so the
load along the tour moves both ways and its **peak** decides whether the tour is feasible. If the
vehicle fills up, the courier returns to the station or a second vehicle takes the remaining
pickups (the recourse cost).

The morning decision: the visiting order of delivery areas and pickup areas, and how much space to
keep free for pickups. The data question: **how should the history of pickup records, together with
what is known that morning (weekday, area type, recent volumes, booked time windows), enter this
decision?**

This is a VRP with simultaneous pickup and delivery and stochastic pickups (SVRPSPD), the model of
BATON. Here the distribution of the pickups is learned from recorded operations and conditioned on
context. BATON was accepted at C&OR and can be cited as in press.

## 2. Contribution (target)

1. A **contextual, peak-load-aware planning model** for courier tours. The pickup distribution is a
   reweighting of historical days, using weights from nearest neighbours or forest leaves (Bertsimas &
   Kallus 2020). Those weights enter the chance and CVaR capacity gate on the *peak* of the two-way
   load, so the plan depends on the conditional joint law of pickups along the tour, not just on
   their means.
2. A **structural result** (to prove) on when conditioning can change the tour and when only a
   buffer is needed:
   - With one pickup slot at the end of the tour, the conditional quantile of total pickups is
     sufficient.
   - With pickups spread along the tour, the peak is a maximum over prefixes. The decision then
     depends on the conditional dependence between areas, which point forecasts and marginal
     quantile forecasts lose.
   - Target: a bound on the cost gap between the "quantile buffer" policy and the contextual
     peak-gate policy, in terms of how the conditional correlation between areas changes with
     context.
3. A **chronological replay on recorded operations (LaDe)** in several cities. It compares:
   - (a) the deterministic plan from point forecasts (predict, then optimise);
   - (b) unconditional SAA over history;
   - (c) the contextual weighted SAA peak gate (ours);
   - (d) the conditional quantile buffer;
   - (e) the oracle that knows the realised pickups.

   All plans are executed with the same recourse layer: BATON's handoff policy, or a simple
   return-to-station rule as a robustness check.
4. **Insights for practice:** when context pays, measured by city, area type, weekday and
   capacity, and how many days of history are needed.

Not a contribution, because the call excludes it: a new forecasting model. Off-the-shelf learners
(kNN, random forest, gradient boosting quantiles) are used as inputs.

## 3. Data: LaDe (Cainiao), checked 2026-12-07

- **Source:** Hugging Face `Cainiao-AI/LaDe`, pinned at commit
  `be2cec02775cafc8d52230303f32134382bcc50b`.
  - Five cities: Shanghai, Hangzhou, Chongqing, Jilin, Yantai.
  - Separate files for pickups (`pickup/pickup_*.csv`, 44–336 MB each) and deliveries
    (`delivery/delivery_*.csv`, 5–287 MB).
  - Also a road network (`road-network/roads.csv`) and courier trajectories.
- **Pickup fields:**
  - identifiers and location: `order_id`, `region_id`, `courier_id`, `aoi_id`, `aoi_type`,
    `lng`, `lat`, `ds`;
  - times: `accept_time`, `time_window_start`, `time_window_end`, `pickup_time`, GPS times.
- **Delivery fields:** the same identifiers and location, plus `accept_time` and `delivery_time`.
  The calendar year is omitted, so `ds` is in MMDD form; avoid weekday arithmetic on a guessed
  year.
- **Jilin:**
  - 31,415 deliveries (57 couriers) and 261,801 pickups (665 couriers), 163–184 days.
  - Only **34 courier-days** appear in both files, from 4 couriers. Too thin for courier-level
    tours.
- **Yantai:**
  - 206,431 deliveries (205 couriers, 17 regions, 8,163 AOIs) and 1,146,781 pickups (2,593
    couriers, 30 regions, 6,024 AOIs), 184 days.
  - **607 courier-days** appear in both files, from 37 couriers. Per courier-day: median 16
    deliveries and 14 pickups, 75th percentiles 32 and 24.
- **Reading:** the two files were sampled separately, so real joint courier-days exist but are few.
  The main design therefore builds tours at the **region-day** level:
  - deliveries: the recorded AOI delivery counts of that region-day (known in the morning);
  - pickups: the recorded AOI pickup counts (uncertain at planning time, realised in the replay);
  - capacity: in parcels, set from courier-day percentiles;
  - travel: AOI centroids with road distances from `roads.csv`, or haversine with a detour
    factor.

  The 607 real joint courier-days serve as a **validation slice**: do the results hold on tours
  that really happened?
- **Other real data already in the repo:** Amazon LMC (deliveries only, with package volumes) can
  calibrate capacity in volume units if needed. Divvy is **not** used (it is TEMPO's data).

## 4. Method sketch

- **Context** x_d for day d and region r:
  - weekday class (from the day order, without a calendar year), day index, holiday flag where
    derivable;
  - lagged pickup counts per AOI (1, 7 and 14 days);
  - booked pickups known by the cut-off: records with `accept_time` before the planning time.
    This is the strongest same-day signal and needs a leakage audit.
- **Weights** w_d(x) over training days, from kNN, CART or a random forest (Bertsimas & Kallus),
  plus the uniform weights of SAA and a point forecast (gradient boosting mean) as baselines.
- **Planning:**
  - ALNS over AOI visit orders. Peak-load gate: weighted CVaR_alpha of
    max_k (net load after stop k) <= Q.
  - Recourse cost estimated in the same weighted sample. The objective is travel plus expected
    recourse, using the three-class cost logic of BATON with recalibrated prices.
  - Only the cost model is ported from BATON, not its code paths, which stay frozen.
- **Execution:** replay the realised pickups of the held-out day. The recourse rule is a return to
  the station when full, or BATON's continuation rule fitted on the weighted sample.
- **Evaluation:**
  - rolling-origin chronological splits (train on days 1..t, test on day t+1, refit weekly);
  - realised cost, overflow frequency and travel;
  - paired differences by instance (region-day) with a cluster bootstrap by region;
  - Holm correction over the planned comparisons.

## 5. Go/no-go tests (before any writing)

| Test | Pass condition | If it fails |
|---|---|---|
| **G1 data** | ≥ 3 cities with ≥ 10 regions, each with ≥ 120 days having both deliveries and pickups | **FAILED 2026-12-07** (sh 9, hz 9, yt 4, cq 1, jl 0); design amended, see §9 |
| **G2 predictability** | Contextual weights beat uniform SAA on held-out pinball loss (q = 0.9) of the **courier-day** pickup total by ≥ 5% in ≥ 2 of sh, hz, cq (protocol in §9) | Context carries no signal: the paper becomes "SAA is enough", which is weak for this call → stop or pivot |
| **G3 decision value** | Contextual peak gate cuts realised cost against the best of (a), (b) and (d) by ≥ 1%, CI95 excluding 0, in ≥ 2 cities | If only (d) ≈ (c), the structural result explains it; publishable only with the theory, so decide on 18 December |
| **G4 leakage** | No feature uses a record whose `accept_time` is after the planning cut-off | Must pass; no exceptions |

## 6. Separation from other papers

- **TEMPO** (TR Part B, under review): online e-process monitoring with day factors pooled across
  the fleet, plus a Divvy replay. PICKCAST does offline contextual planning, uses no e-values, no
  Divvy and no TEMPO code.
- **TRANSVRP** (CAIE, under review): learned recourse from a rich state on synthetic instances.
  PICKCAST does not learn the recourse policy; its contribution is in the planning stage, on real
  data.
- **RARECERT** (Queueing Systems): rare-event certification; no overlap.
- **Informative pickup routing** (open, not submitted):
  - It uses LaDe-P Jilin (region 109) for standby-dispatch replays.
  - To stay distinct, PICKCAST builds its main results on Yantai, Shanghai and Hangzhou, uses no
    Jilin region 109 data, and does not study early visits or standby information.
  - If both papers go to OR Spectrum, they must not cite each other's unpublished results as
    independent evidence. The author decides which one targets this special issue.
- **BATON** (accepted): cited as in press; its cost model may be reimplemented in `code/` with a
  provenance note.

## 7. Timeline to 31 December (GMT+7)

| Dates | Work |
|---|---|
| 7–9 Dec | Spec frozen. Data loader with SHA-256 pins. Region-day instance builder. G1 and G4 |
| 10–13 Dec | Context features and weights. G2. Peak-gate ALNS port and tests |
| 14–18 Dec | Replay harness, all arms. G3 (**decision point 18 Dec**). Structural result written out |
| 19–24 Dec | Manuscript (Springer `svjour3` / sn-jnl template), figures, tables from scripts only |
| 25–28 Dec | Independent review pass, fixes, citation verification |
| 29–30 Dec | Package and submit (one day of slack before the deadline) |

Optional: one email to the guest editors on fit (Ulmer: dynamic and anticipatory routing), with a
three-sentence summary, once G2 passes.

## 8. Risks

- **Real-data realism.** Region-day tours are constructed, not recorded tours. Mitigation: the
  validation slice of real courier-days, and saying so plainly.
- **Literature crowding.** Contextual stochastic optimisation and data-driven VRP are active
  fields. Mitigation: the peak-load structure (two-way load) is the angle. A focused literature
  search for "contextual" or "feature-based" routing with pickup and delivery is needed before
  12 December.
- **Time.** 24 days. Cut the scope first in this order: drop Shanghai, drop the BATON recourse
  arm, keep the return-to-station rule.

## 9. Amendment 1 (2026-12-07, after G1): courier-day design

**Disclosure.** G1 failed at the bar fixed before the data were examined
(`code/results/g1/g1_summary.md`). The pickup and delivery files of LaDe were sampled from mostly
different regions: only 23 regions in four cities appear in both, but each such region covers
148–184 days. The real courier-day overlap is much larger than the planning estimate taken from
Yantai alone. The design below was chosen **after** seeing these counts; the paper says so.

**Main experiment: recorded courier-days.**
- **Instances:** cities sh, hz and cq. Each instance is a courier-day present in both files:
  2,826 in sh, 2,971 in hz and 2,107 in cq, from 634 couriers.
- **Deliveries:** the courier's delivery records of that day, aggregated by AOI. They are known in
  the morning.
- **Pickups:** the courier's pickup records of that day, aggregated by AOI. They are realised in
  the replay.
- **Tours:** these are tours that actually took place. Only the visiting order and the capacity
  are modelled.

**Robustness experiment.** The 23 region series (sh 9, hz 9, yt 4, cq 1), about 3,900
region-days, use the region-day builder that already exists.

**Jilin** is dropped (0 usable regions, 34 courier-days). It is also the city used by *informative
pickup routing*, so dropping it strengthens the separation in §6.

**G2 protocol (fixed before running).**
- **Target:** a courier's pickup total on day d. Report per-AOI counts descriptively.
- **Arms:**
  - (i) uniform SAA over the courier's own past days;
  - (ii) uniform SAA pooled over all couriers of the city;
  - (iii) kNN weights;
  - (iv) random-forest leaf weights (Bertsimas & Kallus);
  - (v) a gradient-boosting point forecast plus empirical residual quantile.
- **Context**, all built through the leakage guard with cutoff 08:00 on day d:
  - the courier's booked-before-cutoff pickups on d;
  - lagged totals at 1 and 7 days and a 14-day mean;
  - the weekday class (day index mod 7);
  - the courier's AOI-type mix;
  - the delivery count of day d (known in the morning).
- **Split:** rolling origin. The first 60% of a city's day indices are training; the rest are test,
  with weekly refit.
- **Couriers:** only those with ≥ 20 training days enter the test. The count of couriers excluded
  is reported.
- **Metric:** mean pinball loss at q = 0.9 and q = 0.5. CI95 by a cluster bootstrap over couriers.
- **Pass:** the best contextual arm, (iii) or (iv), improves on the better of (i) and (ii) by at
  least 5% at q = 0.9, with CI95 excluding 0, in at least 2 of the 3 cities. The best arm is chosen
  on the first half of the test days and judged on the second half.
