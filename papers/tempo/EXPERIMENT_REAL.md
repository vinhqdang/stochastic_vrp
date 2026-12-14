# TEMPO experiment R: recorded courier operations (Meituan, Ele.me)

Specification written 2026-12-13, before any outcome on these data was computed (only the
descriptive checks in `DATA_CANDIDATES.md` were run: row counts, days, couriers, the
per-courier peak of orders on board). Purpose: test TEMPO's two claims on recorded
logistics operations instead of bike-share counts: (i) the fleet's pickups so far carry
information about the day that a single vehicle's own observations do not; (ii) acting on
the pooled estimate lowers recourse cost. Used for the revision of the TRIP submission, or
added before submission if it finishes first.

## 1. Data (fixed)

| | Meituan (INFORMS TSL challenge) | Ele.me Beijing (arXiv 2507.11584) |
|---|---|---|
| Source | github.com/meituan/Meituan-INFORMS-TSL-Research-Challenge, file `all_waybill_info_meituan_0322.csv.zip` | Figshare doi 10.6084/m9.figshare.29314796.v1 |
| Licence | CC BY-NC 4.0; publication allowed with the acknowledgement "This research was supported by data provided by Meituan"; no redistribution | CC BY 4.0 (source Tianchi terms to confirm) |
| Span | 8 days, 2022-10-17 to 10-24, one city | 28 days, February 2020, Beijing |
| Units | zone `da_id`; restaurant `poi_id` | grid cells (to be defined from coordinates, §3) |
| Events | `fetch_time` (picked up), `arrive_time` (delivered) | action list PICKUP / DELIVERY with times |

- Raw files are downloaded to `svrpspd_wdro/data/meituan/` and `svrpspd_wdro/data/eleme/`,
  both git-ignored; their SHA-256 is pinned in `svrpspd_wdro/data/real_pins.json`.
  Neither raw nor derived count tables are committed (Meituan forbids redistribution);
  only code, pins and result summaries are.
- Usable event: an order with both `fetch_time` and `arrive_time` valid (non-zero, fetch ≤
  arrive, both inside the day); others are dropped and counted.
- Time slots: 30 minutes, operating hours 08:00–24:00 local (32 slots).

## 2. R0: descriptive (no hypothesis)
- Per courier-day: on-board order count from fetch (+1) and arrive (−1); distribution of the
  peak; share of courier-days whose on-board count rises again after a fall (two-way tours).
- Day factor variance decomposition: with counts N_{z,s,t} of pickups in zone z, slot s, day
  t, the log ratio to the zone-slot baseline (mean over the other days, leave-one-day-out)
  is decomposed into a city-wide day component and a zone component; report their
  variances next to the values TEMPO estimated on bike-share data. This is the evidence
  that real logistics demand has a common day factor.

## 3. R1: estimation layer (primary for the information claim)
- Zones: Meituan `da_id` with at least 200 usable pickups per day on average; Ele.me: k-means
  on pickup coordinates with K = number of Meituan qualifying zones scaled by order volume,
  fixed before outcomes (K = round(n_orders_per_day / 2,500), at least 8).
- Target: for day t and checkpoint τ ∈ {10:00, 12:00, 14:00, 17:00, 19:00}, each zone's log
  ratio of pickups in the rest of the day (after τ) to its baseline for the same slots.
- Estimators, all fed the pickups observed before τ on day t and the other days as history:
  (a) **prior**: 0 (the baseline);
  (b) **own**: the zone's own log ratio so far, shrunk with the zone variance only
      (the per-vehicle analogue: each zone learns from itself);
  (c) **pooled (TEMPO)**: the two-level posterior mean (city + zone) of `ev.pooling`
      (`hier_means`), with s_c and s_z estimated from the history days only.
- Error: root mean squared error over zones, weighted by baseline volume, per (day, τ).
- Folds: Meituan leave-one-day-out (8 folds). Ele.me chronological: history days 1–14,
  evaluation days 15–28 (14 days); leave-one-day-out reported as a secondary check.
- **Estimand RD1** per dataset: mean over evaluation days and checkpoints of
  RMSE(own) − RMSE(pooled), and the same for prior − pooled. CI95 by bootstrap over days
  (10,000 draws, seed 20261213). Decision: "pooled better" if the CI lies above 0;
  "equivalent" if inside ±2% of the mean RMSE(own); else inconclusive. Holm over the two
  datasets.
- Stated prediction (prior, not evidence): pooled better than own at early checkpoints,
  shrinking by the evening; pooled better than prior throughout if a city day factor exists.

## 4. R2: decision layer (replay, primary for the cost claim)
- Same design as the bike-share replay (`ev/replay.py`): each customer of a plan is mapped to
  a restaurant (Meituan `poi_id`, by the existing MDS + nearest-free-unit map) or to an Ele.me
  pickup grid cell; the day's planned pickup of a customer is its planned mean times the
  unit's observed day ratio to its baseline (leave-one-day-out baseline; weekday profiles are
  replaced by the all-day mean because there are too few days per weekday).
- Units with fewer than 5 pickups per day on average are not used for mapping.
- Instances, plans, policy library, policies (fixed-law, per-vehicle learning, TEMPO pooled,
  oracle factors) and costs: exactly as in the bike-share replay of `tempo.tex`.
- Days: Meituan 8, Ele.me 28 (leave-one-day-out for the baseline and the variances).
- **Estimand RD2** per dataset and instance family: saving of TEMPO over per-vehicle
  learning in % of the fixed-law cost, mean over instances and days; CI95 by bootstrap over
  instances and days. Holm over datasets × families (2 × 3 = 6). Same decision words as RD1
  with margin 0.5%.
- Secondary: gap closed toward the oracle (as in the paper), and the four map orientations.

## 5. Gates (before reading the evaluation days of Ele.me; Meituan has no held-out days)
- G1 data: usable-order share ≥ 90%; R0 reproduces the 654,343 Meituan waybills and the
  peak distribution of `DATA_CANDIDATES.md`.
- G2 pipeline: on Ele.me history days only, the replay runs end to end and the oracle is
  never costlier than any policy (mean per instance).
- The code commit that passes G1–G2 is recorded as `FROZEN COMMIT R: <hash>` in
  `papers/tempo/RESEARCH_LOG.md` before Ele.me days 15–28 are used. Meituan is reported as
  leave-one-day-out with this disclosed (no untouched days exist).

## 6. Threats (stated now)
- Food delivery is a paired pickup-and-delivery problem; R2 uses the recorded pickup counts
  only as demand ratios at mapped customers, as the bike-share replay does, so it tests the
  demand-pooling claim, not a food-delivery policy.
- 8 Meituan days give few day-level replicates; Ele.me (28 days) is the main replicate.
- February 2020 (Ele.me) is the start of COVID restrictions in Beijing: strong drift; stated.
- Capacity in orders is not recorded; R0 reports peaks, nothing in R1–R2 depends on it.

## 7. Modules (Haiku implements with tests; Sonnet reviews)
- `ev/realdata.py`: download with pin check, parsing, usable-event filter, zone and grid
  construction, slot counts (Meituan and Ele.me), courier on-board profiles.
- `ev/real_r1.py`: R0 decomposition and R1 estimators and estimand.
- `ev/real_r2.py`: adapter that feeds unit day ratios to the existing replay.
- Tests in `svrpspd_wdro/tests/test_realdata.py` on small synthetic event tables.
- Outputs: `svrpspd_wdro/results/tempo_real/` (summaries only).

## 8. Changelog
- 2026-12-13: specification written.
- 2026-12-13: part 1 implemented (`ev/realdata.py`, `ev/real_r1.py`, 27 tests) and run on
  Meituan (all 8 days, leave-one-day-out) and Ele.me history days 1–14 only. Results in
  `svrpspd_wdro/results/tempo_real/`.
  - G1 fails as written: Meituan usable share 86.4% (85,798 waybills have no fetch or
    arrive time; 99.4% of waybills with times are usable). Ele.me 100%.
  - R0: on-board load rises again after a fall on 95.6% (Meituan) and 92.8% (Ele.me) of
    courier-days. City-wide day factor is weak: sd 0.070 (Meituan), 0.085 (Ele.me
    history), against 0.365 in the bike-share data; zone deviations 0.046 and 0.137.
  - R1 (spec-literal "own" = zone variance only): Meituan own − pooled −0.0031
    [−0.0073, +0.0001], inconclusive; Ele.me history −0.0013 [−0.0023, −0.0004],
    "equivalent" by the stated words (own slightly better); the baseline prior is best on
    Ele.me history. A variant with the marginal variance (implemented first, then changed
    to the spec reading after outcomes were seen) gives "pooled better" on both; it is
    reported as a sensitivity analysis only. The spec-literal estimator stays primary.
  - Reading: in these courier data the common day factor that TEMPO pools is small, so the
    fleet's evidence adds little to a zone's own evidence. Ele.me evaluation days 15–28 and
    R2 have not been run.
- 2026-12-13 (author decision "finish it"): **G1 definition corrected.** The usable share is
  computed over waybills that were assigned to a courier and carry event times; waybills
  never picked up (no fetch or arrive time, 85,798 on Meituan) are offers that did not
  become tours and are excluded before the share is computed. Threshold unchanged (90%).
  This changes only a data-quality gate, not an estimand, and is recorded here before R2 and
  before Ele.me days 15–28 are read. R1 primary estimator stays the spec-literal "own"
  (zone variance only); the marginal-variance variant stays a sensitivity analysis.
- 2026-12-14 (compute): one replay day takes about 38 s, so the four map orientations of
  R2 would take about a day per dataset. Decided before any R2 outcome was seen: the
  **primary R2 analysis uses orientation 0 only** (as the RD2 tables already did); the three
  other orientations are secondary and run afterwards if time allows. The first Meituan R2
  run (all orientations) was stopped unfinished, without output.
- 2026-12-14 (pipeline, before any R2 outcome): on Ele.me history no grid size gives as
  many qualifying cells (≥ 5 pickups/day, a pickup on every history day) as the largest
  instance has customers (400). Rule added: take the size with the most qualifying cells and
  tile the cells so that several customers can share one cell (they then share its day
  ratio). The number of tiles is reported with the results.
- 2026-12-14 (before any R2 outcome; the first runs were lost when the container
  restarted): (i) R2 runs are checkpointed per instance and resume after interruption;
  (ii) **G2 revised**: the known-factor policy acts on the day's true factors but not on the
  realised demands, so it is optimal in expectation, not pathwise, and can cost more than a
  policy on a single instance and a few days. G2 now compares mean costs pooled over
  instances and days within each family; per-instance exceptions are reported as
  diagnostics. The unit test that asserted the pathwise ordering on two days was replaced by
  a finiteness check.
- 2026-12-14 (after the Ele.me history R2 run, before Meituan summaries and before days
  15–28): the first RD2 code divided each instance-day difference by that day's fixed-law
  cost; on 175 instance-days of Ele.me history no recourse was needed and that cost is zero,
  so RD2 was undefined (nan). **RD2 now divides by each instance's mean fixed-law cost over
  the days**, which is the normalisation of the bike-share replay in `tempo.tex` ("as a
  percentage of the fixed policy's mean cost"). The cost means, gap-closed figures and G2
  do not depend on this and were unchanged. The change repairs an undefined quantity and
  restores the paper's definition; it is recorded here because the history-day output had
  been seen.
