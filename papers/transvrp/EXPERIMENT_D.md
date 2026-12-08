# EXPERIMENT D — recorded demand: does the rich state pay on real data?

Status: **specification, written 2026-12-08 before any test day of any source was read.**
Sections 1–5 (questions, data, mapping, arms, estimands, decision rules) are fixed now.
Implementation details that do not change an estimand may be fixed in section 9 during
coding; any other change after the dev run is logged in section 11 with its date and reason
before the test stream is opened.

## 0. Why

Experiments A–C use a Gaussian copula with gamma marginals (CV 0.3) and show that the rich
state pays only when the dependence between stops is hidden by the net load (no gain at
ρ = 0, about +0.5% at ρ = 0.3, +0.7% at 0.6). Two desk rejections (TR Part C, Computers &
Industrial Engineering) point at the same weakness: all demand is simulated from the model
the methods are tuned to. Experiment D replays **recorded** daily pickups and deliveries,
trains every method the way an operator would (on paths simulated from a model fitted to
past days), and tests on later recorded days.

A feasibility check on 2026-12-08 (scratch, not a result) found that the LaDe parcel data
have weak day-level dependence once the slow trend is removed (mean correlation of AOI
log-ratios 0.10–0.14 within a region), while bike-share data are known to carry strong
common weather shocks. The design uses both, so the two sources bracket the dependence
range and test the paper's dose–response claim on data the method was not tuned to.

## 1. Questions

- **QD1 (rich-state gain on recorded data).** Is Boost-F3 cheaper than BATON on recorded
  test days, per source?
- **QD2 (independence assumption on recorded data).** Is BATON cheaper than THR (the
  published DP that assumes independent stops), per source?
- **QD3 (dose–response, descriptive).** Do the sources order by measured dependence as
  experiment C predicts (larger QD1 gain where the fitted dependence is larger)?

## 2. Data sources (fixed)

Four sources. For each: unit-day count matrices for pickups and deliveries, unit
coordinates, the usable day list and its chronological split.

### 2.1 LaDe (Cainiao), cities hz, cq, sh

- Hugging Face `Cainiao-AI/LaDe`, commit `be2cec02775cafc8d52230303f32134382bcc50b`, files
  `pickup/pickup_<city>.csv` and `delivery/delivery_<city>.csv`, SHA-256 pins as in
  `papers/pickcast/code/data_pins.json` (copied into `code/data_pins_lade.json`). Raw files
  are cached, never committed.
- **Units:** AOIs (`aoi_id`), separately for the pickup file and the delivery file (their
  identifiers are not linked; `papers/pickcast/STATUS.md`). Unit coordinates: median
  (`lng`, `lat`) of the unit's records.
- **Day count:** records per (unit, `ds`).
- **Usable days:** day t is usable when the city's pickup total and delivery total are each
  at least half of the median daily total over the last 60 days of the file. (This removes
  the ramp-up in sh, whose first days have 0–2 pickups.)
- **Active units:** positive count on at least 80% of usable days and mean count at least 3
  per usable day, separately for pickup and delivery units.
- Jilin and Yantai are not used (Jilin is the city of *informative pickup routing*; Yantai
  has few active units).

### 2.2 Divvy (Chicago bike share)

- Monthly trip files `2024MM-divvy-tripdata.zip`, April–October 2024, from
  `https://divvy-tripdata.s3.amazonaws.com/` (Divvy Data License Agreement), SHA-256
  pinned on first download (`code/data_pins_divvy.json`).
- **Pickups at a station** = trips started there that day; **deliveries** = trips ended
  there that day. The same station serves as both pickup and delivery unit of a stop.
- **Active stations:** at least one start and one end on 90% of days and a mean of at
  least 5 starts and 5 ends per day. Coordinates: median start (lat, lng).
- All 214 days are usable.
- TEMPO uses Divvy starts for a different question (fleet pooling); no TEMPO result or code
  is reused, and the paper states the shared data source.

### 2.3 Split

For each source, the usable days in date order: first **50%** history, next **15%** dev,
last **35%** test (rounding down for history and dev). All routes of a source share the
same days.

## 3. From records to route paths (fixed)

- **Routes:** the 62 eligible routes of experiment A (`code/results/expA/eligibility_dev.csv`),
  with their plans, slack B and prices H, E unchanged.
- **Mappings:** for each (source, route) M = **5** mappings q = 0..4, seed
  `stable_hash(source, inst, route_id, q)`. A mapping draws a centre: one active pickup
  unit, uniformly. The route's m pickup units are the m active pickup units nearest to the
  centre (haversine), assigned to the stops in a seeded random order. Delivery units: LaDe,
  the m active delivery units nearest to the same centre, in a seeded random order; Divvy,
  the stop's own station.
- **Ratios:** for unit u and day t, r_u,t = count_u,t / w_u(dow(t)), where w_u(·) is the
  mean count of u on that weekday over the fit window (§4; originally the history days) (if it is below 0.5, the unit's
  overall history mean, floored at 0.5).
- **Path of day t:** p_j,t = p̄_j · r_{a_j,t} and d_j,t = d̄_j · r_{b_j,t}, with p̄, d̄ the
  instance's planned means (as in A–C), a_j and b_j the stop's units.
- History, dev and test paths are the days of each split, so a route-mapping has about
  0.5·T history paths, 0.15·T dev paths and 0.35·T test paths.

## 4. Training generator and arms (fixed)

- **Fit window** (changed 2026-12-08, §11): the 28 usable days immediately before the
  first day of the evaluated split (dev: the last 28 history days; test: the last 28 days
  before the test split, i.e. dev days and the end of history). Weekday weights (§3) and
  the generator both use these days only.
- **Fitted generator (the operator's model).** For each (source, route, mapping), from its
  fit-window paths only: per-stop mean and coefficient of variation of d and p (method of
  moments; CV clipped to [0.05, 2]); gamma marginals with these moments; a Gaussian copula
  whose 2m × 2m correlation matrix is the Ledoit–Wolf shrinkage estimate of the
  correlation of the normal scores (rank → Φ⁻¹(rank/(n+1))) of the 2m history columns.
  **N = 10⁵** training paths are drawn from it (seed from the mapping seed).
- **Arms**, all fitted on the same training paths:
  - none (never hand off);
  - BATON (`baton_eq` of `expa.baselines`);
  - THR (`expb` registry arm `thr`, default configuration);
  - Boost-F0 and Boost-F3 (`expc.boost_sets.fit_boost_set`, rep 0);
  - oracle (clairvoyant, evaluation only; for the gap closed).
- Feature statistics (RouteStats) come from the training paths, as in A–C.

## 5. Estimands and decision rules (fixed)

- Costs: recourse cost per route-mapping and day, as in A–C.
- **Instance ratio** (as in C §1.5): for instance i, Δ_i^Σ(a vs b) = 100·(Σ C_b − Σ C_a)/Σ C_b,
  summed over its eligible routes, the 5 mappings and the test days; Δ̄^Σ its mean over the
  20 instances. Positive: a cheaper. An instance with Σ C_b < 10⁻³·Σ E0 (over the same sum)
  is excluded and counted.
- **CI95:** bootstrap, 10,000 draws, seed 20261208: resample instances, and resample test
  days in moving blocks of 7 consecutive days shared by all routes.
- **QD1** per source: contrast Boost-F3 vs BATON, margin **δ₁ = 0.25%** (C's δ_Q1).
  QD2 per source: BATON vs THR, margin **δ₂ = 0.7%** (A's δ).
  Each family (QD1 over 4 sources; QD2 over 4 sources) is Holm-adjusted at 5% (the
  bootstrap p-value of the sign, two-sided).
  - **gain**: Holm-adjusted significant and point > 0;
  - **loss**: Holm-adjusted significant and point < 0;
  - **equivalent**: CI95 inside (−δ, +δ);
  - otherwise **inconclusive**.
- **Stated predictions (priors, not evidence):** QD1 gain on Divvy; QD1 equivalent on the
  three LaDe cities; QD2 gain (BATON cheaper) on Divvy; QD2 equivalent or small on LaDe.
- **QD3 (descriptive):** the dependence of a source is summarised by ρ̄, the mean
  off-diagonal entry of the fitted copula correlation over route-mappings (pickup block,
  delivery block, cross block reported separately). The paper plots each source's QD1 point
  and CI against ρ̄ next to experiment C's curve. No test.
- **Secondary (descriptive):** Boost-F0 vs BATON; Boost-F3 vs THR; gap closed toward the
  oracle; breach rate with no recourse; the history-versus-test drift of the city factor.

## 6. Dev run and gates (before the test stream)

On dev days only:
- **G1 pipeline:** every arm produces finite costs on every route-mapping; oracle ≤ every
  arm on every route-mapping (mean over dev days, tolerance 1e-9).
- **G2 generator:** for every source, the fitted generator's mean net load at the last stop
  is within 5% of the history mean (pooled over route-mappings) and the mean fitted ρ is
  reported.
- **G3 sanity:** BATON's dev cost ≤ none's dev cost, pooled per source.
A failed gate is a bug to fix (logged in §11), not a result. After the gates pass, the
code commit is recorded as `FROZEN COMMIT D: <hash>` in `RESEARCH_LOG.md`; the test
stream is read only by that commit.

## 7. Compute

Measured 2026-12-08 on 4 cores: Boost-F3 on the longest route at N = 10⁵ takes about 9 s,
BATON 0.2 s. 4 sources × 62 routes × 5 mappings = 1,240 route-mappings × (2 Boost + THR +
BATON) ≈ 1–2 hours of fitting on 4 workers.

## 8. Threats

- LaDe pickups and deliveries come from unlinked units; their cross-dependence is a
  same-day, same-area relation, not a same-customer one. Stated in the paper.
- A bike station is not a parcel customer (as in TEMPO's replay); the source is a proxy
  for day-level shocks, not for parcel volumes.
- Ratios inherit count noise (LaDe AOI means of 4–7 per day), so marginal CVs exceed 0.3;
  the plans and prices are kept, so breach rates differ from A–C. Reported.
- History is short (about 90 days); the fitted copula is shrunk, which biases the fitted
  dependence toward zero. This is what an operator would face and is part of the test.

## 9. Implementation modules (Haiku implements with tests; Sonnet reviews)

`code/transvrp/expd/`:
- **D1 `sources.py`** — download with pins, build unit-day matrices, usable days, active
  units, coordinates, split; cache under `code/data_cache/` (gitignored). Self-contained:
  no import from `papers/pickcast` or `svrpspd_wdro`.
- **D2 `mapping.py`** — mappings, ratios, history/dev/test `Paths` per (source, route, q).
- **D3 `copula.py`** — fitted generator (moments, normal scores, Ledoit–Wolf, sampler).
- **D4 `run_d.py`** — fit arms per route-mapping on 4 workers; write per-day cost rows for
  `--eval dev|test` (test refused unless the frozen commit equals HEAD and the tree is clean).
- **D5 `analysis_d.py`** — estimands, bootstrap, Holm, decision table, ρ̄, figure data.

## 10. Outputs

`code/results/expD/{dev,test}/rows_<source>.csv.gz`, `analysis_<split>/` tables, and the
paper's new subsection, table and figure (regenerated by `make_tables_d.py`).

## 11. Changelog

- 2026-12-08: specification written (before any data split was read beyond the
  feasibility counts quoted in §0).
- 2026-12-08: D1–D3 implemented (53 tests). Note for the record: as §2.1/§2.2 specify,
  the usable-day and active-unit filters are computed over the whole file, so they read
  test-day counts only through these data-quality masks; no outcome is computed on dev or
  test days. Kept as specified. Readings fixed in code: LaDe weekday = day of year mod 7
  (non-leap calendar); Divvy weekday = true 2024 weekday; Divvy "start and end on 90% of
  days" read as both on the same day; LaDe coordinates = median over usable days.
  Source sizes: hz 184 usable days (92/27/65), cq 182 (91/27/64), sh 144 (72/21/51),
  Divvy 214 (107/32/75); active pickup/delivery units hz 800/636, cq 518/226,
  sh 829/697, Divvy 452 stations.
- 2026-12-08: D4–D5 implemented (25 tests; 78 with D1–D3). Dev run (1,240 jobs, about
  11 h on 4 workers; THR is about 70% of each job). G1 and G2 pass. **G3 fails** on hz and
  sh: BATON's pooled dev cost exceeds none's (hz 168,604 vs 152,673; sh 142,196 vs
  141,609); cq and Divvy pass. Diagnosis: the city's pickup/delivery mix drifts between
  history and dev (e.g. sh daily deliveries rise from about 3,200 to 5,500 while pickups stay
  flat), so the generator fitted on all history predicts breaches that the dev days do not
  have. The test split stays closed. Dev results of this run are kept in
  `code/results/expD/analysis_dev/` as the record of the failed gate.
- 2026-12-08: **design change after the failed G3 (decided on dev only; test unread).**
  The operator now refits on a 28-day window before the evaluated period (§4), which is
  what a planner facing drifting volumes would do. Quick check on dev (none and BATON
  only, mappings q = 0, 1, N = 2·10⁴): pooled BATON/none cost ratio with all history vs
  the 28-day window: hz 1.084 → 0.971, sh 0.955 → 0.856, cq 0.950 → 0.923, Divvy 0.790 →
  0.839. The first dev run is kept as `code/results/expD/dev_v1_fullhistory/` and
  `analysis_dev_v1_fullhistory/`. Its QD1 dev points (hz 1.47, cq −0.02, sh 1.85,
  Divvy −0.01; all inconclusive) were seen before this change; this is disclosed as a
  forking-path risk. The change does not target QD1: it was chosen to fix G3, and the
  test split stays unread until the rerun passes all gates and the code is frozen.
