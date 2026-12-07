# PICKCAST

Planning courier tours that deliver and collect parcels when pickup volumes are predicted from
recorded operations. Target: OR Spectrum special issue *Data-Driven Optimization* (deadline
2026-12-31).

| File | Content |
|---|---|
| `STATUS.md` | Venue, state, log |
| `CFP.md` | The call, its scope rules and what they imply here |
| `PROJECT.md` | Problem, contribution, LaDe data facts, method, go/no-go tests, separation, timeline |
| `references.bib` | Verified references only |
| `VERIFY_CITATIONS.md` | References still to check |
| `code/` | Self-contained Python package `pickcast` (no imports from `svrpspd_wdro/` or other papers); data downloaded on demand, pinned by SHA-256, not committed |
| `code/pickcast/data.py` | M1: streamed fetch of LaDe (commit `be2cec0...`), SHA-256 verification against `code/data_pins.json`, typed loader (times as minutes since midnight plus a day offset vs `ds`), anomaly audit, relative day index / weekday class |
| `code/pickcast/instances.py` | M2: region-day instance builder (AOI delivery / pickup / booked counts, training-window AOI coordinates and depot proxy, haversine x detour matrix), eligible region-days |
| `code/pickcast/leakage.py` | M3: feature-cutoff guard (G4): `filter_records`, `assert_no_leakage` |
| `code/pickcast/g1.py` | M4: G1 data-sufficiency test CLI |
| `code/pickcast/courier_days.py` | Courier-day instance builder (cities sh, hz, cq): listing of eligible courier-days with delivery / pickup / booked counts, AOI instance with training-window coordinates and depot proxy |
| `code/pickcast/context.py` | Leakage-guarded context features per (courier or region, day): booked-before-cutoff count, lags 1 and 7, 14-day mean, weekday class, AOI-type mix, delivery count (definitions in the docstring) |
| `code/pickcast/weights.py` | Weighted-empirical arms: kNN weights, random-forest leaf weights (Bertsimas-Kallus), GB point plus residual quantile, weighted quantile, pinball loss |
| `code/pickcast/g2.py` | G2 CLI: rolling-origin courier-day test, cluster bootstrap, region-day descriptive series, leakage ablation |
| `code/results/g2/` | G2 outputs: `g2_summary.md`, `g2_arms.csv`, `g2_counts.csv`, `g2_verdict.json`, row-level losses `rows_*.csv` |
| `code/pickcast/trips.py` | G3: trip segmentation (45 min gap, departure = last accept + 10 min, windows to 21:00), information at departure (pending bookings, picked-today, wave deliveries, G2 lags) through the leakage guard, trip table and distribution report |
| `code/pickcast/scenarios.py` | G3: scenario generation with common random numbers (stratified totals by inverse CDF, multinomial allocation over training AOI frequencies, booked AOIs fixed, Good-Turing "other" bucket) |
| `code/pickcast/routing.py` | G3: numba execution rule (skip empties, cheapest off-plan insertion, forced station round trips, planned station visits), initial tour, fixed-iteration local search (relocate, 2-opt, insert/remove station visit) |
| `code/pickcast/g3.py` | G3 CLI: stage A (weekly refit forecasts of the trip pickup total), stage B (plans for every arm, execution on realised pickups, Q x h grid), paired cluster bootstrap with Holm, report |
| `code/results/g3/` | G3 outputs, **raw** geometry (literal protocol): `g3_summary.md`, `g3_verdict.json`, `g3_comparisons.csv`, `g3_counts.csv`, `forecasts_*.csv`, per-trip rows `rows_*.csv`, grid rows `rows_grid_*.csv.gz`, log |
| `code/results/g3_aligned/` | Same, **aligned** geometry (pickup geometry translated onto the courier's delivery centroid; see the data finding below) |
| `code/tests/` | pytest suite on synthetic frames (no network) |
| `code/data_pins.json` | SHA-256 pins of the ten LaDe CSVs (committed) |
| `code/results/g1/` | G1 outputs: `g1_summary.md`, `g1_cities.csv`, `g1_regions.csv`, `g1_anomalies.json` |

## Reproduce G1

```
cd papers/pickcast/code
pip install -r requirements.txt
python -m pytest -q                 # 40 tests, no network
python -m pickcast.g1               # downloads missing CSVs into data_cache/ (about 1.9 GB), ~4 min
```

Pins are trust-on-first-use: the hashes in `data_pins.json` were recorded from the first download of
each file at the pinned Hugging Face commit (jl and yt came from an earlier copy of the same commit);
every later load verifies against them and raises `PinMismatch` on any difference. Dates are `ds`
(MMDD, no year): weekdays are never computed from a guessed calendar year; use `data.day_index` and
the relative `data.weekday_class`.

## Reproduce G2

```
cd papers/pickcast/code
python -m pickcast.g2               # 4 cities in parallel, about 6 min on 4 cores; writes results/g2/
```

Settings (RF 200 trees, min_samples_leaf 10, max_features 0.5; GB 150 trees depth 3; kNN k from
{5,...,200} on a time-ordered split of the training window; bootstrap 2000 resamples, seed 20261207)
are documented in the `g2.py` docstring. Nothing is tuned on the second half of the test days.

## Reproduce G3

```
cd papers/pickcast/code
pip install -r requirements.txt     # includes numba
python -m pytest -q                 # 40 tests
python -m pickcast.g3 --out results/g3 --geometry raw                       # about 25 min on 4 cores (stage A 4 min, stage B 21 min)
mkdir -p results/g3_aligned/cache && cp results/g3/cache/*.pkl results/g3_aligned/cache/
python -m pickcast.g3 --out results/g3_aligned --geometry aligned --reuse-stage-a
```

Settings (documented in the `g3.py` docstring and the summary): 200 scenarios per trip, 1500 random
local-search moves per plan (identical for every arm, time cap 20 s never binding), at most 3 planned
station visits, RF 200 trees / leaf 10 / mtry 0.5 as G2, bootstrap 2000 over couriers (seed 20261207).
Stage-A pickles in `results/*/cache/` are git-ignored.

**Data finding (2026-12-07).** `courier_id`, `region_id` and `aoi_id` are numbered independently in the
pickup and delivery files of LaDe: for a "both-files" courier-day the median pickup and delivery
locations are about 22 km apart (sh), the same as for randomly re-paired courier-days, and shared AOI
ids disagree by more than 5 km in 98% of cases. The courier-day pairing of `PROJECT.md` section 9 joins
different couriers; G3 instances are synthetic pairings. See `results/g3/g3_summary.md`.
