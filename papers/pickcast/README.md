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
| `code/tests/` | pytest suite on synthetic frames (no network) |
| `code/data_pins.json` | SHA-256 pins of the ten LaDe CSVs (committed) |
| `code/results/g1/` | G1 outputs: `g1_summary.md`, `g1_cities.csv`, `g1_regions.csv`, `g1_anomalies.json` |

## Reproduce G1

```
cd papers/pickcast/code
pip install -r requirements.txt
python -m pytest -q                 # 19 tests, no network
python -m pickcast.g1               # downloads missing CSVs into data_cache/ (about 1.9 GB), ~4 min
```

Pins are trust-on-first-use: the hashes in `data_pins.json` were recorded from the first download of
each file at the pinned Hugging Face commit (jl and yt came from an earlier copy of the same commit);
every later load verifies against them and raises `PinMismatch` on any difference. Dates are `ds`
(MMDD, no year): weekdays are never computed from a guessed calendar year; use `data.day_index` and
the relative `data.weekday_class`.
