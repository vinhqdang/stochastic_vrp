# PICKCAST — status

- **Working title:** *Planning courier tours that deliver and collect when pickup volumes are
  predicted from data* (working name PICKCAST; may change).
- **Target:** OR Spectrum, special issue *Data-Driven Optimization* (`CFP.md`).
  **Deadline 31 December 2026.** Springer, hybrid: submit without open access.
- **State:** **OPEN, planning** (opened 2026-12-07). Spec: `PROJECT.md`.
- **Author:** Quang-Vinh Dang (single author unless decided otherwise).
- **Roles:** planning and algorithm design in the master session; implementation delegated in
  small specified modules with tests; review as a separate pass.
- **Separation:** see `PROJECT.md` §6. No edits to frozen papers; no results reused from TEMPO,
  TRANSVRP, RARECERT, QUASAR or SORTIE; code self-contained in `papers/pickcast/code/`.

## Log

| Date (GMT+7) | Event |
|---|---|
| 2026-12-07 | Folder opened for the OR Spectrum call. LaDe access and courier-level overlap checked (`PROJECT.md` §3). |
| 2026-12-07 | Code modules M1-M4 (`code/pickcast/`: data loader with SHA-256 pins, region-day instances, leakage guard, G1 CLI) with 19 tests. G1 run on all five cities: **FAIL** (0 of 5 cities reach 10 regions with >= 120 both-days; sh and hz have 9, yt 4, cq 1, jl 0). Region sets of the two files barely overlap. See `code/results/g1/g1_summary.md`. |
| 2026-12-07 | Amendment 1: main design moved to recorded courier-days (sh, hz, cq); G2 protocol fixed (`PROJECT.md` §9). |
| 2026-12-07 | G2 run on courier-days (sh, hz, cq; modules `courier_days`, `context`, `weights`, `g2`, 27 tests). Verdict: **PASS on the letter of the rule** (random-forest arm vs better uniform arm at q = 0.9, judged half: sh +23.1% CI95 [+3.8, +32.7], hz +38.5% [+7.6, +59.9], cq +6.3% [-14.6, +31.5]: 2 of 3 cities). Caveat: only 15 / 9 / 9 couriers have >= 20 training days (most couriers appear in the overlap on few days), so the CIs rest on 9-15 clusters. See `code/results/g2/g2_summary.md`. |
