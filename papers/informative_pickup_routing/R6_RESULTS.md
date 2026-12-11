# Round 6 results (2026-12-11)

Responds to internal review 6 (`reviews/internal_review_round6_2026-12-11.md`), items M1 (screen
timing contradicts the "screen first" framing), M2 (sensitivity incomplete), S1–S3 (intervals,
operating curve, "stable").  All numbers below come from `manuscript_results/r6/r6_tables.md`
(generator `run_r6_stats.py`; day-cluster bootstrap, 10,000 resamples, seed 0, unless stated; wk7 =
7-day block bootstrap of the % statistic).  Headline setting throughout: H = 20, p50 capacity, all 92
days, five cities, 13,506 base cells.

## 1. New sensitivity runs (R6 chain, `run_r6_chain.sh`, outputs `manuscript_results/r6/e4/`)

Four further variants of the headline run, each over the same 13,524 cell keys:

| variant | changed input | gain/cell [day CI] | % prior [day CI] | contrast vs default, pp [CI] | p | Holm p | status changed |
|---|---|---|---|---|---|---|---|
| default | — | 0.74 [0.39, 1.09] | 0.44 [0.23, 0.65] | | | | |
| bayrnd | bays at random places (default next to first stops) | 0.50 [0.25, 0.76] | 0.26 [0.13, 0.39] | −0.18 [−0.36, 0.01] | 0.059 | 0.47 | 55.5% |
| emghi | emergency callout fee 80 (default 40) | 0.93 [0.36, 1.49] | 0.35 [0.13, 0.55] | −0.09 [−0.26, 0.07] | 0.27 | 1.00 | 11.4% |
| emglo | emergency callout fee 20 | 0.82 [0.60, 1.04] | 0.71 [0.52, 0.90] | +0.27 [0.07, 0.47] | 0.007 | 0.059 | 19.4% |
| kmhi | price per km 0.20 (default 0.10) | 0.71 [0.37, 1.04] | 0.40 [0.21, 0.58] | −0.04 [−0.11, 0.02] | 0.21 | 1.00 | 0.6% |

Holm is over all ten sensitivity variants (R5 + R6).  With the R5 variants (fee 2.5/10, speed
15/40 km/h, response 4/15 min) the paper now has one pooled table of ten variants
(`r6_tables.md`, section A-pooled).

Reading:

* **Every variant keeps a positive pooled gain whose day-cluster and weekly intervals exclude 0**
  (lowest: random bays, 0.26% [0.13, 0.39]; highest: fee 10, 0.72%, and emergency fee 20, 0.71%).
  The sign of the headline does not depend on any single assumed input we varied.
* **The size does.**  Only the transfer fee 10 survives Holm (+0.28 pp, Holm p = 0.032); emergency fee
  20 is next (+0.27 pp, Holm p = 0.059), random bays next on the other side (−0.18 pp, Holm 0.47).
  Range of pooled % over the ten variants: 0.26–0.72%, i.e. a factor of about 2.8.  "Stable" must not
  be used; "same sign, size varies by up to a factor of three" is what the data say.
* **Emergency fee: the % moves, the cost units barely do.**  Emergency fee 20 lowers every route's prior
  cost (89.8% of matched cells change prior cost), so the same absolute gain (+0.08 per cell
  [−0.22, 0.39], n.s.) is a larger share.  Emergency fee 80 raises absolute gain (0.93 per cell) but not
  the share.  Report both units.
* **Bays at random places change the decision problem**, not just the cost: 55.5% of cells change
  status, the certified share rises from 16.7% to 64.3%, and the skipped share falls from 28.0% to 2.2%
  (random bays are farther from the route, fewer transfer options are attractive, graphs shrink).
  Yantai's gain halves (contrast −0.80 pp, p = 0.010); Chongqing's turns positive (+0.53 pp,
  p = 0.012).  City-level gains are therefore conditional on the bay design.
* **Price per km** is nearly inert (0.6% of cells change status; −0.04 pp, n.s.).

## 2. Fleet size and window design (no rerun; splits of the default run)

Each snapshot appears once per standby count (2 or 4) and the window design `strict_open` (0 = closing
deadline only; 1 = opening and closing enforced) is a fixed attribute of the cell.

| contrast (pooled) | per cell [CI] | pp [CI] | p |
|---|---|---|---|
| 4 standbys minus 2 | +0.13 [−0.22, 0.48] | +0.10 [−0.11, 0.31] | 0.36 |
| strict_open 1 minus 0 | −0.19 [−0.64, 0.26] | −0.21 [−0.47, 0.06] | 0.12 |
| interaction | +0.16 [−0.33, 0.65] | +0.07 [−0.21, 0.33] | 0.63 |

Pooled gain by level: 2 standbys 0.39% [0.17, 0.61], 4 standbys 0.49% [0.25, 0.73]; closing-only
0.53% [0.28, 0.78], opening+closing 0.33% [0.09, 0.56].  All four cells of the 2×2 design are positive;
the 2-standby × strict cell's day interval just touches 0 (0.26% [−0.01, 0.53]; weekly [0.05, 0.48]).
None of the pooled contrasts is significant.  The manuscript sentence that standbys are "not varied"
(Sec. 8.2 of the R5 version) is wrong and must go: they are varied by design, and the gain does not
detectably depend on them.

## 3. Operating curve with uncertainty (S2)

Non-skipped base cells (9,718), realised gain per cell by combined-bound bin (pooled):

| bin | cells | mean gain [day CI] | changed share | changed with a loss |
|---|---|---|---|---|
| certified (0) | 2,261 | 0 | 0 | — |
| (0, 1] | 1,413 | −0.06 [−1.01, 0.89] | 0.80 | 0.71 |
| (1, 2] | 1,086 | −1.15 [−2.60, 0.24] | 0.94 | 0.80 |
| (2, 5] | 2,419 | 1.22 [0.02, 2.41] | 0.94 | 0.75 |
| (5, 10] | 1,791 | 3.32 [2.01, 4.60] | 0.95 | 0.69 |
| > 10 | 748 | 3.31 [0.80, 5.80] | 0.93 | 0.64 |

* The bins with bound ≤ 2 have realised gain indistinguishable from 0 (point estimates ≤ 0); bins with
  bound > 2 are positive.  This is the shape claimed in the R5 manuscript, now with intervals.  It is
  not monotone in every city (Jilin's > 10 bin is −2.6 [−9.3, 3.7]; Chongqing has no positive bin).
* **The bound does not rank cells.**  Spearman correlation between bound and realised gain on changed
  cells is −0.09 [−0.13, −0.06] (all 92 days; −0.09 first 55 days, −0.10 last 37), small and negative.
  The bound tells how much *could* be gained in-sample; the out-of-sample loss rate (64–80% of
  changes lose on the holdout in every bin) dominates the ranking.  The R5 claim that the bound
  "ranks" cells must be withdrawn.
* **A threshold rule does not validate out of sample.**  "Change only if bound > b", b chosen on the
  first 55 days (b = 2), applied to the last 37 days: rule minus always-change = +0.17 [−0.09, 0.42]
  per non-skipped cell, p = 0.19.  It changes 51% of cells instead of 71% for the same or slightly
  better gain, which is an operational argument (fewer plan changes), not a statistical one.

## 4. Time budget: the screen does not save time (M1)

Per-cell wall times summed over all 13,524 cells:

| pipeline | total s | gain/base cell [day CI] | % prior [day CI] | wk7 CI |
|---|---|---|---|---|
| (0) exact search on small cells (graph product ≤ 16,384), nothing else | 2,588 | 0.74 [0.39, 1.09] | 0.44 [0.23, 0.65] | [0.24, 0.66] |
| (i) screen all, exact on small cells (R5 paper pipeline) | 37,183 | 0.74 [0.39, 1.09] | 0.44 [0.23, 0.65] | [0.24, 0.66] |
| (v) **exact on small cells, LP on large cells, no screen** | **2,619** | **1.29 [0.81, 1.76]** | **0.76 [0.48, 1.03]** | [0.43, 1.08] |
| (ii) screen, then exact on small / LP on large | 6,956 | 1.29 [0.81, 1.76] | 0.76 [0.48, 1.03] | [0.43, 1.08] |
| (iii) screen all, LP on every uncertified cell | 34,684 | 1.23 [0.72, 1.73] | 0.72 [0.42, 1.02] | [0.39, 1.08] |
| (iv) LP on every cell, no screen | 90 | 1.23 [0.72, 1.73] | 0.72 [0.42, 1.02] | [0.39, 1.08] |

Components: screen 34,608 s (certified cells 53 s, searched 4,297 s, skipped 30,258 s); exact search
2,574 s on searched cells, 13 s it would have spent on certified cells; LP 76 s on all uncertified
cells (median 6 ms per cell).

* The screen costs 13× the exact search it is meant to save.  On certified cells it spends 53 s to
  avoid 13 s; on the skipped cells (graph product > 16,384) it spends 30,258 s and the cell is skipped
  anyway.  **There is no time argument for screening first.**  Pipeline (0) gives the R5 headline in
  7% of the time of pipeline (i).
* The fastest pipeline with the best gain is (v): exact search where the graph is small, LP proposal
  where it is large, no screen; 2,619 s, 0.76% [0.48, 1.03].  LP on everything (iv) is 30× faster still
  and loses 0.04 pp (n.s.; R5: LP minus exact on searched cells −0.11 [−0.30, 0.09] per cell).
* Caveats that travel with 0.76% (from R5): the LP increment is carried by Yantai; about 70% of LP plan
  changes on skipped cells lose on the holdout; the tiered pipeline was defined after the R5 results,
  so it is not pre-specified.

## 5. Decision for the manuscript (round 6 rewrite)

1. **Drop "screen before you optimise".**  The title loses "Screening".  The screen (price-envelope
   bound) stays as a valid upper bound and certificate: it certifies 16.7% of cells with zero regret
   on all 2,279, and its median bound/regret ratio is 1.26.  It is a diagnostic, not a time saver.
2. **Message:** what recorded pickup data can decide.  The gain is small (0.44% exact on searchable
   cells; 0.76% with LP on the large ones), positive under all ten input variants, but its size varies
   by a factor of about three with assumed inputs (transfer fee, emergency fee, bay placement) and it is
   carried by two of five cities (Jilin, Yantai).  Most individual plan changes lose on the holdout; the
   net gain comes from wins and losses of similar size, with slightly more wins among the large changes.
3. **Practical pipeline:** exact search on small cells, LP proposal (optionally with the paired sample
   certificate) on large cells; recommended as pipeline (v), with its time table.
4. **Sensitivity:** one table of ten variants (Sec. 1 above), plus the standby/window split table.
   Use "same sign under every variant; size varies" instead of "stable".
5. **Operating curve:** report the CIs; say bound ≤ 2 bins are indistinguishable from 0; withdraw
   "ranks"; report the split-sample rule as not significant.
6. **One interval convention for the headline:** 10,000 resamples, 0.44% [0.23, 0.65] day,
   [0.24, 0.66] wk7 (per cell 0.74 [0.39, 1.09]); the old 2,000-resample tables are regenerated or
   relabelled consistently.

## Reproduction

```
cd papers/informative_pickup_routing
./run_r6_chain.sh                 # four variants, ~1 h each on 4 cores; resumable via .done markers
python run_r6_stats.py            # -> manuscript_results/r6/r6_tables.md, r6_*.csv (~10 min)
```
