# R7 results: what the screen costs, and a measured pipeline table

Run: `run_r7_chain.sh` (variant `h20tim`, H = 20, p50 capacity, `--timing-split --lp-certified`), 12/12 files,
finished 2026-12-11 17:09 GMT+7. Stats: `python3 run_r7_stats.py` → `manuscript_results/r7/r7_tables.md` and `r7_*.csv`.
Answers internal review round 7, MUST 1 (what the screen time contains) and MUST 2 (Table 2 rows (ii)–(iv)).

## 0. Sanity

- All 13,524 cells match the headline run on the key: 0 unmatched, 0 duplicates.
- Row, box and combined bounds, prior cost, menus, routes and components show **0 mismatches**. Cell statuses are identical: 2,279 certified, 7,457 searched, 3,788 skipped.
- The four timed parts sum to `screen_seconds` to within 0.8 ms per cell.
- **Machine.** The new container is faster: the screen totals 18,443 s here against 34,608 s in the headline run (ratio 0.533).
  - Absolute times in the paper stay on the headline machine.
  - From R7 we use only part *shares* (per cell) and measured gains. Section D1h of the tables converts every pipeline to headline-machine seconds.

## 1. What the screen time is (MUST 1)

`screen_seconds` = row bound + box bound + combined bound + graph audit. The menu product (`graph_product`) is computed from menu sizes and is not timed. It is a product of integers: cost is negligible.

| part | share of screen time (all cells) | new-machine total |
|---|---|---|
| combined bound (`plan_gains(..., probabilistic, compatible)`) | **99.875%** | 18,420 s |
| row bound | 0.033% | 6 s |
| box bound | 0.040% | 7 s |
| graph audit | 0.051% | 9 s |

By status, the combined-bound share is 97.0% on certified cells, 99.5% on searched cells and 99.9% on skipped cells.
The screen's cost is therefore the combined bound alone, and on skipped cells it is spent with no use: those cells are never searched.

Compared with the exact search, on the headline machine (each status's headline screen seconds split by the new run's part shares; exact search 2,574 s on searched plus 13 s on certified cells):

- On cells where the search runs (searched + certified), the combined bound costs **1.7×** the exact search.
- Over all cells it costs **13.4×**, and 87% of it is spent on the 3,788 skipped cells.
- The 0.88× / 7.1× in table T3 and `r7_t_ratios.csv` divide new-machine bound seconds by headline-machine search seconds. Do not quote them.

By menu-product decile (new-machine bound over headline search, so understated by about 1.9×), the bound is 0.5–1.9× the search up to decile 7. In decile 8 it is 7.4×. In deciles 9–10 there is no search at all, yet those two deciles take 14,155 s of bound time (77% of the total).

## 2. LP proposal and certificate on the certified cells (MUST 2, measured)

R6 set the LP gain on certified cells to 0 and imputed its time. Both are now measured on all 2,279 certified cells.

- **LP proposal:** solved on 99.2% of cells and changes the plan on **3** (0.13%). Holdout gain is 0.000 in every city.
- **LP time:** 6.9 s in total on the new machine, about 13 s on the headline machine (the R6 imputation was 14 s).
- **Sample certificate:** adopts on **0** cells.
- **Exact search** (R5 `cert_exact_regret`) finds regret ≤ 0 on all 2,279 certified cells. The certificate is borne out.

So the R6 rows (iii) and (iv) were right in value, but only by assumption. They are now measured.

## 3. Corrected pipeline table (gain per base cell, % of prior cost; day-cluster CI, 10,000 resamples)

Times are on the headline machine (D1h). "Small" means graph_product ≤ 16,384.

| pipeline | total s | % prior [day CI] | wk7 CI |
|---|---|---|---|
| (0) exact search where small, nothing else | 2,588 | 0.44 [0.23, 0.65] | [0.24, 0.66] |
| (i) bounds + audit on all cells, exact search where small and not certified (paper's original pipeline) | 37,183 | 0.44 [0.23, 0.65] | [0.24, 0.66] |
| (i-c) as (i), combined bound only | 37,139 | 0.44 | |
| (ii) bounds + audit on **small cells only**, exact search there if not certified, LP on large cells | 6,956 | 0.76 [0.48, 1.03] | [0.43, 1.08] |
| (ii-c) as (ii), combined bound only | 6,934 | 0.76 | |
| **(v) exact search where small, LP where large, no bound** | **2,619** | **0.76 [0.48, 1.03]** | [0.43, 1.08] |
| (iii) bounds on all cells, LP on every uncertified cell | 34,684 | 0.72 [0.42, 1.02] | [0.39, 1.08] |
| (iv) LP on every cell, no bound (**measured** on certified cells) | 89 | 0.72 [0.42, 1.02] | [0.39, 1.08] |
| (iv-c) LP on every cell + sample certificate (adopt if lower > 0) | 1,767 | 0.74 [0.48, 0.99] | [0.49, 1.00] |

Notes on labels:

- R6 row (ii) "bound on all" was mislabelled. Bounds run on small cells only. This is row (ii) here.
- Dropping the row bound, box bound and audit (the "-c" variants) saves only 22–44 s.

### Paired contrasts (pp of prior cost, day-cluster CI, Holm over the three pooled contrasts)

| contrast | pooled pp [CI] | Holm p | per city |
|---|---|---|---|
| (iv) − (v) | −0.036 [−0.098, 0.028] | 0.54 | none significant (Yantai −0.131, p = .054; wk7 CI excludes 0) |
| (iv-c) − (v) | −0.021 [−0.185, 0.140] | 0.81 | Yantai **−0.759** [−1.181, −0.342], p < .001; Chongqing +0.41, p = .09 |
| (v) − (0) | **+0.322 [0.114, 0.519]** | **0.0066** | Yantai +1.293 [0.718, 1.865], p < .001; other four n.s. |

## 4. What (v) adds over (0): wording for "0.55 per cell" (review item)

The increment is the LP holdout gain on the 3,788 large (skipped) cells and 0 elsewhere.

| | per base cell (all 13,506) | per skipped cell (3,788) | pp of prior |
|---|---|---|---|
| Pooled | 0.546 [0.194, 0.885] | **1.948 [0.687, 3.180]** | 0.322 (all cells); 0.633 [0.226, 1.026] of skipped cells' prior |
| Yantai | 1.680 | 7.743 [4.393, 10.891] | 1.293 |
| others | −0.06 … 0.58, all CIs cover 0 | −3.1 … 1.2 | |

Yantai contributes **65.7%** of the pooled increment. The pooled contrast survives Holm, but the evidence that LP on large cells helps is one city's.

## 5. Consequences for the manuscript

1. **Table 2 caption.** Say exactly what is timed: three bounds and the graph audit, of which the combined bound is 99.9%. The menu product is untimed and trivial.
   - Do not call the screen "free".
   - The menu-product rule itself is free. The bound is not.
2. **Table 2 rows.** Use the rows above with headline-machine times. (iii) and (iv) are measured. Add (iv-c).
   - The old statement "(iv) is 0.04 pp lower" stands as measured: −0.036 pp, n.s.
   - It is an equivalence-style non-difference, not evidence that (iv) is worse.
3. **Recommendation (v).** Its 0.76% must carry its caveats wherever it appears:
   - the rule was not pre-specified (chosen after R5/R6);
   - (v) − (0) is +0.32 pp and survives Holm, but 66% of it comes from Yantai, the only significant city;
   - most LP proposals on large cells lose (R5: 70%);
   - the −22% … +7% non-equivalence interval.
4. **Wording.** "Adds 0.55 per base cell (1.95 per skipped cell)".
5. **Certified cells.** LP and certificate change nothing there (3 changes, 0 gain, 0 adoptions; exact regret ≤ 0 throughout). This supports keeping a cheap certification step only if it is cheap. The combined bound is not cheap: 1.7× the search where the search runs.
