# R4 results (2026-12-10)

These experiments answer the round-4 internal review
(`reviews/internal_review_round4_2026-12-09.md`, items N1–N7).

- Tables: `manuscript_results/r4/r4_tables.md`. CSVs: `manuscript_results/r4/r4*.csv`.
- New cell files: `manuscript_results/r3/e4/h20{p30,p40,p75,p90,unc}o_*`. These hold the H = 20 capacity family on the odd-index days (`--day-offset 1`). Together with the R3 even-day files they cover all 92 days.

Reproduce:

    ./run_r4_chain.sh          # ~3.7 h on 4 cores, resumable
    python run_r4_stats.py     # ~10 s

Checks on 2026-12-10:

- `pytest test_phase2.py test_r1.py test_r2.py`: 25 passed.
- The `--day-offset 1` output was compared with the all-days h20 file on Jilin 08-01..08-04 and is identical.

## N1. Day split, and the capacity family on all days

The p50 gain differs strongly between the two halves of the days:

| days | gain per base cell |
|---|---|
| even-index days (46) | 0.28 [−0.21, 0.76] |
| odd-index days (46) | 1.20 [0.77, 1.67] |
| difference | −0.93 [−1.61, −0.30], p = 0.009 |

- The odd half is higher in every city.
- Weekday does not explain it: each half covers every weekday about equally.
- A few extreme days do not explain it either: the median day is 0.44 in the even half and 1.29 in the odd half.
- Reading: day-to-day variation is large. Results based on every second day, as in R2-e and R3-b, can mislead. All capacity results below use all 92 days.

Gain per base cell at H = 20, all days, pooled:

| level | overflow | gain per base cell | % of prior cost | gain on common searched cells (9,483) |
|---|---|---|---|---|
| p30 | 0.44 | 0.80 [0.47, 1.15] | 0.39 | 1.12 [0.65, 1.62] |
| p40 | 0.41 | 0.72 [0.39, 1.08] | 0.38 | 0.98 [0.53, 1.47] |
| p50 | 0.36 | 0.74 [0.41, 1.11] | 0.44 | 0.97 [0.50, 1.48] |
| p75 | 0.18 | 0.98 [0.56, 1.40] | 1.03 | 1.06 [0.58, 1.53] |
| p90 | 0.08 | 0.43 [0.09, 0.75] | 0.86 | 0.42 [0.10, 0.72] |
| no limit | 0 | 0 (all certified) | 0 | 0 |

Adjacent paired contrasts in cost units, with Holm across the five contrasts:

| contrast | difference | Holm p |
|---|---|---|
| p40 − p30 | −0.08 | 1 |
| p50 − p40 | +0.02 | 1 |
| p75 − p50 | +0.23 [−0.26, 0.73] | 1 |
| p90 − p75 | −0.55 [−0.97, −0.14] | 0.075 (unadjusted 0.015) |
| no limit − p90 | −0.43 [−0.75, −0.09] | 0.075 (unadjusted 0.016) |

Per city × level, Holm across cities:

- Yantai is significant from p30 to p75.
- At p75 four of the five cities are positive. Jilin, Yantai and Hangzhou survive Holm; Shanghai is at Holm p = 0.078.
- At p90 no city is significant.

**Reading:**

- The R3 "p75 bump" was an artefact of the even-day half and is withdrawn.
- On all days the gain is roughly flat from p30 to p75, at 0.7–1.0 cost units per cell.
- The gain falls as capacity stops binding: at p90 it is about half, and with no limit it is zero by construction.
- As a share of cost the gain rises with looser capacity, because cost falls faster than the gain does.
- Supportable statement: *the gain in cost units is roughly constant while capacity binds on more than about a fifth of routes, and it falls away as overflow becomes rare.* No interior peak is claimable.

## N4. Concentration (H = 20, p50, all days)

Among the 6,799 changed cells:

- the median gain is −0.04, and 26% of cells gain;
- the top 5% of cells carry 185% of the net gain, and the bottom 5% carry −169%.

Gain per base cell after removing extreme cells:

| variant | gain per base cell |
|---|---|
| all cells | 0.74 [0.41, 1.11] |
| winsorised at 1/99 | 0.70 [0.39, 1.05] |
| drop the 50 largest gains | 0.47 [0.17, 0.80] |
| drop the 100 largest gains | 0.28 [−0.03, 0.59] |
| drop the 100 largest and the 100 smallest | 0.71 [0.42, 1.02] |

**Reading:**

- Most changes are tiny, slightly negative cost moves.
- The net gain comes from a minority of large wins that outnumber and outweigh the large losses.
- Symmetric trimming leaves it intact. Removing only the right tail does not.
- The paper must state this.

## N3. Cities

Gain per base cell on non-skipped cells, with Holm across cities:

| city | gain per base cell | Holm p |
|---|---|---|
| Yantai | 2.46 [1.43, 3.47] | 0.005 |
| Jilin | 1.11 [0.12, 2.15] | 0.10 |
| Shanghai | 0.89 | 0.50 |
| Hangzhou | 0.66 | 0.50 |
| Chongqing | −0.92 | 0.50 |

- Skip shares are 1.5% (Jilin) to 50.5% (Shanghai).
- Across the five cities (Spearman, descriptive), the gain tracks:
  - the realised/fitted ratio, ρ = 0.9–1.0, which is partly mechanical;
  - the plan-change share, ρ = 0.6–0.8.
- It does not track mean fitted regret (ρ = 0.3–0.4).

**Reading:** the city effect is real only for Yantai. The "informative cities" mechanism is not identified and must be dropped. What can be said is that cities differ, and that the fitted regret does not predict which city gains.

## N6. Recorded-order comparator

- On 20.3% of multi-option routes (17–22% by city), the recorded first pickup is not in the menu. 70% of cells have at least one such route.
- Filled comparator (missing routes take the prior-mean choice), all 13,506 cells:

  | step | saving per base cell | % of prior cost |
  |---|---|---|
  | recorded → prior | 0.54 [0.01, 1.05] | 0.32 |
  | prior → searched | 0.74 | 0.44 |
  | recorded → searched | 1.29 | 0.76 |

- Strict subset (4,076 cells where every route's recorded first pickup is in the menu):

  | step | saving per base cell | % of prior cost |
  |---|---|---|
  | recorded → prior | 1.19 [0.27, 2.06] | 1.55 |
  | prior → searched | 0.93 [0.22, 1.63] | 1.21 |
  | recorded → searched | 2.13 | 2.76 |

- EDD → prior is not significant in either subset.
- Caveat: the strict subset selects smaller cells and over-represents Jilin.

**Reading:** the filled comparator understates how far the recorded order is from the plans. Report both.

## N7. Certificate check at H = 20

- Tolerance: `r1_lib.TOL` = 1e−9, the same as at H = 60.
- 18 of the 2,261 certified cells (0.80%) are contradicted by the aligned joint law; 17 of them have an exact joint regret.
- Joint regret of the contradicted cells: mean 0.15, max 0.56. Over all certified cells the mean is 0.001.
- By city: Jilin 5, Yantai 6, Shanghai 0, Hangzhou 3, Chongqing 4.
- This matches H = 60 (19 of 2,628, 0.72%).

## What changes in the manuscript

1. **Capacity.** Use the all-days table. Withdraw the interior-peak or "moderate capacity" claim. State that the gain is flat across binding levels and falls as capacity stops binding (p90−p75 and no-limit−p90 have unadjusted p ≈ 0.015, Holm 0.075). The day-split finding goes in the ESM as a warning about day-subsampling.
2. **Concentration.** State it in the results and the limitations: a median changed-cell gain of −0.04, the trimming table, and that symmetric trimming keeps the gain.
3. **Cities.** Only Yantai is significant after Holm. Drop the informativeness mechanism and say the fitted regret does not predict the city ranking.
4. **Practice comparison.** Report both the filled and the strict comparator, together with the out-of-menu share. Remove "mainly because the prior-mean plan already beats the recorded order".
5. **Certificate check** at H = 20: 18 of 2,261.
6. **Answer to the title question,** narrowed: when capacity binds, the expected saving is positive but modest (0.4–1.0% of cost) and comes from a minority of large wins. It is reliable in one of five cities, and it disappears when capacity stops binding.
