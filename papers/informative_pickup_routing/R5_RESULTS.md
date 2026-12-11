# R5 results (2026-12-11)

These experiments answer the round-5 internal review
(`reviews/internal_review_round5_2026-12-10.md`): items M1, M2, M3, M5 and M6, and the SHOULD items S1 and S2.

- Analyses of the existing R3/R4 cell files: `run_r5_stats.py` writes `manuscript_results/r5/r5_tables.md` and `r5*.csv` (sections R5-a to R5-e).
- New runs: `run_r5_chain.sh` writes `manuscript_results/r5/e4/h20{feelo,feehi,spd15,spd40,resp4,resp15,skm,cert}_*`, all at H = 20, p50, all 92 days. These are analysed by `run_r5b_stats.py`, which writes `manuscript_results/r5/r5b_tables.md` and `r5b_*.csv` (sections A to C).
- All bootstraps use 10,000 resamples with seed 0. The paper's day-cluster numbers use 2,000 resamples, so the last digit can differ.

Reproduce:

    ./run_r5_chain.sh          # ~20 h on 4 cores, resumable via .done markers
    python run_r5_stats.py
    python run_r5b_stats.py

Checks on 2026-12-11:

- `check_phase2_reproduce.py`: ALL IDENTICAL.
- `pytest test_phase2.py test_r1.py test_r2.py test_r5.py`: 35 passed.
- New options at their defaults reproduce the R3 `h20` file on every pre-existing column.
- Every `skm` and `cert` row joins the default `h20` row on the key, with 0 unmatched. Prior cost, plan, routes, bound and capacity are all identical. The two files together are the 13,524 default rows: 2,279 certified rows plus 11,245 uncertified rows.

## M2. Day-level inference

Headline (pooled, H = 20, p50, 13,506 base cells) under five bootstraps:

| bootstrap | gain per base cell | % of prior cost |
|---|---|---|
| day cluster | 0.74 [0.39, 1.09] | 0.44 [0.23, 0.65] |
| calendar weeks (7 days) | 0.74 [0.41, 1.09] | 0.44 [0.24, 0.66] |
| 14-day blocks | 0.74 [0.42, 1.17] | 0.44 [0.24, 0.72] |
| moving blocks, 7 days | 0.74 [0.39, 1.01] | 0.44 [0.23, 0.61] |
| moving blocks, 14 days | 0.74 [0.39, 0.90] | 0.44 [0.23, 0.54] |

- The daily gain has lag-1 autocorrelation −0.22.
- 31 of 92 days are net negative.
- Block bootstraps do not widen the interval, so serial dependence does not inflate the headline's precision.
- The even/odd split (0.28 against 1.20, p = 0.009) remains unexplained. It is reported as such.
- Details: `r5_tables.md` R5-a.

## M1. Capacity family in both units

| contrast | cost units | % of cost |
|---|---|---|
| p90 − p75, pooled | −0.55 [−0.96, −0.12]; weekly blocks [−0.92, −0.15] | −0.17 pp [−0.79, 0.47] |

- In cost units the fall from p75 to p90 is driven by Jilin (−0.98) and Yantai (−0.86). Shanghai and Hangzhou are not significant, and Chongqing goes up.
- As a share of cost there is no fall. The share rises from p50 to p75 because the cost base falls.
- The wording must state one metric per sentence.
- Holm adjustment over the four non-trivial contrasts is in `r5_tables.md` R5-b.

## M5. Tails

- Changed cells with |g| > 1 number 2,261. Of these, 58% are wins.
- The mean win is +30.5 and the mean loss is −31.5. Wins and losses are about the same size; the net gain comes from wins being slightly more frequent.
- "A minority of large wins" is therefore wrong. The 5/95 winsorised mean (1.65) is an artefact of clipping many zeros and should not be reported as a robust estimate.

## M6. City contributions

- Yantai carries 55% of the pooled net gain and Jilin 30%.
- Leaving cities out at p50:

| cities left out | gain per base cell |
|---|---|
| Yantai | 0.42 [0.02, 0.85] |
| Jilin | 0.65 [0.28, 1.02] |
| Yantai and Jilin | 0.18 [−0.26, 0.62], not significant |

- At p75 and p90 the other three cities stay positive and significant: 0.83 [0.27, 1.37] and 0.55 [0.05, 1.06].

## M3. Sensitivity to the assumed operational inputs (new runs)

One input changes per row; all other inputs stay at their defaults. "Contrast" is the variant minus the default on matched cells.

| variant | gain per base cell | % of prior cost | contrast (cost units), p | status changed |
|---|---|---|---|---|
| default (fee 5, 25 km/h, response 8 min) | 0.74 [0.39, 1.09] | 0.44 | — | — |
| transfer fee 2.5 | 0.51 [0.18, 0.85] | — | −0.23 [−0.45, 0.00], p = 0.05 (pp contrast p = 0.07) | 6.3% |
| transfer fee 10 | 1.28 [0.88, 1.68] | 0.72 [0.49, 0.94] | +0.54 [0.20, 0.87], p = 0.003 | 12.8% |
| speed 15 km/h | 0.78 [0.44, 1.13] | — | +0.03, p = 0.85 | 14.3% |
| speed 40 km/h | 0.65 [0.34, 0.95] | — | −0.09, p = 0.35 | 7.2% |
| response 4 min | 0.90 [0.52, 1.28] | — | +0.16, p = 0.57 | 31.5% |
| response 15 min | 0.68 [0.38, 0.99] | — | −0.06, p = 0.56 | 7.5% |

Reading:

- Speed and response allowance do not move the headline.
- The transfer fee does: the gain rises with it, from 0.51 to 0.74 to 1.28. With a costlier transfer, getting the first visit right matters more.
- The pooled gain is positive with an interval excluding zero in every variant.
- At fee 10 the gain is significantly positive in Jilin, Yantai, Shanghai and Hangzhou; the contrast with the default is significant in Hangzhou (+1.08) and Chongqing (+1.00). This is the only variant where the city pattern changes.
- Bay placement "depot" adds no new edges, so its gain is zero by construction.
- Per-city tables: `r5b_tables.md` A.

## S2. Section 6 methods on real cells (new runs)

**Skipped cells.** These are 3,788 base cells (28%) whose graph product exceeds 16,384.

- The LP proposal solves all of them, with a median of 7 ms and 31 s in total. It changes the plan on 99.4% of them.

| rule on skipped cells | realised gain per skipped cell | % of prior cost |
|---|---|---|
| LP proposal | 1.95 [0.69, 3.18] | 0.63 [0.23, 1.03] |
| paired sample certificate (adopt if lower bound > 0) | 1.81 [0.78, 2.80] | 0.59 [0.26, 0.91] |

- The sample certificate adopts the LP plan on 62% of skipped cells.
- 70% of LP changes lose money on the holdout, and 68% of the adopted ones do. As with exact search, the net gain comes from losses and wins of similar size, with slightly more wins.
- By city, the gain is significant in Yantai only: 7.74 per cell, 3.2% of cost. Jilin has only 43 skipped cells. The intervals for Shanghai, Hangzhou and Chongqing include zero.
- Adding the skipped cells to the headline, pooled over all 13,506 cells:

| skipped cells handled by | gain per base cell | % of prior cost | change vs default |
|---|---|---|---|
| none (default) | 0.74 | 0.44% | — |
| LP proposal | 1.29 [0.81, 1.76] | 0.76% | +0.55 [0.19, 0.89] |
| paired sample certificate | 1.25 [0.81, 1.68] | 0.74% | +0.51 [0.22, 0.79] |

- Yantai drives this: +1.68 [0.92, 2.42]. The other cities are not significant.

**Searched cells.** These are 7,457 cells where exact search runs, which gives a direct comparison:

| rule | realised gain per searched cell | difference from exact search |
|---|---|---|
| exact search | 1.35 [0.71, 1.98] | — |
| LP proposal | 1.24 | −0.11 [−0.30, 0.09], p = 0.27 |
| paired-certificate rule | 1.35 | +0.01 [−0.33, 0.33] |

- The 7 ms LP proposal recovers 92% of the exact-search gain, and the difference is not detectable.
- The certificate rule is worse in Yantai (−0.91) and better in Chongqing (+1.06).

## S1. Screen performance

**Validity and tightness** (from R5-e):

- The bound is never below the exact fitted regret, with 0 violations on 6,689 solved cells.
- On the 6,353 solved cells with positive regret, the bound/regret ratio has median 1.26. 40% of these cells are within 10% and 77% within a factor of 2. Hangzhou and Chongqing are looser, with medians 1.85 and 1.58.

**Certification is correct on the fitted law.**

- On all 2,279 certified cells an exact search was run afterwards, and the fitted regret is exactly 0 on every one.
- Against the aligned empirical law, 18 of 2,261 certified cells (0.8%) would change. This is the R4 figure.

**Compute.**

| what | seconds |
|---|---|
| screen on certified cells | 53 |
| exact search the certified cells would have needed (about 6 ms each) | 13 |
| screen on all cells | 34,608 |
| of which, on cells later skipped | 30,258 |
| exact search on searched cells | 2,574 |
| LP on skipped cells | 31 |

- Certification saves no compute: the cells it certifies are tiny (median graph product 3).
- The screen is most expensive on the cells that are then skipped.
- The screen's value is in classification, not speed. It proves that 17% of cells need no change. Its bound also ranks cells: the realised gain is zero or negative for bound ≤ 2 and positive above.
- The cheap LP proposal makes a stronger operational case than the certificate's compute saving.

**Operating curve** (non-skipped cells; realised gain by combined-bound bin):

| bound | realised gain per cell |
|---|---|
| 0 (certified) | 0 |
| ≤ 1 | about −0.1 |
| (1, 2] | −1.16 |
| (2, 5] | +1.22 |
| > 5 | about +3.3 |

- The curve is descriptive only. A rule "change only if bound > 2" is an obvious candidate, but it was not pre-specified and is not tested here.

**Not done.** The retained-plan counts of the simultaneous paired search were not computed: the `skm` run omitted `--simultaneous`, so the `sk_ps_*` columns are empty. S1 does not require them.

## Implications for the manuscript

1. **Reframe around the screen.** Certify, then rank by the bound, then use a cheap proposal (the LP plus the sample certificate) where exact search cannot run. The LP matches exact search on searched cells and extends the gain to skipped cells (0.44% → 0.76% of cost, driven by Yantai).
2. **Headline and its scope.**
   - 0.74 per cell (0.44%) is robust to block bootstraps, speed and response allowance.
   - It scales with the transfer fee.
   - It rests on two cities at p50: Yantai and Jilin.
3. **Withdraw two claims.**
   - Do not claim compute savings from certification.
   - Do not describe the gain as "a minority of large wins".
4. **State the capacity result in each unit separately.**
