# Round-2 revision experiments (R2-a … R2-e), 2026-12-08

Responds to the round-2 internal review (`reviews/internal_review_round2_2026-12-08.md`).
Code: `r2_lib.py`, `run_r2_snapshots.py`, `run_r2_all.sh`, `run_r2_chain.sh`,
`run_r2_stats.py`; tests `test_r2.py` (leakage asserts). Raw per-cell output in
`manuscript_results/r2/e4/`, all tables in `manuscript_results/r2/r2_tables.md`
(CSV copies beside it). Statistics: day-cluster bootstrap (2000 resamples, seed 0);
"gain per base cell" averages over every multi-option cell with never-change = 0;
"% of cost" is a ratio of sums against the prior-mean plan's route cost.

Reproducibility: `check_phase2_reproduce.py` reports ALL IDENTICAL;
`pytest test_phase2.py test_r1.py test_r2.py` 22 passed.

## R2-a  Signal construct (known pending load + next-hour bookings; median flag; capacity p50)

All 92 snapshot days, 13,506 multi-option cells.

| | R1-a (whole-morning count) | R2-a |
|---|---|---|
| certified share | 28.6% | 19.5% |
| changed cells | 7,689 | 7,126 |
| mean gain per changed cell | 3.43 [2.54, 4.30] | 1.96 [1.22, 2.76] |
| % of prior cost (changed cells) | 0.52% | 0.96% [0.60, 1.35] |
| median gain | −0.033 | −0.035 |
| among \|gain\| > 1: wins / losses | 48% / 52% | 55% / 45% |
| top-5% share of total gain | 100% | 149% |

Jilin is null under R2-a (−0.01 [−1.48, 1.47]); the other four cities are positive.
Most changed cells move cost by less than 0.1 (43%); the mean comes from the large
moves, which are now win-heavy rather than loss-heavy.

## R2-b  Capacity sweep (every second snapshot day, 6,730 cells)

| capacity | overflow freq. | certified | gain per base cell | % of cost |
|---|---|---|---|---|
| p50 | 43% | 19% | 0.77 [0.20, 1.34] | 0.36 [0.10, 0.62] |
| p75 | 21% | 17% | **1.45 [0.74, 2.13]** | **1.26 [0.64, 1.83]** |
| p90 | 9% | 39% | 0.16 [−0.22, 0.58] | 0.29 [−0.40, 0.99] |
| uncapacitated | 0% | 100% | 0 (exact) | 0 |

The value of the first visit is non-monotone in capacity: zero when capacity
never binds (sanity check — the screen certifies every cell), largest at
intermediate tightness (p75: positive point estimate in all five cities, CI excludes 0 in three),
and fading again when overflow is so frequent that the plan pays emergency cost
whatever it learns (p50). This is the main new finding.

## R2-c  Searched vs recorded courier vs prior-mean plan (all days)

Recorded first pickup lies in the menu for 79.7% of routes.

| per base cell | mean [95% CI] | % of cost |
|---|---|---|
| searched plan | +1.03 [0.64, 1.46] | 0.48% |
| recorded courier | −1.27 [−1.84, −0.64] | −0.59% |
| searched − recorded | +2.30 [1.73, 2.88] | |
| strict (all-known cells only): searched | +0.74 [−0.02, 1.48] | |
| strict: searched − recorded | +3.02 [2.07, 3.93] | |

Where the courier's recorded first visit differs from the prior-mean choice it
wins in only 24% of cells (mean −2.73). Couriers' habitual order is worse than
the prior-mean plan; the searched plan beats both.

## R2-d  Out-of-sample decision rule (tune 08-01..09-24, test 09-25..10-31)

- Pooled tuning picks τ = 0 (always change when the menu's optimum differs); every
  positive τ lowers tuning gain monotonically.
- Test days: always-change +1.03 [0.27, 1.80] per base cell (0.49% of cost); the
  per-city τ rule +1.06, difference vs always-change +0.03 [−0.27, 0.35].
- Aligned empirical joint law instead of product-of-marginals: +1.20 [0.34, 2.11]
  on test days, difference +0.17 [−0.34, 0.73] — no detectable improvement.

Conclusion: the fitted regret does not rank which changes will pay; a threshold
rule adds nothing out of sample. The regret certificate is useful as a *screen*
(where nothing can be gained), not as a per-case selector. Drop the threshold
rule from the contributions.

## R2-e  Refitting the demand law (every second day; capacity from fixed window)

| law | gain per base cell | paired diff vs fixed 92 d |
|---|---|---|
| fixed 05-01..07-31 | 0.77 [0.20, 1.34] | — |
| rolling 92 d | 0.66 [0.16, 1.14] | −0.11 [−0.67, 0.47] |
| rolling 28 d | 0.60 [0.05, 1.18] | −0.17 [−0.84, 0.54] |

No detectable drift effect under the R2 construct; the R1 statement "a 4-week
refit halves the gain" does not survive and must be removed.

## Answer to the title question (revised)

Planning the first visit as a probe pays on recorded Cainiao pickups only when
(i) the route is searched rather than left to the courier's habit and
(ii) vehicle capacity is tight enough to bind sometimes but not always. At
intermediate capacity it saves about 1.3% of route cost on average; at very
tight or loose capacity the gain vanishes. Individual gains cannot be picked
out in advance: the fitted regret certifies where nothing can be gained but does
not predict which changes win.
