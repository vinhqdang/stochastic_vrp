# R3 results (2026-12-09)

Experiments answering the round-3 internal review
(`reviews/internal_review_round3_2026-12-09.md`). Tables:
`manuscript_results/r3/r3_tables.md`; CSVs in the same directory; raw cell
files in `manuscript_results/r3/e4/` (`h20*` = window [t, t+20), `p30`/`p40` =
H = 60 at the new capacity levels). The H = 60 levels p50/p75/p90/uncap are
the R2 files in `manuscript_results/r2/e4/`.

Reproduce:

    OUTDIR=manuscript_results/r3 ./run_r3_chain.sh     # ~11 h on 4 cores, resumable via .done markers
    python run_r3_stats.py                              # tables + CSVs
    python run_r3_stats.py --r2-test                    # reproduces R2: 0.771 / 1.448 / 0.161

Checks run on 2026-12-09: `check_phase2_reproduce.py` ALL IDENTICAL;
`pytest test_phase2.py test_r1.py test_r2.py` 25 passed.

Statistics as in R2: day-cluster bootstrap (2000 resamples, seed 0),
gain per base cell (never-change = 0), ratio of sums as % of prior cost,
paired contrasts on common cells, Holm across the five cities within a level.

Coverage: the H20 p50 headline uses all snapshot days (13,506 base cells);
the capacity variants (p30, p40, p75, p90, uncap at both horizons) use every
second day (6,730 common cells), as in R2-e.

## R3-a. Dispatch-time information only (H = 20, p50)

| | value |
|---|---|
| base cells | 13,506 |
| certified (prior-mean plan provably optimal) | 16.7% |
| skipped (menu product > 16,384) | 28.0% (Shanghai 50.5%, Chongqing 44.7%) |
| searched gain per base cell | **0.74 [0.41, 1.11] = 0.44% [0.24, 0.66] of prior cost** |
| changed cells | 50.3%; mean gain 1.48 [0.81, 2.22], 1.11% |
| changes with \|gain\| > 1 | 2,261; 58% wins |
| realised / fitted regret | 0.53 |

By city (gain per base cell): Jilin 1.09 [0.12, 2.12], Yantai 1.93 [1.11, 2.73],
Shanghai 0.44 [−0.20, 1.11], Hangzhou 0.49 [−0.42, 1.43], Chongqing −0.51 [−1.33, 0.36].

**H20 minus H60, paired on the same cells:** pooled −0.29 [−0.77, 0.22], p = 0.26.
The only significant city is Chongqing, −1.99 [−3.07, −0.84]. In Jilin H20 is
*better* (+1.10, p = 0.09).
**Reading:** the information available at the dispatch epoch alone gives
the gain. A 60-minute look-ahead does not add a detectable amount except in
Chongqing, so H20 is the honest headline construct (no look-ahead).

## R3-b. Capacity family

Pooled gain per base cell on common cells (H20 / H60), with overflow frequency:

| level | overflow H20 | gain H20 | overflow H60 | gain H60 |
|---|---|---|---|---|
| p30 | 0.44 | 0.43 [−0.01, 0.85] | 0.58 | 1.13 [0.66, 1.66] |
| p40 | 0.41 | 0.33 [−0.13, 0.77] | 0.51 | 0.92 [0.40, 1.46] |
| p50 | 0.36 | 0.28 [−0.21, 0.76] | 0.43 | 0.77 [0.20, 1.34] |
| p75 | 0.18 | 1.07 [0.51, 1.63] | 0.21 | 1.45 [0.74, 2.13] |
| p90 | 0.08 | 0.51 [0.00, 1.03] | 0.09 | 0.16 [−0.22, 0.58] |
| uncap | 0 | 0 (all certified) | 0 | 0 |

Adjacent paired contrasts (cost units per base cell):

- p75 − p50: H20 +0.79 [0.19, 1.42], p = 0.01; H60 +0.68 [−0.15, 1.54], p = 0.11.
- p90 − p75: H20 −0.56 [−1.09, 0.07], p = 0.09; H60 −1.29 [−2.04, −0.49], p = 0.003.
- p30 vs p40 vs p50: no adjacent contrast is significant at either horizon.

On common *searched* cells the pattern is the same: H20 p75 1.22 [0.51, 1.88];
H60 p75 1.56 [0.74, 2.32].

**Per-city peaks** (level with the largest point estimate):

- H20: p75 in Jilin, Shanghai, Hangzhou and Yantai (Yantai nearly flat from p30 to p75); p90 in Chongqing.
- H60: p75 in Jilin and Hangzhou; p40 in Yantai (flat) and Shanghai; p50 in Chongqing.

After Holm only a few city×level cells are individually significant:

- H20: Yantai p75.
- H60: Yantai p30–p50, Shanghai p40, Jilin p75.

**Reading:**

- Gains vanish without a binding capacity.
- Gains are largest, on the pooled scale, where capacity binds on roughly one route in five (overflow 0.18–0.21).
- The p75 bump is significant against p50 only at H20 and is not a universal per-city peak.
- The supportable claim is "worth most when capacity binds moderately; little or nothing when it never binds". "Peaks at p75" is not supportable.

## R3-c. Comparators and decomposition (H20, p50, all days)

Gain per base cell against the prior-mean plan:

| plan | gain vs prior | % of prior cost |
|---|---|---|
| searched (exact over menus) | +0.74 [0.41, 1.11] | +0.44 |
| recorded courier order | −0.54 [−1.05, −0.01] | −0.32 |
| EDD (earliest-deadline first visit) | −0.41 [−0.91, 0.11] | −0.24 |

- EDD chooses a different first visit from the prior-mean plan on 49% of routes (90% of cells have at least one difference).
- Savings of searched over the practical rules:
  - over the recorded order: 1.29 [0.72, 1.88] = 0.76% [0.42, 1.11];
  - over EDD: 1.15 [0.59, 1.74] = 0.68% [0.35, 1.04].
- These are positive in every city. CIs exclude 0 for the recorded order in Jilin, Yantai and Chongqing, and for EDD in Jilin and Yantai.
- Chongqing: searched does not beat prior (−0.51), but the recorded order is much worse than either (−2.28).

**Reading:** the value over practice comes mainly from optimising at all.
Planning on prior means already beats the recorded order. The informative
search adds about the same again in Jilin and Yantai and nothing reliable
elsewhere.

## R3-d. Out-of-sample decision rule and joint law (H20)

Chronological split: tuning on 08-01..09-24, testing on 09-25..10-31.

**Pooled certificate threshold** τ = 2.10 (median fitted regret of changed tuning cells). On the test days:

- rule: 1.02 [0.58, 1.48] per base cell;
- always-change: 1.00 [0.44, 1.56];
- difference: +0.02 [−0.29, 0.35], with the rule making 47% fewer changes.

**Per-city τ** is no better: −0.12 [−0.55, 0.29] against always-change.
The threshold rule does not add expected value. Its value is that it makes
half as many changes for the same gain.

**Aligned empirical joint law** (expected cost over day-matched training
days instead of the product of marginals), always-change, compared with the
product-law searched plan:

- all days: +0.50 [0.09, 0.89];
- test days: +0.68 [0.19, 1.16];
- the gain is concentrated in Yantai (+1.60 [0.77, 2.40]);
- about 72% of joint-law changes still lose individually.

This confirms the R2 finding that cross-area dependence is real but
city-specific.

## What changes in the manuscript

1. **Headline construct:** H = 20, using dispatch-time information only. Report 0.74 [0.41, 1.11] (0.44%), state that H60 is not detectably better, and give the Chongqing exception.
2. **Capacity:** use paired contrasts and common searched cells, with per-city peaks and Holm. Wording: "largest when capacity binds moderately (≈ 20% overflow), zero when it never binds". Drop "peaks at p75".
3. **Comparators:** add the decomposition recorded → prior → searched and EDD → searched. Searched beats practice by 0.7–0.8% of cost.
4. **Rule:** use the out-of-sample τ: same value, half the changes.
5. **Framing:** "When is it worth optimising the first visit?" Answer:
   - when capacity binds moderately;
   - in cities where areas' pickup volumes are informative (Jilin, Yantai);
   - not reliably in the dense megacities, where most instances are too large to search within the time limit.
