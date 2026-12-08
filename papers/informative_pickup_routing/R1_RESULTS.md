# R1 revision experiments (internal review MUST items 1-4), 2026-12-08

Scripts: `r1_lib.py` (shared logic), `run_r1_snapshots.py` (E4 reruns), `run_r1_stats.py` (aggregation), `run_r1_d_corr.py`,
`run_r1_d_e1.py` (independence), `run_r1_e.py` (joint-event ceiling), tests in `test_r1.py` (14 tests incl. `test_phase2.py`).
Outputs: `manuscript_results/r1/` (`r1_tables.md` holds every table in full; CSVs `r1a_*`, `r1b_*`, `r1c_*`, `r1d_*`, `r1e_*`;
per-cell rows in `e4/`, logs in `logs/`). No `.tex` file was edited.

Reproduction (from this directory, `export OPENBLAS_NUM_THREADS=1`, data in `../pickcast/code/data_cache/`):

    python run_r1_snapshots.py --csv ../pickcast/code/data_cache/pickup_$c.csv --city $c --variant dedup --rule --joint \
        --first MM-DD --last MM-DD --output manuscript_results/r1/e4/dedup_${c}_$i.csv      # sh/hz/cq in 3 date splits, yt in 2
    ... --variant orig --rule --joint --day-step 2     # submitted law, every second day
    ... --variant orig --light manuscript_results/phase2/e4/snapshots_$c.csv   # prior-plan realised cost on the archived changed cells only
    ... --variant recent --rule --day-step 3            # law refit on the 28 days before the snapshot day
    ... --variant dedup --time-limit 10 --rule --day-step 4   # Shanghai, 10 s budget
    python run_r1_d_e1.py --city $c ; python run_r1_d_corr.py ; python run_r1_e.py ; python run_r1_stats.py

Compute: roughly 70-90 minutes of wall clock per full E4 variant on 4 cores (the rule and joint-law additions cost about 5 percent; most time is
the original screen and search). Four variants and the E1 pass took about three hours in total.

## 0. Definitions and choices

* **Changed cell** (as in `run_phase2_e4_ci.py`): more than one feasible first visit, combined bound > 1e-9, exact search attempted (complete or
  unfinished), fitted regret > 1e-9, plan changed. **Gain** = realised cost of the prior-mean plan minus that of the searched plan on the snapshot day
  (cost units; positive = searched plan cheaper). **Relative gain** = gain / realised cost of the prior-mean plan (fleet of the snapshot cell).
  Per-cell relative gains are unstable (a few single-route cells have prior cost under 1), so the headline relative number is the
  **ratio of sums** 100 sum(gain)/sum(prior cost); per-cell median and trimmed mean are also given in `r1b_gain_distribution.csv`.
* **De-duplication (R1-a): split, not merge.** The area's count series (training days and the realised day) is divided equally among the pending tasks
  of that area at the snapshot, counted over all couriers of the region (not only the eligible routes), so the loads of an area sum to the area's
  recorded count. Merging tasks into one stop would change the menus and eligibility sets, i.e. everything else in E4; splitting keeps the menus,
  eligibility, staging, costs, replay and exact search untouched. Capacity is re-derived exactly as in E4 (rounded median of the training route load,
  at least 1), now from the de-duplicated loads. Equal shares are the only choice available without volumes.
  Consequence worth knowing: because capacity is imputed from the same loads, de-duplication rescales loads and capacity together and leaves the
  overflow pattern largely unchanged. It therefore removes the double counting but not the by-construction overflow (capacity = median load).
* **Archived vs rerun.** "archive" = the submitted E4 outputs (13,524 cells, 7,938 changed), prior cost added by a cheap rerun of the prior plan only
  (`--light`, identical to the full rerun where both exist). "orig" = full rerun of the submitted law on every second day (rule and joint law).
* **Decision rule (R1-c).** `sec_insights.tex`, procedure steps 3 and 5: compute the regret certificate; if zero keep the prior-mean plan; otherwise
  search, and before changing "evaluate the paired improvement on fresh draws and adopt the change only if its certified lower bound is positive
  (Section search)". Implemented as: certified cell -> keep; else exact plan (search over the full menus, which contains the screened options) as the
  candidate; `paired_certificate` = the paper's Theorem 7 construction restricted to the two plans {prior, candidate}
  (`dispatch_paired_search.solve` enumerates all retained plans and refuses beyond 256, which many cells exceed): deterministic cost difference plus
  paired sample mean of matching values, 2,000 draws, range W = sum of one-row envelope widths of the changing routes, Hoeffding radius
  W sqrt(log(2/0.05)/(2 m)); adopt if estimate minus radius > 0. A "plug-in" variant (radius 0) is also reported.
  **The certificate is a simulation from the fitted laws** (route signals drawn independently from the fitted law with `rng.random` and the law's
  CDFs); it contains no recorded day, and its sample draws never see the snapshot day.
* **Level-drift variant ("recent").** The whole pipeline (screen, search, certificate) is rerun with the law and the median-load capacity fitted on the
  28 days before the snapshot day instead of 05-01..07-31; de-duplicated loads; every third day.
* **Aligned joint law (R1-d).** Expected cost of a plan under the empirical joint law over the 92 training days (all routes' fitted scores on day d),
  by day-by-day matching (`joint_cost`); regret of the prior-mean plan = cost(prior) minus the minimum over plans (exact enumeration per matching
  component up to 4,000 plans, 20,000 for E1; otherwise coordinate descent, a lower bound on regret; `joint_exact` records which). Validated
  in `test_r1.py` against `DispatchMenus.cost` (on product days the two coincide) and against `match_two`.

## 1. R1-a: E4 rerun with de-duplicated loads, and the 10 s budget

Cells = all 13,524 snapshot-design cells (13,506 with more than one feasible first visit); certified = combined price screen zero.
Shares of uncertified cells that are skipped (component state space > 16,384) or unfinished at the time limit are in `r1a_screen_summary.csv`.

| city | cert share archive | cert share dedup | complete exact (archive / dedup) | unfinished (archive / dedup) | skipped (archive / dedup) | changed complete (archive / dedup) | changed unfinished (archive / dedup) |
|---|---|---|---|---|---|---|---|
| Jilin | 44.7% | 45.1% | 1541 / 1537 | 10 / 2 | 2 / 3 | 1420 / 1428 | 3 / 2 |
| Yantai | 23.5% | 25.8% | 1906 / 1855 | 122 / 86 | 181 / 200 | 1841 / 1784 | 58 / 30 |
| Shanghai | 25.0% | 32.3% | 1321 / 1193 | 609 / 522 | 118 / 134 | 1266 / 1147 | 213 / 172 |
| Hangzhou | 23.0% | 23.0% | 1645 / 1676 | 358 / 329 | 165 / 162 | 1571 / 1605 | 154 / 132 |
| Chongqing | 14.5% | 14.3% | 1362 / 1372 | 224 / 194 | 351 / 376 | 1312 / 1310 | 100 / 79 |
| Pooled | 26.6% | 28.6% | 7775 / 7633 | 1323 / 1133 | 817 / 875 | 7410 / 7274 | 528 / 415 |

De-duplication moves the pooled certified share from 26.6% to 28.6% (Shanghai +7 points) and changes the number of changed cells from 7,938 to
7,689. Mean fitted regret (uncertified, searched cells) 2.87 -> 2.64. The unfinished-or-skipped share of uncertified cells in Shanghai is 35.5% in both.

**Shanghai at 10 s** (dedup, every fourth day, 686 cells, same cells as the 2 s run): 223 certified (unchanged), 307 complete at 2 s (all still
complete, same plan), 138 unfinished at 2 s of which 74 finish within 10 s and 64 do not, 18 skipped. Of the 138, 37 changed the plan at 2 s and 84 at
10 s. Over all 686 cells the number of changed cells rises from 318 to 365, mean fitted regret 2.34 -> 2.69 (unfinished cells 1.05 -> 2.19).
Realised: mean gain of changed cells -0.23 (2 s) vs +0.21 (10 s), median -0.038 vs -0.035, loss rate 77.4% vs 77.3%; for the 138 formerly unfinished
cells mean gain -3.96 -> +0.05, median -0.05 -> -0.03, loss 73% -> 75%. The longer budget raises fitted regret and the number of changes but does not
move the realised-day conclusions (a median near zero, three losers in four, mean statistically indistinguishable from zero in Shanghai); the
10 s sample is small (365 changed cells) and its intervals include zero (`r1c_policies.csv`, variant `dedup10`).

## 2. R1-b: distribution of realised gains of the changed cells

Absolute gain (cost units), changed cells, `r1b_gain_distribution.csv` (days resampled, 2,000 draws, seed 0; "trim" = 10% trimmed mean, each tail).

Original E4 outputs (archive, 7,938 cells):

| city | n | share + | share - | median | trim 10% [95% CI] | mean [95% CI] | top 1% share | top 5% share |
|---|---|---|---|---|---|---|---|---|
| Jilin | 1423 | 34.1% | 65.6% | -0.028 | 2.60 [1.05, 4.25] | 4.06 [2.39, 5.78] | 20% | 75% |
| Yantai | 1899 | 29.6% | 70.2% | -0.062 | 2.00 [0.63, 3.47] | 3.59 [1.96, 5.26] | 29% | 99% |
| Shanghai | 1479 | 28.4% | 71.5% | -0.027 | 0.16 [-1.03, 1.50] | 2.49 [0.98, 4.02] | 33% | 132% |
| Hangzhou | 1725 | 25.0% | 75.0% | -0.049 | 0.18 [-1.00, 1.58] | 3.25 [1.30, 5.35] | 39% | 124% |
| Chongqing | 1412 | 31.2% | 68.6% | -0.040 | 2.21 [0.29, 4.42] | 3.10 [0.82, 5.57] | 31% | 104% |
| Pooled | 7938 | 29.5% | 70.4% | -0.040 | 1.39 [0.69, 2.13] | 3.31 [2.42, 4.19] | 31% | 104% |

De-duplicated loads (R1-a, 7,689 cells):

| city | n | share + | share - | median | trim 10% [95% CI] | mean [95% CI] | top 1% share | top 5% share |
|---|---|---|---|---|---|---|---|---|
| Jilin | 1430 | 33.3% | 66.5% | -0.029 | 2.65 [0.87, 4.63] | 3.75 [1.69, 5.92] | 21% | 78% |
| Yantai | 1814 | 31.9% | 68.0% | -0.043 | 2.25 [0.76, 3.89] | 3.76 [1.94, 5.64] | 26% | 87% |
| Shanghai | 1319 | 24.3% | 75.7% | -0.034 | -0.84 [-1.52, 0.28] | 0.59 [-1.01, 2.21] | 122% | 485% |
| Hangzhou | 1737 | 27.5% | 72.4% | -0.035 | 0.96 [-0.40, 2.49] | 4.67 [2.59, 6.64] | 33% | 95% |
| Chongqing | 1389 | 33.0% | 67.0% | -0.025 | 2.61 [1.11, 4.26] | 3.81 [2.06, 5.69] | 25% | 86% |
| Pooled | 7689 | 30.1% | 69.8% | -0.033 | 1.54 [0.88, 2.23] | 3.43 [2.54, 4.30] | 31% | 100% |

(Shares of exactly zero gain: under 0.2% everywhere. Share of total gain "above 100%" means the remaining cells net negative. Mean of the 95% of
cells outside the top 5%: archive -0.146, dedup +0.009, orig-rerun -0.51, recent -1.45.)

Relative to the prior-mean plan's realised cost (ratio of sums, 100 sum(gain)/sum(prior cost); archive vs dedup):

| city | archive | dedup |
|---|---|---|
| Jilin | 1.73% [1.03, 2.45] | 1.69% [0.76, 2.66] |
| Yantai | 0.80% [0.44, 1.18] | 0.86% [0.45, 1.31] |
| Shanghai | 0.18% [0.07, 0.30] | 0.05% [-0.08, 0.17] |
| Hangzhou | 0.27% [0.11, 0.44] | 0.47% [0.26, 0.67] |
| Chongqing | 0.78% [0.20, 1.43] | 0.98% [0.53, 1.47] |
| Pooled | 0.45% [0.33, 0.57] | 0.52% [0.39, 0.65] |

Per-cell relative gain: pooled median -0.007% (archive) and -0.006% (dedup); 10% trimmed mean +0.07% [-0.08, 0.23] and +0.19% [0.04, 0.34]. The
per-cell mean (-2.5%) is dominated by single-route cells with realised cost below 60 and is not a usable summary.
By exact status (pooled, absolute): complete 7,410 cells mean 3.33 [2.44, 4.22], median -0.036, top 5% share 103%; unfinished incumbents 528 cells mean
3.01 [0.30, 5.72], median -0.068, top 5% share 123% (dedup: complete 7,274, 3.49 [2.55, 4.37]; unfinished 415, 2.43 [-0.78, 5.61]).

Reading: de-duplication does not change the picture (pooled mean 3.31 -> 3.43, CI excludes zero in both), Shanghai is the exception (mean 0.59, CI
includes zero, ratio of sums 0.05%). The mean is positive, but 70% of changes lose, the median is slightly negative, and 100% of the total gain is
carried by the top 5% of cells (31% by the top 1%). The 10% trimmed mean is still positive (1.4 to 1.5, interval above zero) because the gain is
carried by the upper third of the distribution, not only by the extreme 1-5%. In relative terms the whole effect is about 0.5% of route cost.

## 3. R1-c: the decision rule on the snapshot cells

Base = cells with more than one feasible first visit (13,506 dedup; 6,730 orig; 4,564 recent). Gain per base cell counts a kept plan as zero.
Variant `dedup_samedays` = dedup restricted to the days of the `recent` run (4,564 cells), for a like-for-like comparison.

dedup (R1-a law), pooled, `r1c_policies.csv`:

| policy | changes (rate of base cells) | gain per base cell [95% CI] | loss rate of changes | median | mean of changes [95% CI] | trim 10% [95% CI] | top 5% share |
|---|---|---|---|---|---|---|---|
| never change | 0 | 0 | | | | | |
| always change to exact (incl. unfinished) | 7,689 (56.9%) | 1.95 [1.45, 2.44] | 69.8% | -0.033 | 3.43 [2.54, 4.30] | 1.54 [0.88, 2.23] | 100% |
| always change, complete exact only | 7,274 (53.9%) | 1.88 [1.37, 2.35] | 69.8% | -0.032 | 3.49 [2.55, 4.37] | 1.56 [0.84, 2.26] | 98% |
| rule: certified lower bound > 0 | 7,168 (53.1%) | 1.93 [1.45, 2.42] | 69.7% | -0.034 | 3.64 [2.73, 4.56] | 1.77 [1.01, 2.53] | 94% |
| rule: plug-in estimate > 0 | 7,663 (56.7%) | 1.93 [1.43, 2.41] | 69.9% | -0.033 | 3.40 [2.51, 4.27] | 1.53 [0.86, 2.22] | 100% |
| changes the rule avoids | 521 (3.9%) | | 72.2% | -0.026 | 0.52 | | |

orig (submitted law, every second day): always 3,983 changes (59.2%), gain per cell 1.70 [1.04, 2.34], loss 72.4%, median -0.043; rule 3,760
changes (55.9%), 1.77 [1.16, 2.39], loss 72.4%, median -0.044; avoided 223 changes (3.3%), mean gain of those -2.21.
recent (28-day refit, every third day): always 2,592 changes (56.8%), 0.985 [0.02, 1.97], loss 69.9%, median -0.040, mean of changes 1.73
[0.04, 3.50], 10% trimmed 0.82 [-0.52, 2.21]; complete only 0.81 [-0.13, 1.77]; rule 2,425 changes (53.1%), 0.977 [0.08, 1.92], loss 70.0%.
dedup on the same days: always 2.63 [1.85, 3.38], rule 2.58 [1.79, 3.32].

Per city (dedup, always / rule gain per base cell): Jilin 1.91 / 1.90; Yantai 2.36 / 2.46; Shanghai 0.29 [-0.49, 1.07] / 0.35 [-0.41, 1.12];
Hangzhou 2.88 / 2.78; Chongqing 2.33 / 2.16 (all in `r1c_policies.csv`).

Findings.
1. The rule as written changes the plan in 53% of all multi-option cells; of the cells the exact search would change, the certificate approves 93%
   (dedup 7,168 of 7,689; orig 94.4%; recent 93.6%). The Hoeffding range W has median 14 (mean 20.5) and the radius at m = 2,000 draws has median 0.43,
   small next to fitted gains of mean 2.6, so the lower bound is positive whenever the fitted law says the plan is better. This is by construction:
   the certificate is a simulation from the same fitted law that produced the plan; it cannot see the law being wrong.
2. Realised effect of the rule: loss rate 69.7% (always: 69.8%), median -0.034, and the 521 changes it avoids lose in 72% of cases (no selectivity);
   gain per base cell 1.93 vs 1.95 for always-change. The rule is statistically the same policy as "always change to exact", and both beat
   "never change" in the mean (CI above zero in dedup and orig) because of the heavy upper tail.
3. Level drift matters: with the law refit on the 28 days before the snapshot day, gain per base cell falls from 2.63 to 0.99 on the same days, the interval
   for the complete-exact-only policy includes zero, and the 10% trimmed mean interval includes zero; loss rates stay at 70%. Calibration drift
   (+17%, +31% means in two cities, esm_lade) is therefore not harmless for the realised-day result.
4. Diagnostic, post hoc (not a tuned rule; `r1c_gain_by_fitted_regret.csv`): realised mean gain rises with the fitted regret: dedup quintiles of
   fitted regret (0-0.58, -1.56, -2.93, -4.97, -29.3) give mean realised gains 0.13, 0.72, 4.20, 2.32, 9.76 and loss rates 73%, 78%, 70%, 70%, 58%.
   Nearly all of the mean gain sits in the top fitted-regret quintile; the bottom two quintiles are worth about zero. A materiality threshold would
   remove most of the pointless changes, but no such threshold is in the paper and none was tuned here.

## 4. R1-d: independence

**What the screen uses.** `DispatchMenus` draws each route's signal from its own marginal law and treats routes as independent (product law). Within a
route the stops' areas are day-aligned (needed for the route load). The day-aligned joint law across routes enters only the replay (E1 `select_aligned`
chooses its plan under the aligned law; the E4 holdout is one real day). So the certified shares and exact regrets of E1 and E4 are for the product law.

(i) Cross-area correlation of daily morning counts, training window, within the six regions of each city (areas with mean count at least 1;
`r1d_area_correlation.csv`; day-of-week means removed in the last column):

| city | pairs | median corr | mean | share > 0.3 | share > 0.5 | median, dow removed |
|---|---|---|---|---|---|---|
| Jilin | 1,330 | 0.37 | 0.37 | 72% | 15% | 0.39 |
| Yantai | 12,201 | 0.08 | 0.08 | 5% | 0.2% | 0.08 |
| Shanghai | 12,542 | 0.58 | 0.57 | 97% | 73% | 0.60 |
| Hangzhou | 20,540 | 0.03 | 0.04 | 4% | 0.5% | 0.04 |
| Chongqing | 8,784 | 0.05 | 0.05 | 2% | 0.1% | 0.05 |

Dependence is strong in Jilin and Shanghai and negligible in the other three. Median pairwise correlation of training route loads in E1 instances
(`median_route_load_corr` in `r1d_e1_flips.csv`): Jilin 0.60, Yantai 0.35, Shanghai 0.87, Hangzhou 0.32, Chongqing 0.27.

(ii) E1 workload menus (600 settings, `r1d_e1_flips.csv`; joint regrets exact in all 600): independent-law certified 240 (40.0%, reproduces the paper);
under the aligned joint law the prior-mean plan has zero regret in 297 (49.5%). **Certificates that flip: 6 of 240 (2.5%)** certified under the product
law but with positive joint-law regret (3 Shanghai, 3 Hangzhou; mean 0.001, max 0.051 cost units). In the other direction 63 of 360 uncertified settings have zero
joint-law regret (prior is optimal under the aligned law). Mean exact regret 0.842 (independent) vs 0.721 (aligned); in 6 uncertified settings
the joint regret exceeds the independent combined bound (the bound does not carry over).

E4 snapshot cells (`r1d_e4_flips.csv`; joint regrets exact for 80% of cells, coordinate-descent lower bounds for the rest, 57% exact in Chongqing).
dedup, 13,506 cells: certified 3,865 (28.6%); **certified but positive joint regret: 14 (0.36%)**, mean 0.0003, max 0.33; uncertified 9,641 of which 497 (5.2%)
have zero joint-law regret; joint-law regret is zero in 32.2% of cells vs certified 28.6%; the combined bound is exceeded by the joint-law
regret in 90 uncertified cells (0.9%). Over the cells where the exact search ran, the mean regret is 2.64 (independent) vs 2.60 (joint), correlation 0.89.
orig (6,730 cells): certified 1,749 (26.0%), flips 5 (max 1.26), uncertified-but-joint-zero 266, bound exceeded 50. By city (dedup) flips: Jilin 4, Yantai 5, Shanghai 2,
Hangzhou 0, Chongqing 3.

Reading: the product-law screen is a good approximation of the aligned-law regret on this workload (aggregate regrets within 1.5% (E4) to 14% (E1), correlation 0.87-0.89,
under 3% of certificates flip, always with a small regret), but it is not a certificate for the aligned law and a few uncertified cells are in fact
certified under it. State it as an approximation, not as a guarantee, and report the 2.5% / 0.4% flip rates.

## 5. R1-e: joint-event ceiling (`r1e_joint_ceiling.md`, no new run)

Headline cell = both ends, 8-minute response, 4 standbys (1,104 snapshots per city). "Base" = bays chosen greedily near each snapshot's own first stops.

| city | base | random bays (3 seeds) | depot | base share | random share |
|---|---|---|---|---|---|
| Jilin | 60 | 52-72 | 0 | 5.4% | 4.7-6.5% |
| Yantai | 353 | 43-147 | 0 | 32.0% | 3.9-13.3% |
| Shanghai | 266 | 14-53 | 0 | 24.1% | 1.3-4.8% |
| Hangzhou | 313 | 0-0 | 0 | 28.4% | 0.0% |
| Chongqing | 249 | 117-171 | 0 | 22.6% | 10.6-15.5% |

Summed over the eight design cells: base 270 / 2,077 / 1,032 / 1,731 / 931 (pooled 6,041); random bays pooled 2,261 / 2,227 / 2,154; depot 0
everywhere. The 23-32% of the abstract is the base column for the four non-Jilin cities (22.6-32.0%); under random bays the same cell gives 0-15.5%
(1.3-15.5% outside Hangzhou, 0 in Hangzhou), so base is a ceiling and the random-bay range sits beside it.

## 6. What changes relative to the submitted text

* E4 mean 3.31 [2.44, 4.16] stays valid as arithmetic but must be accompanied by: median -0.04, 70% of changes lose, top 5% of cells carry 104%
  of the total (top 1%: 31%), the other 95% average -0.15 (dedup +0.01), 10% trimmed mean 1.39 [0.69, 2.13], relative gain 0.45% of route cost
  [0.33, 0.57] (ratio of sums). With de-duplicated loads: 3.43 [2.54, 4.30], 0.52% [0.39, 0.65]; Shanghai not different from zero.
* 528 of the 7,938 changed cells are unfinished incumbents (not the exact plan; 6.7%); the ESM sentence that unfinished cells are not counted as
  improvable is wrong (they are counted). Complete-only mean 3.33 [2.44, 4.22]. A 10 s budget on Shanghai raises changed cells and fitted regret but leaves the realised result (median, loss rate, mean near 0) unchanged.
* "Paired holdout certificate" is a simulation from the fitted laws; as implemented it approves 93% of the proposed changes and changes nothing
  about the realised loss rate (70%). The rule is untested out of sample beyond what is reported in section 3. Level drift (28-day refit) cuts the gain
  per decision to about 0.99 [0.02, 1.97] versus 2.63 on the same days.
* Independence: state that the screen is the product-of-marginals law; training cross-area correlation is large only in Jilin (median 0.37) and
  Shanghai (0.58); aligned-law regret differs by 2.5% (E1) and 0.4% (E4) of certificates; the screen is an approximation under the aligned law.
* Joint-event ceiling: quote base 5.4/32.0/24.1/28.4/22.6% together with random-bay shares 4.7-6.5 / 3.9-13.3 / 1.3-4.8 / 0 / 10.6-15.5% and depot 0.

## 7. Verdict (does changing the first visit pay on realised days?)

On the data we have, only weakly and only on average. In the recorded workload with assumed standbys and an imputed capacity, switching from the
prior-mean plan to the searched plan raises realised cost-savings by about 0.5% of route cost on average (3.3 to 3.4 cost units per changed cell, day-cluster
interval excluding zero, surviving de-duplication of loads and a 10 s search budget), but three of four individual changes lose, the median change is
slightly negative, and the whole average is carried by the upper tail (the top 5% of cells account for 100% of the gain, the rest net to about zero, and for
Shanghai the mean is not distinguishable from zero). The decision rule printed in the paper does not protect against this: its sample certificate is a simulation
from the fitted law, approves 93% of proposed changes and leaves the loss rate at 70%, and when the law is refit on the preceding four weeks the average gain per decision
falls by more than half with an interval barely above zero. The product-of-marginals screen is a close approximation to the aligned-law regret (under 3%
of certificates flip, with small regret), so independence is not what undermines the result. The honest statement is: changing the first visit pays
in aggregate when the fitted gain is large (top fitted-regret quintile, mean 9.8) and is worth about nothing otherwise; the evidence is one realised day per cell,
under assumed standby sites, speeds, fees and an imputed capacity, and does not establish a field saving.

## Reproduction

* `check_phase2_reproduce.py` after the only change to existing code (`run_operational_replay.evaluate` now also returns `training` in `extras`):
  ALL IDENTICAL (audit, dispatch, five operational replays); `python -m pytest test_r1.py test_phase2.py -q`: 14 passed.
* The `orig` rerun (6,744 cells, every second day) against the archived E4: 6,650 identical in (status, changed, gain); the 94 differences are
  cells whose 2 s exact search finishes or not depending on machine load (53 complete, 41 unfinished in the archive). The `--light` pass
  reproduces prior cost to 0 on the overlap and covers all 7,938 archived changed cells.
* The R1-d E1 pass reproduces the archived E1 screen counts (240 of 600 certified, 308 improvable).
