# Internal referee report, round 7: OR Spectrum special issue "Data-Driven Optimization"

Date: 2026-12-11. Read-only review of `submission_orsp/` as built at 07:08 UTC on 2026-12-11: `ipr_orsp.pdf` (30 pp; text pp. 1-28, with the whole of "Statements and Declarations" on p. 28; references pp. 29-30), `ESM_1.pdf` (52 pp), `cover_letter.pdf` (1 p, dated 11 December 2026), against `reviews/internal_review_round6_2026-12-11.md`, `R6_RESULTS.md`, `R5_RESULTS.md`, `manuscript_results/r6/r6_tables.md` and the `r6_*.csv` files, `manuscript_results/r5/r5b_tables.md` and the `r5*.csv` files, `submission_orsp/r2..r6_numbers.txt`, `ORSP_GUIDELINES.md`, `svrpspd_wdro/core/costs.py` and `run_route_menus.py`. DOIs were checked against Crossref. Nothing was edited or committed. Paths are relative to `submission_orsp/` unless marked `R:` (= `papers/informative_pickup_routing/`).

## 1. Recommendation

**MINOR REVISION (light).** Round 6's three structural problems are fixed in substance. The abstract, introduction, Section 7.2 and Section 8.3 now say plainly that the bound "certifies but does not save time" and recommend exact search on small cells plus the LP proposal on large cells with no bound computation (Table 2, pipeline (v)). The sensitivity analysis now has ten one-at-a-time variants, including random bays, emergency fee (20, 80) and price per km, plus the standby-count and window-design split. "Stable" is gone from the whole package; the replacement ("same sign, size varies by a factor of about three", "an absence of detected change and not stability") is supported by the CSVs. The abstract's proposal sentences now carry the non-equivalence, the Yantai-only and the 70%-lose caveats. Every number I could trace in the main text matches its source (35 spot checks, section 3), apart from two cosmetic mismatches.

What stands between this and "submit" are three issues, all concerning the new timing and pipeline material that carries the paper's recommendation. None needs a new simulation campaign.

1. **M1.** The headline timing figures (34,608 s for "the bound", "14 times as long") time more than the bound: the measured interval in `run_r2_snapshots.py` also contains the graph audit (including the menu product that Table 2 declares "free") and three bound variants.
2. **M2.** Table 2 mislabels pipeline (ii) ("Bound on all" but the bound is computed on small cells only: 6,956 s, not about 37,200 s), and pipelines (iii) and (iv) are not measurements for the 2,279 certified cells (LP not run there; gain set to zero, time imputed), which is not disclosed. The comparison "(iv) is 0.04 pp lower, intervals overlap almost completely" is partly an artefact.
3. **M3.** The recommendation of the proposal on large cells (Sec. 7.4 last sentence, 8.1, 8.3) and the 0.76% figure are given without the caveats that the abstract and Sec. 7.4 apply: not pre-specified, Yantai only, 70% of proposals lose, non-equivalence interval -22% to +7%. In addition, "adds 0.55 per cell" in the abstract and Sec. 1 is easily read as per skipped cell (it is per cell of the pooled 13,506; per skipped cell the gain is 1.95).

Likely outcome at OR Spectrum: unchanged from round 6 (about 25% minor revision, 40% major, 35% reject); the dominant risk is scope and contribution, not errors (section 6).

## 2. Status of the round-6 items

### MUST items

| # | Round-6 item | Status | Evidence and residual |
|---|---|---|---|
| M1 | "Screen first" contradicted by the paper's own timing | **Resolved in wording; measurement scope open (new M1/M2)** | Abstract: "on these data they take longer to compute than the exact search they precede, so they certify but do not save time" (`ipr_orsp.tex:17`). Sec. 1 (`sec_intro.tex:9`): "a certificate and a diagnostic, not a time saver ... we do not recommend a screen-first workflow". Sec. 5 intro, Sec. 7.2 "What the bound is worth" (`sec_evidence.tex:19`), Table 2, Sec. 8.1 (`sec_discussion.tex:7`), 8.3 (`sec_discussion.tex:17`) and the cover letter agree. "Screen first" is gone; the title has no "screen". "Show when stochastic search is unnecessary" is replaced (`sec_intro.tex` related work: "the stochastic problem need not be solved"; `sec_intro.tex` method paragraph: "unnecessary for that cell" is still unqualified by "under the fitted law"; see N6). Residual: what is timed (new M1), and Table 2 labels and imputations (new M2). |
| M2 | Sensitivity omits bay placement, emergency cost, per-km price, standby count, design; "stable" | **Resolved** | Table 5 (p. 23) has ten variants; the three new ones come from `R: manuscript_results/r6/` and match (section 3, items 7-10). Standby/design split in prose p. 23-24 with all four combinations and three contrasts, matching `r6_numbers.txt` ("split ..."). Sec. 8.2 no longer says standbys are not varied. "Stable" appears nowhere (grep of main, ESM, cover letter); p. 23 says "so this is an absence of detected change and not stability". Residual (S3 below): the per-km variant only doubles (no halving), the dispatch fee and the reference cost 8 are only varied through the transfer charge, and random bays is the only placement alternative in the main text (k-means is in ESM Table S11, audit only). |
| M3 | Abstract's last two proposal claims drop caveats | **Mostly resolved in the abstract; not in 8.1/8.3 (new M3)** | Abstract now reads "Where both run, the proposal is not detectably different from exact search; on the 28 percent of cells beyond exact search it adds 0.55 per cell [0.19, 0.89], entirely from Yantai, in runs not pre-specified, with 70 percent of proposals losing." "Recovers 92 percent" is gone everywhere. Sec. 7.4 gives the -22% to +7% interval and says "not an equivalence result". Residual: ambiguity of "0.55 per cell" and absence of the caveats at the recommendation (new M3, S1). |

### SHOULD items

| # | Status | Evidence and residual |
|---|---|---|
| S1 One interval per number; p90 block caveat | **Resolved in the main text, one residue** | The headline reads 0.74 [0.39, 1.09] / 0.44 [0.23, 0.65] (10,000 resamples) in Tables 2-6 and the abstract; the weekly-block interval is in Table 2 and 5 and in the capacity paragraph ("0.43 [0.09, 0.76] at the 90th percentile, where the weekly-block interval [-0.01, 0.88] includes zero"; also in Sec. 1). Residue: Sec. 7.3 states "10,000 resamples, seed 0" for all intervals, but the recorded-courier, EDD, threshold-rule, joint-law and rolling-refit intervals come from the 2,000-resample run (`r3_numbers.txt`); only the H = 20 minus H = 60 sentence and the Table S23 parenthesis say so (new S2). |
| S2 Table 3: intervals, test the ranking claim | **Resolved** | Table 3 has 10,000-resample day intervals and loss shares (matches `r6_c_operating_curve.csv`), Spearman -0.09 [-0.13, -0.06], "does not rank cells", the bound > 2 rule on 55 tuning / 37 test days (+0.17 [-0.09, 0.42], p = 0.19; 51% vs 71% of cells changed), "bins not specified in advance". "Rank" is gone from the abstract. Not done: comparison with a rule based on menu size or fitted regret alone (acceptable; the paper no longer claims ranking). |
| S3 "Stable"; percentages tied to the charge | **Resolved** | "All percentages are quoted at the default transfer charge 5" (`sec_evidence.tex:45`); abstract and conclusion say "at the default transfer charge"; the dependence on the fee is in Table 5 (0.31, 0.44, 0.72%). Charges 0 and 20 not added (optional). |
| S4 History vestiges, round-numbered file names | **Mostly resolved** | Main text and cover letter: no "round", "R5", "every second day", "superseded", file names or `.py/.csv` names (grep of the PDF text; only the data file names of the Data availability paragraph remain, which is intended). ESM: the sentences "the H = 60 family was run on every second day", "can reverse a capacity pattern" and "the code is in the directory of the working manuscript" are gone. Residue: ESM p. 40 caption of Table S36 names the working file `r4b_trimmed.csv` (`esm_snapshot.tex:206`); ESM S17.2 (Table S57) says the rolling refit uses "a systematic half of the snapshot days (6,730 cells, every other day)" while the main text (`sec_evidence.tex:85`) quotes the two refit differences without saying that they come from half of the days (new S6); the uploaded LaTeX source still contains `\input{tab_r6_pipes}` style names and labels `tab:r5-*`, `sec:r3-*` (invisible in the PDF; NICE). `README.md` says "abstract (244 words)"; it is 248 (n1). |
| S5 Conclusion sentence | **Resolved** | `sec_discussion.tex:17`: "the searched plan costs 0.76% less than the recorded courier order (2.76% in the subset where every recorded first pickup is in the menu) and 0.68% less than the earliest-deadline first visit". It still omits "filled comparator" and the 20.3% out-of-menu share (n2). |
| S6 Citations | **Largely resolved** | Holm 1979 [19], Cameron-Gelbach-Miller 2008 [10], Mak-Morton-Wood 1999 [23] added and used in the text. Not added: Kunsch 1989 for the block bootstrap, Escudero et al. 2007 / Maggioni-Wallace 2012 for VSS bounds (optional; N9). All 48 `.bib` DOIs resolve in Crossref to the stated title, year, journal, volume and pages (section 5). |
| S7 Repetition and page limit | **Resolved** | Text ends on p. 28 including all declarations; Sec. 8.1 cut to one paragraph. "Carried by two of five cities" still occurs five times (abstract, Sec. 1 twice, 7.3, 8.1, 8.2, 8.3) but the sections are shorter. |
| S8 Monetary inputs in Sec. 3.3 | **Resolved and correct** | `sec_data.tex:17`: km 0.10; reference cost 8 (5 + 3, no retainer); edge charge 5 + 0.10 per extra km; emergency callout 40, breach 10, 1.5 per later customer, 0.10-per-km detour. Matches `svrpspd_wdro/core/costs.py` (`c_km` 0.10, `F_ho` 5, `c_transfer` 3, `F_emg` 40, `p_breach` 10, `p_late` 1.5; `LastMileCosts(F_standby=0)` is what `run_r2_snapshots.py:379` constructs), `run_route_menus.py:73-77` (`fee = F_emg + p_breach + p_late*(len(suffix)-index)`, detour at `c_km`) and `run_route_menus.py:133-135` (`handoff_cost(0)` = 8), and `run_r2_snapshots.py:236` (`transfer_fee + c_km*(...)` for the edge charge). One nuance: `p_late*(len(suffix)-index)` counts the breached stop itself among the "later" customers (for the last stop it charges 1.5), whereas `costs.py::emergency_cost` uses `m-(k+1)`; the sentence "1.5 for each customer served later" is slightly narrower than the code (N10). The unused `s_ho`/`s_emg` surcharges are not part of the snapshot model, which is consistent with the text. |

### Round-6 COULD items and number mismatches

| Item | Status |
|---|---|
| C1 main-text figure | Not done; no main-text figure (acceptable). |
| C2 reconcile counts | **Done in the text**: 2,261 vs 2,279 explained on p. 19 ("Of these rows 2,261 are base cells ... the other 18 have no route with a choice"); "97 routes (the 96 routes ... plus one fixed route)" explained on p. 18 (the "232" in the PDF text is 2^32, a superscript lost by text extraction; the source says `$2^{32}$`); 85.9% printed as "55.4% ... 30.5%, together 85.9%". |
| C3 define "cell" and "cost unit" in the abstract | Partly: "results are in model cost units" is in; "cell" is still undefined in the abstract (N8). |
| C4 "92 days" in the captions of Tables 3, 7 | **Done** (Table 3 caption). |
| Round-6 number mismatch: Table 9/text 1.80 vs 1.81 | **Fixed**: Table 6 and text both 1.80. (`R5_RESULTS.md:103` still says 1.81; internal record.) |
| Round-6: two intervals for one number | **Fixed in the main text** (one convention: 10,000 resamples); residue in S2 below. |
| Round-6: 86% vs 55% + 30% | **Fixed** (55.4%, 30.5%, 85.9%). |
| Round-6: 2,261 / 2,279 / 13,524 | **Fixed** (explained in the text). |
| Round-6: `R5_RESULTS.md` fee-10 cities | `R5_RESULTS.md` is superseded by `R6_RESULTS.md`; the paper and ESM S16.9 are correct. |

### Cover letter (round 6: "not in the package")

Now present (`cover_letter.pdf`, 1 page). It mentions BATON as published in Computers & Operations Research 197 (2027) 107752 with the correct DOI, states that the road-network replays reuse city instances and saved plans but not results, that the manuscript is not under review elsewhere, and that the bound "takes longer to compute than the exact search it would precede ... so I report it as a certificate and diagnostic and not as a time saver". Its numbers (13,506 cells, 92 days, 0.44% [0.23, 0.65], ten variants, factor of about three, two of five cities) match the paper. Missing against `ORSP_GUIDELINES.md`: the suggested reviewers with institutional e-mails (author item, not a defect of the text). It does not mention the proposal result; fine.

## 3. Numbers checked (35 spot checks) and mismatches

Sources: `r6_numbers.txt`, `r6_*.csv`, `R6_RESULTS.md`, `r5_numbers.txt`, `r5*.csv`, `r4_numbers.txt`, `r3_numbers.txt`, `R5_RESULTS.md`, ESM tables. All match unless noted.

1. Certified 16.7% of 13,506 (`r5e_status_shares.csv` 0.1674); skipped 28.0% = 3,788 (0.2805); unfinished 5.7% (text "6%" in 8.2).
2. Headline 0.74 [0.39, 1.09], 0.44% [0.23, 0.65], weekly [0.24, 0.66] (`r6_numbers.txt`: 0.743 [0.391, 1.092], 0.438 [0.230, 0.647], wk7 [0.238, 0.658]).
3. Changed 6,799 of 13,506 (50.3%); changed-cell mean 1.48, 1.11%; fitted regret 2.77; ratio 0.53 (`r3_numbers.txt`).
4. Table 4, all rows and Holm p (`r6_numbers.txt` "headline ..."): Jilin 68% 1.09 [0.13, 2.06] 2.00 [0.25, 3.74] 0.10; Yantai 60% 1.93 [1.11, 2.73] 1.48 [0.85, 2.10]; Shanghai 32% 0.44 [-0.22, 1.09], 0.56; Hangzhou 48% 0.49 [-0.43, 1.40], 0.56; Chongqing 41% -0.51 [-1.38, 0.33], 0.56. Mismatch for Yantai Holm: see list below.
5. Table 5, all ten rows (gain, %, weekly interval, contrast, p, Holm p, status changed), `r6_numbers.txt` "sensitivity ...": e.g. fee 2.5 0.51 [0.18, 0.85], 0.31 [0.11, 0.52], [0.13, 0.54], -0.12 [-0.26, 0.01], 0.072 (0.51), 6.3%; fee 10 1.28 [0.88, 1.68], 0.72, +0.28 [0.09, 0.47], 0.003 (0.032), 12.8%; speed 15 on 13,474 cells; response 4 min 31.5%; random bays 0.50 [0.25, 0.76], 0.26 [0.13, 0.39], 55.5%; emergency fee 20 0.82, 0.71, +0.27 [0.07, 0.47], 0.007 (0.059), 19.4%; fee 80 0.93 [0.36, 1.49], 0.35, 11.4%; km 0.20 0.71, 0.40, 0.6%.
6. "Factor of about three": 0.26 to 0.72 = 2.77 (`r6_numbers.txt`).
7. Random bays: certified 16.7 to 64.3%, skipped 28.0 to 2.2%, Yantai -0.80 [-1.41, -0.21], Chongqing +0.53 [0.12, 0.93] (`r6_numbers.txt`).
8. Emergency fee 20: +0.08 per cell [-0.22, 0.39], prior cost differs in 89.8% of matched cells (text "90%").
9. Standby/design: 2 standbys x both windows 0.26% [-0.01, 0.53], weekly [0.05, 0.48]; contrasts +0.10 [-0.11, 0.31] p 0.36; -0.21 [-0.47, 0.06] p 0.12; +0.07 [-0.21, 0.33] p 0.63.
10. Table 2, all six rows and the weekly column (`r6_d_pipelines.csv`): 2,588 / 37,183 / 2,619 / 6,956 / 34,684 / 90 s; gains 0.74, 0.74, 1.29, 1.29, 1.23, 1.23; ratio 14.4; (iv) minus (v) -0.036 pp ("0.04").
11. Timing components: screen 34,608 s (certified 53, searched 4,297, skipped 30,258), exact 2,574 s, certified exact 13 s, LP 31 s on skipped and 76 s on uncertified; median product 3 / 288 / 186,624 (`r5_numbers.txt`, `r6_d_screen_by_decile.csv`; 30,840 of 34,608 s in the top three deciles, ESM S16.14).
12. Table 3, all rows and the 9,718 total: -0.06 [-1.01, 0.89] (CSV -0.0647 [-1.0146, 0.8853]), -1.15 [-2.60, 0.24] (CSV -1.15498), 1.22 [0.02, 2.41], 3.32 [2.01, 4.60], 3.31 [0.80, 5.80]; changed 80/94/94/95/93%; lose 71/80/75/69/64%.
13. Spearman -0.09 [-0.13, -0.06] (`r6_c_spearman.csv`, all 92: -0.094 [-0.128, -0.064]); rule +0.17 [-0.09, 0.42], p 0.19, 51% vs 71% (`r6_c_rule.csv`).
14. Tightness: 6,689 solved, 6,353 positive, median 1.26, 40% within 10%, 77% within 2x, Hangzhou 1.85, Chongqing 1.58 (`r5_numbers.txt`).
15. Day-level: -4.3 to +4.7, 31 of 92 negative, lag-1 -0.22 (-0.225); weeks [0.41, 1.09], fortnights [0.42, 1.17], moving 14 [0.39, 0.90]; even/odd 0.28 [-0.21, 0.76] / 1.20 [0.77, 1.67], difference -0.93 [-1.61, -0.30] p 0.009, shuffle 0.87% (`r4_numbers.txt`, `r5_numbers.txt`).
16. 2,261 changed cells with |gain| > 1: 58% wins, mean win 30.5, mean loss 31.5, top 5% 185%, bottom 5% -169%, without 100 largest 0.28 [-0.03, 0.59], winsorised 1.65.
17. Cities: shares 55.4% / 30.5% (0.554 + 0.305 = 0.859); without Yantai 0.42 [0.02, 0.85]; without both 0.18 [-0.26, 0.62]; p75 0.83 [0.27, 1.37], p90 0.55 [0.05, 1.06].
18. Capacity: 0.80 [0.46, 1.14] (44%), 0.72, 0.74 (36%), 0.98 [0.55, 1.40] (18%), 0.43 [0.09, 0.76] (8%), weekly p90 [-0.01, 0.88]; % 0.39, 1.03, 0.86 (0.855); skipped 30% (p30) and 2% (p90); contrasts +0.23 [-0.27, 0.74]; -0.55 [-0.96, -0.12] (text states the fall as 0.55 [0.12, 0.96]), weekly [-0.92, -0.15], Holm 0.047 of four; Jilin -0.98, Yantai -0.86; pp -0.17 [-0.79, 0.47].
19. Recorded/EDD: -0.54 [-1.05, -0.01], -0.41 [-0.91, 0.11], searched over recorded 1.29 [0.72, 1.88] / 0.76%, strict 2.12 [1.34, 2.86] / 2.76%, over EDD 1.15 [0.59, 1.74] / 0.68%, filled step 0.54 (0.32%), strict step 1.19 [0.27, 2.06]; out-of-menu 20.3% (17-22%), 70% of cells, strict 4,076 (30%), EDD differs on 49% of routes (`r3_numbers.txt`, `r4_numbers.txt`).
20. Rule: tau 2.10, 1.02 [0.58, 1.48] vs 1.00 [0.44, 1.56], +0.02 [-0.29, 0.35], 1,605 vs 3,032 (47%), 5,420 cells; joint law +0.50 [0.09, 0.89], Yantai +1.60 [0.77, 2.40], Jilin -0.15, 72-73% lose; rolling refit -0.11 [-0.67, 0.47], -0.17 [-0.84, 0.54].
21. Sec. 7.4 and Table 6 (`r5_numbers.txt`, `r6_numbers.txt`): LP median 7 ms, 31 s, changes 99%, certificate adopts 62%; skipped LP 1.95 [0.69, 3.18], 0.63 [0.23, 1.03]; certificate 1.80 [0.78, 2.80], 0.59 [0.26, 0.91]; searched exact 1.35 / LP 1.24 / certificate 1.35; LP minus exact -0.11 [-0.30, 0.09] p 0.27 (relative -22.5% to +6.5%); certificate +0.01 [-0.33, 0.33] p 0.96; augmented 1.29 [0.81, 1.76], 0.76% [0.48, 1.03], +0.55 [0.19, 0.89]; certificate 1.25, 0.74%, +0.51 [0.22, 0.79]; Yantai +1.68 [0.92, 2.42]; Jilin 43 skipped cells; 70% (0.702) lose.
22. Certificate check: 18 of 2,261 (0.80%), 5/6/0/3/4, mean 0.15, max 0.56 (`r4_numbers.txt`).
23. Table 1 and Proposition 1 re-derived by hand (6, 11, 12, 14; u = 16: 16, 16, 22, 24; interaction -3; sign claims): correct.
24. Audit and sensitivity counts: 60 of 1,104 (5.4%), 249-353 (22.6-32.0%), 6,041 / 9,636 / 2,723, random bays 2,154-2,261 (ESM Table S11); certified 40-43% workload, 90-95% published tours.
25. Published panel: 693 of 768 (636 row-state, 57 more), 75 uncertified, 39 improvable, 123 access settings, 15 / 70 certified, 98 zero gain, 4.20 vs 26.95; controlled family 0.010 s, 2^32 plans (ESM Tables S16, S17; sources in `PHASE2_RESULTS.md`).
26. Sec. 3.5 / ESM Table S8: stop-level coverage 83.5-93.5% (80%) and 91.3-96.9% (90%); level ratios 0.96-1.31 (text "-4% to +31%").
27. Sec. 3.3: 54% of 6,691 courier occurrences without a recent position (round 5 own check 3,624 / 6,691).
28. Abstract is 248 words in the source (limit 150-250; the README says 244); six keywords.
29. Sec. 3.2 / 3.4 construction facts match `sec_data` and the ESM: H = 20, 55 / 37 split (1 Aug to 24 Sep; 25 Sep to 31 Oct, 5,420 cells).
30. Cross-references to ESM tables: S38, S41, S44, S45, S46, S49, S50-S52, S59, S60 resolve to the tables the text describes; S39 is the leave-out table, the city shares are in S40 (n3).
31-35. Table S52/ESM text "7.74 per cell, 3.2% of route cost" for Yantai skipped cells (`r5_numbers.txt`: 7.743, 3.222); skipped LP by city; operating-curve city table (Jilin >10: -2.56 [-9.32, 3.74], 73 cells); decile table (78% and 52% certified in deciles 1-2; top-three-decile screen seconds); ESM S16.5 day-level tables.

**Mismatches and inconsistencies found (none changes a conclusion):**

| # | Value in text | Source | Where |
|---|---|---|---|
| a | Table 4: Yantai Holm p printed `<0.001` | `r6_numbers.txt` headline Yantai Holm 0.0010 (raw p 0.0002); text on the same page says "Holm p = 0.001" | `tab_r6_head.tex:6` vs `sec_evidence.tex:62` |
| b | Table 2 row (ii) "Bound on all, exact on small, LP on large", 6,956 s | `r6_d_pipelines.csv` / `run_r6_stats.py:398-399`: the bound is computed only on cells with graph product <= 16,384 (LP direct above); with the bound on all cells the time would be about 34,608 + 2,574 + 31 = 37,213 s | `tab_r6_pipes.tex:8` (new M2) |
| c | Table 2 rows (iii), (iv): gain 1.23 [0.72, 1.73] presented as a measured pipeline result | `run_r6_stats.py:390, 403`: LP is not run on the 2,279 certified cells; the gain is set to 0 and the time imputed with the median LP time; (iii) and (iv) are identical by construction | `tab_r6_pipes.tex:10-11` (new M2) |
| d | Sec. 7.2: "Table 3 bins the 9,718 cells that are not skipped by the bound" | cells are skipped on size (menu product > 16,384), not by the bound; the Table 3 caption is right | `sec_evidence.tex:30` |
| e | Sec. 7.4: "70% of the individual proposals lose on the holdout,." | stray ",." | `sec_evidence.tex:89` |
| f | Sec. 7.3: "Intervals resample calendar days (... 10,000 resamples ...)" for all results | recorded-courier, EDD, threshold rule, joint law, rolling refit and H = 60 intervals are the 2,000-resample run (`r3_numbers.txt`, e.g. "rule ... diff 0.021 [-0.291, 0.354]"); stated only for the H20-H60 line and Table S23 | `sec_evidence.tex:45` vs `:77, :83, :85` (S2) |
| h | "the 2,261 changed cells with a gain above one ... (a count that equals, by coincidence, the number of certified base cells)" | true (2,261 = 1,316 + 945 = 2,261 certified); fine but surprising to a reader | `sec_evidence.tex:60` (NICE) |
| i | The figure 0.76% (and 1.29 per cell) denotes two different quantities: LP-augmented headline (Sec. 7.2 text, Tables 2, 6) and "searched plan versus recorded order" (Sec. 7.3, 8.3) | `r6_numbers.txt` 1.290 / 0.760 and `r4_numbers.txt` 1.288 / 0.758 | `sec_evidence.tex:19, 83, 89`; `sec_discussion.tex:17` (coincidence, but misleading; N4) |
| j | `R6_RESULTS.md` Table 3 rows -0.07 [-1.02, 0.89] and -1.16 | CSV -0.0647 [-1.0146, 0.8853] and -1.15498; the paper's -0.06, -1.01 and -1.15 are the correctly rounded values | internal record only |
| k | `R5_RESULTS.md:103` 1.81; `R5_RESULTS.md:163` -1.16; `R6_RESULTS.md` section 5.2 "gain comes from a minority of large wins" | the paper says 1.80, -1.15 and "wins and losses of similar size" | internal records only |
| l | README "abstract (244 words)" | 248 words | `README.md` |
| m | Sec. 7.3 cites "Table S39" for "Yantai carries 55.4% ... Jilin 30.5%, together 85.9%" | the shares table is ESM Table S40; S39 is the leave-out table (which supports the next sentence) | `sec_evidence.tex:62` |

## 4. Does the paper say one thing about the bound and the timing?

Statements about the price envelope and the screen, checked against the timing results (screen 34,608 s vs exact search 2,574 s; certified cells 53 s to avoid 13 s; Table 2):

| Location | Statement | Consistent with the timing? |
|---|---|---|
| Abstract | "they certify but do not save time" | Yes. |
| Sec. 1 (`sec_intro.tex:9`), contributions 2 and 4 (`:14, :16`) | "a certificate and a diagnostic, not a time saver ... computing it takes longer than the exact search it precedes ... we do not recommend a screen-first workflow"; "no bound computation (Table 2)" | Yes. |
| Sec. 1 related work (`sec_intro.tex`, the data-driven paragraph) | "the data-derived bound can show for a given cell that the stochastic problem need not be solved" | Yes as a statement about certification; wording could say "under the fitted law" (N6). |
| Sec. 5 intro | "costs more to compute than the exact search it would precede" | Yes. |
| Sec. 6.5 title and text | "A fitted-law sample certificate after screening"; "whose requirement depends only on the routes that the screen leaves open" (also contribution 3) | In tension with the recommended pipeline (v), which has no screen. In the recorded-cell runs the certificate is applied to one candidate (the LP plan versus the prior-mean plan) with 2,000 draws and delta = 0.05 (`r1_lib.py:105-145`, `run_r2_snapshots.py:73-107`), not to the retained-plan set after screening; the screen is not used for it. Not stated in the paper (S4). |
| Sec. 7.2 | "Certification does not save compute ... 14 times as long" | Yes in direction; the figures time a larger object than the bound (new M1). |
| Sec. 7.5 | "the envelope certifies the prior plan in ... at most 0.010 seconds for up to 96 routes ... whereas branch-and-bound certifies none at 96 routes"; "The family favours the envelope and shows no advantage on other menus" | Consistent: a controlled family, labelled as such. Note that this and the polynomial-time theorem sit next to a recorded-cell cost of 2.6 s per cell on average (up to a p90 of 35 s in the top decile of the menu product, ESM S16.14); the paper should say that "polynomial" in Theorem 3 does not mean "cheap" here (N5). |
| Sec. 8.1, 8.3 | "not a time saver ... recommend exact search where the menu graph is small, the proposal elsewhere, and no bound computation" | Yes, but see M3 (caveats on the proposal). |
| Cover letter | "takes longer to compute than the exact search it would precede" | Yes. |
| ESM S16.14, S16.11 | "Certification therefore saves no compute here" | Yes. |

The recommended pipeline is stated the same way in the introduction, 7.2, 7.4, 8.1, 8.3 (exact search on small cells, LP on large cells, no bound). There is no residual claim that the screen saves effort.

## 5. References, length, residual wording

- **References.** 40 entries in the main list, 14 in the ESM; every `.bib` entry with a DOI (46 of 48) resolves in Crossref to the stated title, year, journal, volume, issue and pages (checked all; e.g. Birge 1982 24(1):314-325, Cameron et al. 2008 90(3):414-427, Mak et al. 1999 24(1-2):47-56, Singla 2018 pp. 2523-2532, Tan et al. 2026 resolves, published online). Holm 1979 6(2):65-70 has a JSTOR URL (no DOI exists); the two data entries ([9] Hugging Face, [26] PyVRP) carry pinned commits. The only preprint (Sixta and Rosenthal, arXiv:2611.01787) is mentioned in the text only, as the guidelines require; I could not re-verify the arXiv id from this machine (`VERIFY_CITATIONS.md` records an earlier arXiv-API check). Nothing doubtful found. The Dethloff entry gives the journal as "OR Spektrum" (the title of that era); fine. Possible additions: N9.
- **Length.** Text ends on p. 28 (conclusion and all five declarations fit on p. 28; references from p. 29). The page is full: adding the LLM-use statement and the repository URL may push "Author contribution" onto p. 29, which does not breach "text ends by p. 28" because the declarations follow the text, but check after filling the placeholders. ESM is 52 pp (round 6: 48; no limit stated in `ORSP_GUIDELINES.md`).
- **Residual history or working wording.** None in the main text, cover letter or ESM prose except: ESM `r4b_trimmed.csv` (`esm_snapshot.tex:206`), and the "original runs" phrases of the ESM resampling note (acceptable). `README.md` and the generators `make_orsp_r1..r6_tables.py`, `r*_numbers.txt`, `fig_r2_gain*` remain in the directory and are correctly excluded by the upload list, which I checked mechanically against all `\input` and `\includegraphics` targets (no missing and no unused file in the list).
- **Known author placeholders (left alone, still present):** LLM-use statement (`ipr_orsp.tex:42` comment), "[repository URL]" (p. 28), no LaDe licence or terms-of-use line. Not placeholders but still open for the author: suggested reviewers (cover letter), ORCID on the article's first page (it is on `title_page.pdf`).

## 6. New items

### MUST

**M1. What the headline timing measures.**
Location: Sec. 7.2 (`sec_evidence.tex:19`), Table 2 caption (`sec_evidence.tex:24`: "the menu product assumed free"), abstract, `sec_discussion.tex:7`; code `run_r2_snapshots.py:241-246`.
Problem: the interval that becomes `screen_seconds` (34,608 s) is `t_screen = perf_counter(); old, box, combined = reference_certificates(model, prior); graph = graph_audit(model); screen_secs = perf_counter() - t_screen`. It contains (i) the row-state cap, the box bound and the combined (probability-tier) bound, i.e. three bounds although certification needs one; (ii) `graph_audit`, which builds the matching components, the menu product that decides "small" versus "large" (and hence is needed by every pipeline, including (0) and (v), where Table 2 calls it free), and a dominance count (`undominated`) that is not part of any bound. The qualitative conclusion is very likely robust (a five-fold overstatement would still leave about 6,900 s against 2,574 s), but "34,608 s", "30,258 s on cells where it certifies nothing" and "14 times as long" are stated as properties of "the bound".
Fix: time `plan_gains(..., probabilistic=True, compatible=True)` alone and `graph_audit` alone on a stratified sample of cells (a few hundred, by decile of the menu product; minutes of compute), report the combined-bound seconds per decile and an extrapolated total, and either rerun Table 2 with the corrected component or say in the caption and in 7.2 "the bound (row, box and combined bounds) together with the graph audit". Keep the sentence about certified cells (53 s to avoid 13 s) only if the same decomposition is applied.

**M2. Table 2 mislabels (ii) and reports non-measured gains for (iii) and (iv).**
Location: `tab_r6_pipes.tex:8, 10, 11`; `sec_evidence.tex:19`; `run_r6_stats.py:390-403`.
Problem: (ii) is labelled "Bound on all, exact on small, LP on large" but computed as "bound only on small cells, LP direct above 16,384" (6,956 s; the bound on all cells would cost about 37,200 s, as pipeline (i)). (iii) and (iv) use the LP gain only on the 11,245 uncertified rows; for the 2,279 certified rows the LP was not run, the gain is set to 0 and the time to the median LP time (`r6_d_pipelines.csv` label: "certified cells: time imputed, gain assumed 0"). That label did not reach the paper. Since the LP changes the plan on 95% to 99% of the cells where it is run and the certified cells have regret 0, the true LP gain on certified cells is probably negative, so (iv) 1.23 [0.72, 1.73] is an upper estimate and "(iv) ... is 0.04 percentage points lower, with intervals that overlap almost completely" (7.2) is partly an artefact (the (iv)-(v) difference excludes this effect only if certified cells are neutral).
Fix: relabel (ii) as "Bound on small cells only, exact on small, LP on large" (caption: "the bound is not computed on large cells"); run the LP and the holdout replay on the 2,279 certified cells (small cells; the `skipped_methods` path exists) and report (iii)/(iv) as measured, or keep them and add to the caption "LP not run on certified cells: gain set to zero, time imputed" and drop the sentence comparing (iv) with (v).

**M3. The recommendation of the proposal, and the 0.76% figure, lose the caveats at the point of recommendation.**
Location: `sec_evidence.tex:19` (pipeline (v) "0.76% [0.48, 1.03]"), `:24` (Table 2 caption), `:91` ("We therefore recommend pipeline (v)"), `sec_discussion.tex:7` (8.1: "the linear-programming proposal where it is large, which was not detectably different from exact search where both ran"), `:17` (8.3: "the proposal elsewhere"), `sec_intro.tex:16` (contribution 4); also `ipr_orsp.tex:17` and `sec_intro.tex:19` ("adds 0.55 per cell").
Problem: the evidence for the large-cell recommendation is exactly the evidence the abstract hedges: the pipelines "were defined after the results were seen" (only said in the paragraph before Table 2, not in 7.4's recommendation or in 8.x), the lift is Yantai only (+1.68 [0.92, 2.42]; Jilin has 43 skipped cells), 70% of the proposals lose, and "not detectably different from exact search" has an interval of -22% to +7% of the exact gain ("not an equivalence result", 7.4, but absent from 8.1 and 8.3). In 7.2 the sentence "The fastest pipeline with the best gain, (v) ... 0.76% [0.48, 1.03]" carries none of this; (iv) is 30 times faster and its gain difference is not tested (and see M2). Also, "adds 0.55 per cell" is the increment of the pooled mean over all 13,506 cells; the gain on the 3,788 skipped cells is 1.95 per cell. A reader of the abstract or Sec. 1 will take 0.55 to be per skipped cell.
Fix: (a) in the abstract and Sec. 1 write "raises the pooled gain by 0.55 per cell [0.19, 0.89]" (and "0.76 percent of route cost" only with the same caveats); (b) in 7.4's recommendation, 8.1 and 8.3 turn "recommend" into "suggest, as a working pipeline defined after the results, on evidence that is Yantai-only and not pre-specified"; repeat the non-equivalence interval once in 8.1; (c) add "not pre-specified; Yantai carries the increment" to the Table 2 and Table 6 captions or to a table note; (d) explain why (v) rather than (iv) is recommended (it is the point estimate; the difference is not tested).

### SHOULD

**S1. Name the two 0.76% / 1.29.** Location: `sec_evidence.tex:19, 83, 89`; `sec_discussion.tex:17`. The LP-augmented headline (1.29 per cell, 0.76%) and "searched plan versus recorded order" (1.29 per cell, 0.76%, filled comparator) are different quantities that coincide to two digits. Add "(filled comparator)" in 8.3 and "(Table 6)" wherever the augmented headline is quoted, or avoid the coincidence by quoting the recorded-order comparison from the unrounded 1.288 / 0.758 only in the ESM.

**S2. One resampling convention.** Location: `sec_evidence.tex:45`, `:77, :83, :85`. State once that the comparator, rule, joint-law, rolling-refit and H = 60 numbers come from the 2,000-resample run (as already said for H20-H60 and Table S23), or recompute them with 10,000 resamples (the machinery exists; minutes). Until then "10,000 resamples" at `:45` is not true of all intervals.

**S3. Extend the sensitivity wording to what was varied.** Location: `sec_evidence.tex:64`, `sec_discussion.tex:11`. Per-km price is only doubled; the dispatch fee and cargo-transfer part of the reference cost 8, the 40 fee's companions (breach 10, 1.5 per customer), the capacity rule and the bay count (2 vs 4 is in the design split) are not varied separately. The sentence "ten variants in all" is correct; add "one value per input" for per-km and say in 8.2 which cost components were never varied. A halved per-km price is a free addition (the run is 0.6% status change).

**S4. Describe the certificate that was actually run.** Location: `sec_evidence.tex:89`, `esm_snapshot.tex:365`, `sec_search.tex` (6.5 and contribution 3 at `sec_intro.tex:15`). In Sec. 7.4 the certificate is a single-candidate comparison (LP plan versus prior-mean plan, two-plan set, m = 2,000 draws, delta = 0.05, span from the one-route envelopes) and does not use the screen; Sec. 6.5 and contribution 3 describe a simultaneous certificate over all retained plans "after screening", and ESM S16.12 says "the simultaneous paired search over all retained plans was not run on these cells". State m, delta and |X| = 2 in 7.4 (one clause) and soften "whose requirement depends only on the routes that the screen leaves open" to say what is shown (Section S8 check on 12 small menus and on the 97-route family).

**S5. Add the loss rate of adopted certificate changes.** In 7.4, "changes the plan on 99% of them" and "adopts 62%" should be followed by the loss rate of adopted changes (67.6%, `r5_numbers.txt`: "adopted share negative 0.676"), which is in ESM S16.12 only. It shows the certificate does not select winners, which is the point of the earlier sentence "an in-model guarantee".

**S6. Rolling refit on half the days.** `sec_evidence.tex:85` quotes -0.11 [-0.67, 0.47] and -0.17 [-0.84, 0.54] "in the H = 60 sensitivity"; ESM S17.2 says the refit runs use every other snapshot day (6,730 cells). Say so in the main text or drop the numbers.

**S7. Cross-reference.** `sec_evidence.tex:62`: cite Tables S39 and S40 (shares are S40).

**S8. Table 4 Holm entry.** `tab_r6_head.tex:6`: print 0.001 (the text says 0.001) or print `<0.01` in both places.

### NICE

- N1. `README.md`: update "abstract (244 words)" to 248; remove `r1..r6` naming from the upload README or leave it out of the upload (it is excluded).
- N2. Conclusion (`sec_discussion.tex:17`): add "(filled comparator)" and the out-of-menu share (20.3% of routes, 70% of cells) after the 0.76%.
- N3. `esm_snapshot.tex:206`: replace `r4b_trimmed.csv` by "the archived result files".
- N4. See S1.
- N5. After Theorem 3 (`sec_screen.tex:59` neighbourhood) add one clause: "polynomial time does not mean cheap on these data: the bound averaged 2.6 s per cell on the recorded cells and up to 35 s (90th percentile) in the largest decile of menu products".
- N6. `sec_intro.tex:9` and the data-driven paragraph: "unnecessary for that cell" / "need not be solved" -> "cannot improve the plan under the fitted law".
- N7. `sec_evidence.tex:30`: "not skipped by the bound" -> "not skipped on size".
- N8. Abstract: define "cell" ("snapshot-design-fleet cell") in four words; it is the first undefined term a reader meets.
- N9. Optional citations: Kunsch 1989 (block bootstrap; Ann. Statist. 17:1217-1241) next to the weekly-block intervals; Escudero et al. 2007 (TOP 15:109-130) or Maggioni-Wallace 2012 (Ann. Oper. Res. 200:5-19) for VSS bounds. Verify against Crossref before adding.
- N10. Sec. 3.3: "1.5 for each customer served later" counts the breached stop too in `run_route_menus.py:76` (`len(suffix)-index`); either say "each remaining customer including the breached stop" or align the code. No effect on any result beyond a constant.
- N11. ESM length 52 pp; if a limit appears in the Editorial Manager instructions, S10 (about ten pages) and S13 are the candidates.
- N12. The 2,261 coincidence sentence (`sec_evidence.tex:60`) can go; it draws attention to a number that appears twice for unrelated reasons.

## 7. Overall assessment and likely outcome

**Contribution.** Unchanged in kind and now honestly framed: a sharp theoretical object (price-envelope certificate with a sharpness statement, Lemma 1, Proposition 1; hand-checked Table 1 and Proposition 1), an NP-completeness result, a proposal with a certified gap, and an unusually candid calibration against recorded data: a small average gain (0.44% of route cost, 0.74 per cell), carried by two of five cities, made of wins and losses of similar size, scaling with an assumed charge, not predictable cell by cell, and with a screen that certifies a minority of cells and costs more than the search it precedes. I found no remaining claim in the main text, the ESM or the cover letter that the data contradict.

**Fit with the special issue.** Practical problem: yes. Data: real appointments, windows and counts, but volume, flag, standbys and costs are modelled, and the paper says so in the abstract. Prediction methodology is out of scope and absent. The "data-driven" content is a model-based certificate and a replay on recorded geometry; a strict editor can read the paper as an OR-theory paper with a modest empirical section, and 52 pages of ESM carry the proofs and most of the evidence.

**Likely outcome at OR Spectrum (my estimate).** Technical check: passes once the three author items are filled. Review: about 25% minor revision, 40% major revision, 35% rejection, essentially as in round 6. A rejection would most likely cite scope ("model-internal, small, fragile estimate; theory in the ESM") and not errors; the mitigation is what the revision did, and what M1-M3 complete: say exactly what the data can and cannot decide and keep every statement about compute and about the proposal tied to its evidence. With M1-M3 fixed and S1-S4 done I would submit.

## 8. Order of work

1. Text and table labels, no compute: M2 relabel of (ii) and the caption of (iii)/(iv); M3 wording (abstract, 1, 7.2, 7.4, 8.1, 8.3, captions); S1, S3, S5-S8, N2, N5-N8, N10. Rebuild both PDFs and check that the text still ends on p. 28.
2. Small compute: M1 timing decomposition on a stratified sample of cells (combined bound alone, graph audit alone, row and box bounds); M2 LP on the 2,279 certified cells (or footnote); S2 (recompute the 2,000-resample intervals at 10,000, optional).
3. Author: repository URL, LLM-use statement, LaDe licence line, suggested reviewers in the cover letter; recheck p. 28 afterwards.
