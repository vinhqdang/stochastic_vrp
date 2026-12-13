# Internal referee report, round 9: OR Spectrum special issue "Data-Driven Optimization"

Date: 2026-12-13. Read-only review of `submission_orsp/` as committed in `34ed447b` (PDFs built 2026-12-13 00:05 UTC): `ipr_orsp.pdf` (30 pp; text and all declarations end on p. 28, the reference list starts at the foot of p. 28), `ESM_1.pdf` (55 pp), `cover_letter.pdf` (1 p, dated 11 December). Compared against `reviews/internal_review_round8_2026-12-11.md`, `R8_RESULTS.md`, `manuscript_results/r8/` (md and CSVs), `R7_RESULTS.md`, `manuscript_results/r7/`, `R6_RESULTS.md`, `R5_RESULTS.md`, `submission_orsp/r4..r8_numbers.txt`, `make_orsp_r8_tables.py`, and `manuscript_results/appointment_lade.csv` for two audit numbers. Nothing was edited or committed. Paths are relative to `submission_orsp/` unless marked `R:` (= `papers/informative_pickup_routing/`). The three author placeholders (LLM-use statement, repository URL, LaDe/OSM licence line) are not counted as defects.

## 1. Verdict

**MINOR REVISION (light); no MUST items.** All three round-8 MUSTs and all round-8 SHOULDs except one optional item are resolved in the text, the tables and the ESM. I found no wrong number in the main text, Table 2 to Table 6, the abstract, the cover letter or the ESM tables I traced (section 5). The abstract has 248 words (limit 250), six keywords. The text ends on p. 28 together with the declarations. Absolute times are headline-machine seconds everywhere; the one rescaled item (LP seconds on certified cells, divided by 0.533) is disclosed in the Table 2 caption.

What is left is presentation and one selectively reported statistic:

1. The robustness sentence "Without the 100 largest gains it is 0.28" (Sec. 7.3) is a one-sided trim; the symmetric trims in the ESM leave the headline at 0.71 and the opposite one-sided trim gives 1.17.
2. Table 5 is set with 0.7 pt column padding in `\scriptsize` and its columns touch.
3. Table 2 lists the pipelines in an order that does not match its caption's "order of definition", and (v)'s "per-cell proof of fitted optimality" does not cover the 768 capped cells.
4. The proposal-against-exact comparison pools finished and capped searches.

Likely outcome at OR Spectrum: unchanged in kind from round 8, because the paper's risks are scope and contribution, not execution. Estimate: accept as is 5%, minor revision 30%, major revision 40%, reject 25%. The reasons for reject are that the data-driven element is a model fitted to recorded counts on top of modelled standbys, observation and costs; that the headline benefit is small and carried by one significant city; and that the paper's own results make the main algorithmic product (the bound) not useful for compute. The paper says all of this plainly, which is its strength and also its exposure.

## 2. Status of the round-8 items

### MUST

| # | Round-8 item | Status | Evidence |
|---|---|---|---|
| M1 | "all/entirely from Yantai" contradicts 65.7% | **Resolved** | Abstract: "two-thirds from Yantai, in post hoc runs"; Sec. 1 (p. 3): "about two-thirds from Yantai, in unplanned runs"; Sec. 7.2 (p. 20) and 7.4 (p. 25): "66%". `r7_i_increment.csv` share 0.657. |
| M2 | "menu product" described as a free product of menu sizes, "not timed" | **Resolved** | Sec. 7.2 (p. 19, `sec_evidence.tex:19`): "the largest product, over the connected components of the menu graph, of the numbers of joint option states of the routes; the audit that computes it is 0.05% of the timed interval". Table 2 caption: "timed with the graph audit that computes the menu product defining a small cell". ESM S57/S18/S52 captions and S16.15 (`esm_snapshot.tex:425`) say the same. I grepped `esm_*.tex` and `sec_*.tex` for "untimed", "not timed" and "product of the numbers": none left. |
| M3 | "certifies but saves no time" compares an uncapped bound with a capped search | **Resolved, and handled well** | The cap is named in the abstract ("exact search capped at two seconds"), Sec. 1, 7.2, 8.1, 8.2, 8.3 and the cover letter. Sec. 7.2 adds the fair comparison: where search finished (6,689 cells) the bound costs 2.9 times the search (faster on 18.9% of cells), and it is cheaper only on the 768 capped cells (0.84 times); ESM Table S58 reproduces `r8_a_ratio_finished.csv` exactly (2,988 / 1,033 s; 1,288 / 1,542 s). |

### SHOULD

| # | Status | Evidence |
|---|---|---|
| S1 Why (v) and not (iv) | **Resolved** | Sec. 7.4 (p. 25): "We offer both and rank neither by realised cost: (v) when a per-cell proof of fitted optimality on small cells is wanted, (iv) when compute matters"; adds the 84.3% plan agreement (Table S63 = `r8_b`). See new S3 on the wording "small cells". |
| S2 City ranking under the proposal | **Resolved** | Sec. 7.3 "Cities" (p. 22): Chongqing from -0.32% under (0) to 0.03% under (v); "the ranking under (0) partly reflects the zero gain counted on skipped cells". ESM Table S62 = `r8_c_city_gains.csv`. |
| S3 Denominator of "60.5% improvable" | **Resolved** | Sec. 7.2: "60.5% of the 11,245 uncertified cells and 91.2% of the 7,457 in which search ran" (6,799/11,245 = 0.6046, 6,799/7,457 = 0.9118). |
| S4 City-level multiplicity | **Resolved** | Holm over 15 city-level contrasts (0.008 and 0.003; `r8_e`: 0.0084, 0.0030), labelled exploratory because the pipelines were defined post hoc (p. 20). |
| S5 Table 2 caption, machine and rescaling | **Resolved** | Caption now: "on the machine of the headline run (LP and certificate seconds on certified cells: faster rerun, rescaled by 1/0.533; bound part shares assumed machine-independent)". |
| S6 Loss rate of adopted certificate changes | **Resolved** | Sec. 7.4: "adopts it on 62% (67.6% of the adopted changes lose)" (`r5_numbers.txt` 0.619 / 0.676). |
| S7 "7,457 uncertified cells in which exact search runs" | **Resolved** | Sec. 7.4 (p. 25) uses that wording. |
| S8 p. 28 after the placeholders | **Open, low risk** | p. 28 now holds the conclusion, five declarations and the first reference. Filling the LLM statement and the URL adds about 4 to 6 lines and pushes reference [1] to p. 29; the text and declarations still end on p. 28. Re-check after filling. |

### Nits

| # | Status |
|---|---|
| n1 Holm 0.001 | Resolved (Table 4 and 7.3 print 0.001; Sec. 7.2 prints exact p-values). |
| n2 stray semicolon | Resolved (paragraph rewritten). |
| n3 Table 2 labels | **Partly resolved**: caption says "Labels follow the order of definition", but the rows are ordered (0), (i), (ii), (v), (iii), (iv), (iv-c), so row order is neither label order nor definition order (see new S4). |
| n4 "cell" undefined in the abstract | Not done ("13,506 snapshot cells" is the first number a reader meets). |
| n5 abstract length | 248 words; no change needed. |
| n6 `r5/r6/r7` in `.tex` labels | Unchanged, invisible in the PDF. |
| n7 ESM length | 55 pp (round 8: 54). `ORSP_GUIDELINES.md` states no ESM limit. |
| n8 interval for the certificate | Not done (optional). |

## 3. MUST list

None.

## 4. SHOULD list

**S1. The one-sided trim in the main text (Sec. 7.3, p. 22).** "Without the 100 largest gains it is 0.28 [-0.03, 0.59]" reports only the trim that lowers the estimate. `r4_numbers.txt` gives the rest of the symmetry check: dropping the 100 largest and the 100 smallest gains leaves 0.710 [0.416, 1.018]; dropping only the 100 smallest raises it to 1.174 [0.853, 1.531]; and ESM S16.6 says so. Read alone, the main-text sentence suggests fragility that the full set of trims does not show; it also sits next to a sentence that calls the winsorised mean an "artefact". Fix: add "(symmetric trim of 100 in each tail: 0.71 [0.42, 1.02])", or replace the sentence by the symmetric one. This keeps the paper's heavy-tail message without bias in either direction.

**S2. Table 5 readability (p. 23).** The table is `\footnotesize` + `\scriptsize` with `\tabcolsep` 0.7 pt (`sec_evidence.tex:68-72`). In the PDF, adjacent columns touch ("0.74 [0.39, 1.09]0.44 [0.23, 0.65]", "0.003 (0.032)" against "12.8%"), and the interval brackets are hard to separate from the next column. It is legible at 100% zoom but I would not call it journal quality. The brief says the text must end by p. 28; there is about a third of a page of slack on p. 23 (the table is followed by white space and a paragraph) and p. 28 has the reference list starting. Either drop the "Status changed" column back to the ESM, or use `\footnotesize` with 3 pt padding and let the table take its natural width. `\looseness=-1` on every paragraph (`ipr_orsp.tex:11`) did no visible harm on the pages I rendered (pp. 20, 23); no overfull box in the log except 6.4 pt in the Table 2 paragraph; it is invisible to the editor and Springer typesetting will discard it. The OR Spectrum guideline file gives no page limit, so none of this compression is required by the journal.

**S3. (v)'s "per-cell proof of fitted optimality on small cells" (Sec. 7.4 p. 25; Sec. 8.1; ESM S16.15).** (v) runs exact search on small cells and does not compute the bound, so the proof exists only where search finished (6,689 cells). On the 768 capped cells, which are small by the size rule, the exact plan is the best found in two seconds, and the ESM itself says the agreement with the proposal there is 21.6%. Say "where search finishes (95% of the cells it runs on)". Related: the comparison "proposal 1.24 against exact 1.35 per cell, difference -0.11 [-0.30, 0.09], interval -22% to +7%" (Table 6, 7,457 cells) pools 6,689 finished and 768 capped searches. That is the same cap issue the paper now treats carefully for timing. Reporting the difference on the 6,689 finished cells (data are in the R5 files) would remove the objection that the reference plan is truncated on a tenth of its cells. No new run is needed.

**S4. Table 2 row order and labels (p. 20).** The caption says labels follow the order of definition, yet (v) sits between (ii) and (iii), and (ii) and (v) have identical gains while (iii) and (iv) have identical gains. A reader has to reconstruct that pipelines come in pairs (with bound, without bound). Renumber in table order, or group the rows as "exact where small" and "LP everywhere" and drop the sentence about definition order. "(ii) Bounds on small; exact on small, LP on large" should state "bounds computed on small cells only".

**S5. Say once what "cell" is in the abstract.** "13,506 snapshot cells" is undefined at first use (round-8 n4). Cost: three words ("courier-snapshot-design cells"), and the abstract has two words of slack.

**S6. The headline estimand includes the effect of the size rule.** The abstract says searching the first visit "gains 0.74 cost units per cell". That figure counts the 28% of cells where search was skipped (and the 16.7% certified) as zero, and the skip rate varies from 1.5% (Jilin) to 50.5% (Shanghai). The paper now says this at length (Sec. 7.3 "Cities", 8.2), so it is not an error; but the abstract states the gain "of searching the first visit" before it says that 28% of cells were never searched. Reorder: put "on the 72% of cells where exact search runs, and zero elsewhere" with the first mention of 0.74.

**S7. Statistical framing of the headline.** The headline cell (transfer charge 5, median capacity, H = 20, two-thirds weight on Yantai) is the one the study opened with, and the paper does not claim otherwise; but it also reports 15 city contrasts, 10 variants, 6 capacity levels, 4 fleet/window combinations and several pipelines. The corrections are described per family, and the p90-versus-p75 fall is called borderline. One sentence in Sec. 8.2 stating that no family-wide correction across these tables was applied, and that every p-value outside its own Holm family is descriptive, would close the point. The unexplained even/odd-day difference (0.28 against 1.20, p = 0.009) deserves one more clause: it is the kind of instability that a day-exchangeable bootstrap cannot see, and the weekly blocks do not shorten the interval, which is reassuring but not a test.

**S8. Cover letter.** Dated 11 December; the manuscript has since been revised (13 December). Change the date or leave it undated. The letter's claim that the bound "takes longer to compute ... than the exact search it would precede (capped at two seconds)" is consistent with the paper.

## 5. Nits

- n1. ESM tables S62 to S65 appear out of numeric order in the text (S64, S65 before S62), which is a consequence of float placement; harmless.
- n2. `Unknown theoremstyle 'thmstyleone'` and 4-pt font substitutions appear in the log (the pgfplots figure); no visible effect.
- n3. Sec. 7.1 "2,154 to 2,261 with random bays": 2,261 equals the certified-base-cell count and the changed-cell count with |gain| > 1; each is correct, but the repetition invites a misreading. Optional.
- n4. Sec. 7.3 "Per cell with a choice" and Table 4's "per cell with a choice, never changing counting as zero" are the same denominator as "13,506 base cells"; use one phrase.
- n5. Table 2 "13,524 cells" versus "13,506 base cells": the footnote now says gain is per base cell; also add "(18 cells have no route with a choice)" once.
- n6. Intro contribution 2 says the bound "is not cheaper than search"; Sec. 7.2 shows it is cheaper on 18.9% of cells where search finished and on 75% of capped cells. "Is not cheaper than search on average" is exact.
- n7. Keep the ESM sentence "Pipeline (v) carries a per-cell proof ..." in step with S3 above.

## 6. Other checks requested

**Statistical honesty.** Good. Post hoc status is stated at every recommendation (abstract, 1, 7.2, 7.4, Table 2 caption, 8.1, 8.2, 8.3); the one-city effect is stated in the abstract and conclusion ("two of five cities carry the estimate", Holm-significant only Yantai); the pipeline contrasts carry a 15-way Holm; the bound's non-ranking property is shown; wins and losses of similar size are shown. Remaining: S1 (selective trim), S3 (truncated reference), S7 (no cross-family statement).

**Layout and style.** `sn-jnl` with `sn-basic`, Numbered, matches OR Spectrum (Springer Nature template). Abstract 248 words, no references; 6 keywords; declarations present. Tables 2, 3, 4 use `\footnotesize`; Table 5 is the only `\scriptsize` table and is the one that suffers (S2). The Table 2 paragraph overruns by 6.4 pt, harmless.

**Clarity.** The paper is dense but each section states what it shows; Sec. 7.2 "What the bound is worth" is now exact about what was timed, what was capped and on which cells.

**Contribution and fit.** Unchanged from round 8: a sharp price bound with a sharpness statement and an NP-completeness result on the theory side; a candid calibration against recorded data on the empirical side. The special issue is about data-driven optimisation; here data enter through fitted count laws and chosen menus, and the decisive inputs (standbys, flag, costs) are modelled. Scope risk, not an error. A short sentence in Sec. 1 on exactly which inputs are recorded (pending tasks, windows, locations, positions, counts) versus assumed would help the guest editors judge fit in one glance; Sec. 3.3 and the cover letter already do this.

## 7. Numbers checked (35; all match unless noted)

Main-text value first, then source.

1. Abstract 16.7% certified (0.1674), 28% skipped (0.2805), 13,506 cells (2,810 + 2,886 + 2,730 + 2,814 + 2,266) — `r5_numbers.txt`, `r5e_status_shares.csv`.
2. 0.74 [0.39, 1.09], 0.44% [0.23, 0.65], weekly [0.24, 0.66] — `r6_numbers.txt` (0.743 [0.391,1.092], 0.438 [0.230,0.647], [0.238,0.658]).
3. 0.55 [0.19, 0.89] per base cell; 1.95 [0.69, 3.18] per skipped cell; 0.76% [0.48, 1.03] — `r7_i_increment.csv` (0.546, 1.948; `r8_numbers.txt` 0.760).
4. "Two-thirds from Yantai" / 66%: 0.657; per base cell +1.68 [0.92, 2.42] (1.679 [0.923,2.419]).
5. "70 percent of proposals lose": `r5_numbers.txt` 0.702; certificate adopts 62% (0.619), 67.6% lose (0.676).
6. 6,799 changed of 13,506 (50.3%); 60.5% of 11,245; 91.2% of 7,457 (`r8_d_improvable.csv`; 11,245 = 13,506 - 2,261; 7,457 + 3,788 = 11,245).
7. Table 4 all five cities, gain per cell, % of cost and Holm p (Jilin 1.09 / 2.00 / 0.10; Yantai 1.93 / 1.48 / 0.001; Shanghai 0.44 / 0.15 / 0.56; Hangzhou 0.49 / 0.23 / 0.56; Chongqing -0.51 / -0.32 / 0.56) — `r8_c_city_gains.csv`, `r4_numbers.txt`.
8. Table 5 (ten rows): fee 2.5, fee 10, speed 15 (13,474), speed 40, response 4 and 15, random bays, emergency fee 20 and 80, per km 0.20 — gains, intervals, contrasts and status shares against `r5_numbers.txt` and `r6_numbers.txt`; Holm over ten variants recomputed by hand (0.003 × 10 = 0.03, 0.0066 × 9 = 0.059, 0.059 × 8 = 0.47, 0.072 × 7 = 0.51; matches 0.032, 0.059, 0.47, 0.51).
9. "Factor of about three": 0.72 / 0.26 = 2.77; "0.24 pp from the point estimates" (response 4 min: +0.07 [-0.17, 0.31]).
10. Table 2 times: (0) 2,588 = 2,574 + 13; (i) 37,183; (v) 2,619 = 2,588 + 31; (iv) 89; (iv-c) 1,767; (ii) 6,956; (iii) 34,684 — `r7_d_pipelines_headline_machine.csv`; rescaling check: 83 (mixed) + 13 × (1 - 0.533) = 89.
11. Table 2 gains: (ii) = (v) 1.29 [0.81, 1.76], 0.76 [0.48, 1.03], weekly [0.43, 1.08]; (iii) = (iv) 1.23 [0.72, 1.73], 0.72, [0.39, 1.08]; (iv-c) 1.25 [0.82, 1.67], 0.74 [0.48, 0.99], [0.49, 1.00] (`r7_numbers.txt`).
12. Timing ratios: 1.673 ("1.7"), 13.358 ("13.4"), 0.8748 ("87%"), 14.4 ("14 times"), 99.875% ("99.9%"), audit 0.05%; certified 53 s and 13 s; median product 3 / 288 / 186,624.
13. Bound against search (R8): 6,689 cells, 2,988 / 1,033 s = 2.89 ("2.9"), faster on 18.9%; 768 capped, 1,288 / 1,542 = 0.84, 75.4%; Table S58 identical.
14. Contrasts: (iv)-(v) -0.036 [-0.098, 0.028], Holm 0.54; (iv-c)-(v) Yantai -0.759 [-1.181, -0.342], p 0.0006, Holm(15) 0.0084; pooled -0.021, Holm 0.81; (v)-(0) +0.322 [0.114, 0.519], Holm 0.0066 ("0.007"); Yantai Holm(15) 0.0030.
15. LP plan = exact plan: 84.3% of 6,689; Hangzhou 69.8%, Jilin 94.8%; capped 21.6% (`r8_b`).
16. LP versus exact on 7,457 cells: 1.237 / 1.346, difference -0.110 [-0.303, 0.087] (p 0.268); certificate +0.007 [-0.332, 0.332] (p 0.961); -0.30/1.35 = -22%, 0.09/1.35 = +7%.
17. Table 3 bins: 2,261 + 1,413 + 1,086 + 2,419 + 1,791 + 748 = 9,718; merged first bin mean gain recomputed as -0.065 from the three source bins (-0.06); other bins -1.15, 1.22, 3.32, 3.31.
18. Leave-out gains: without Yantai 0.42 [0.02, 0.85]; without Yantai and Jilin 0.18 [-0.26, 0.62]; city shares 0.554 + 0.305 = 85.9%; p75 / p90 without both 0.83 [0.27, 1.37] / 0.55 [0.05, 1.06].
19. Capacity: p75 0.98 [0.55, 1.40], 1.03%; p90 0.43, 0.86%; p75 - p90 = 0.55 [0.12, 0.96]; Holm over four 0.047; overflow 44% / 36% / 18% / 8% (`r4_numbers.txt`, `r5_numbers.txt`, `r6_numbers.txt`).
20. Even/odd days 0.28 / 1.20; difference -0.93 [-1.61, -0.30], p 0.009 (`r4_numbers.txt`).
21. Trims: top 100 dropped 0.280 [-0.026, 0.594]; symmetric 100 + 100 0.710 [0.416, 1.018]; smallest 100 dropped 1.174; winsorised 5/95 1.652 ("1.65"); top 5% 185%, bottom 5% -169% (basis of S1).
22. Recorded and EDD comparison: -0.54 [-1.05, -0.01], -0.41 [-0.91, 0.11]; searched beats recorded by 1.29 [0.72, 1.88] (0.76%), strict 2.12 [1.34, 2.86] (2.76%), EDD 1.15 [0.59, 1.74] (0.68%); 20.3% outside the menu (21,280 of 104,726); strict 4,076 cells (30%); recorded to prior-mean step 0.54 (0.32%) and strict 1.19 [0.27, 2.06] (`r4_numbers.txt`).
23. Mean realised cell cost 170 (169.8): 0.743 / 169.8 = 0.438%.
24. Tightness: 6,689 finished, 6,353 positive, median 1.26, within 10% 40%, within 2x 77%; Hangzhou 1.85, Chongqing 1.58 (1.575) (`r5_numbers.txt`).
25. 7.1 audit: 60 / 1,104 = 5.4%; 249 / 1,104 = 22.6%; 353 / 1,104 = 32.0%; 6,041 pooled (Table S14) = 6,041 at 25 km/h (Sec. 3.5); random bays 2,154 to 2,261; 8,832 audit rows = 8 design cells x 1,104.
26. Sec. 3.3: 54% of 6,691 Jilin courier occurrences lack a recent position, recomputed from `manuscript_results/appointment_lade.csv` (3,624 / 6,691 = 0.5416 in every design cell).
27. Sec. 7.5 (post hoc panel): 693 of 768 settings certified, 57 more than the row-state bound (636 to 693, ESM `esm_audit.tex:91`); 96 combinations x 8 parameter combinations = 768.
28. Table 1 and Proposition 1 (hand check): savings 6 / 11 / 12 / 14, gains 0 / 5 / 6 / 8, interaction 2 - 5 = -3; at u = 16 the four savings are 16 / 16 / 22 / 24; Γ monotonicity on either side of μ and the sign claims reproduce from the proof; Proposition 2 follows from it.
29. Sec. 6.5 sample size formula: ∆ ≤ 2 n_o R_max and log(2|X|/δ) ≤ n_o log L + log(2/δ) give m ≥ 8 n_o² R²(n_o log L + log(2/δ))/ε² (G upper - G lower ≤ 2 max r(a)): algebra checks.
30. Median LP time 7 ms, 31 s in total (0.0072, 30.9), changes plan 99% (0.9939).
31. Quantities in cover letter: 0.44% [0.23, 0.65], ten variants, factor of about three, two of five cities, 13,506 cells, 92 days, BATON DOI.
32. ESM S59 part shares: combined 99.9% (all), 97.0% (certified), 99.9% (skipped); audit 0.05%; S60: 3 of 2,279 changed (0.13%), LP solved 99.2% (`r7_l_certified_lp.csv`).
33. Abstract word count 248 (python count of the `\abstract{}` block); keywords 6.
34. Page budget: text and declarations end on p. 28; Sec. 8.3 conclusion starts at the top of p. 28 and fills one third; 30 pp in total.
35. All absolute times in the main text and ESM tables I traced (2,588; 37,183; 2,619; 89; 1,767; 4,328; 2,988; 1,033; 53; 13; 31; 76; 34,608; 30,840) are headline-machine seconds; the mixed-machine figures 0.88 and 7.1 do not appear anywhere in the package.

No numerical discrepancy found. The only places where a number is true but easy to misread are the repeated 2,261 (certified base cells, changed cells with |gain| > 1, random-bay joint events) and the pooled finished-plus-capped comparison of the proposal against exact search (S3).

## 8. Suggested order of work

1. Text only, no compute: S1 (symmetric trim), S3 (say "where search finishes"), S5, S6, S8, n6, n5.
2. One table fix: S2 (Table 5) and S4 (Table 2 order); rebuild both PDFs and confirm the text and declarations still end on p. 28.
3. Optional short analysis from existing files: the proposal-versus-exact difference on the 6,689 finished cells (S3).
4. Author items (placeholders), then re-check p. 28 (S8 of the status table).
