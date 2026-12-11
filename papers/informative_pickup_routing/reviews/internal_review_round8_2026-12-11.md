# Internal referee report, round 8: OR Spectrum special issue "Data-Driven Optimization"

Date: 2026-12-11. Read-only review of `submission_orsp/` as committed in `1ee91bc4` (built 10:24 UTC): `ipr_orsp.pdf` (30 pp; text and all declarations end on p. 28; references pp. 29-30), `ESM_1.pdf` (54 pp), `cover_letter.pdf` (1 p). Compared against `reviews/internal_review_round7_2026-12-11.md`, `R7_RESULTS.md`, `manuscript_results/r7/` (tables and CSVs), `R6_RESULTS.md`, `R5_RESULTS.md`, `manuscript_results/r6/`, `r5/`, `submission_orsp/r3..r7_numbers.txt`, `make_orsp_r7_tables.py`, and, for two definitions, the code (`run_r2_snapshots.py`, `run_external_vrptw.py::graph_audit`, `dispatch_milp.py::option_rows`). Nothing was edited or committed. Paths are relative to `submission_orsp/` unless marked `R:` (= `papers/informative_pickup_routing/`). The author placeholders (LLM-use statement, repository URL, LaDe/OSM licence line) are not counted as defects.

## 1. Verdict

**MINOR REVISION (light).** The three round-7 MUST items are resolved in substance. Table 2 is now a measured pipeline table on headline-machine seconds (no new-machine/headline ratio appears anywhere in the package; I checked each absolute time in Table 2 and ESM S16.14-S16.15 against `r7_d_pipelines_headline_machine.csv`), the timed interval is decomposed (combined bound 99.9%), the LP and certificate are measured on the 2,279 certified cells, row (ii) is relabelled, and the proposal now carries "post hoc", "Yantai" and "70% lose" at its points of recommendation (7.2, 7.4, 8.1, 8.3, captions). Every number I traced matches its source (section 4). The page limit is met (text ends on p. 28).

Three issues remain. None needs a new run; all are wording or description fixes:

1. **M1.** The abstract and Section 1 say the proposal's increment comes "all"/"entirely" from Yantai. The data say 65.7%.
2. **M2.** The "menu product" that decides whether a cell is skipped is described as a product of menu sizes that is untimed and free. In the code it is the scenario count of the largest matching component and is computed inside the timed `graph_audit`.
3. **M3.** "Certifies but saves no time" compares an uncapped bound with an exact search that is capped at two seconds (5.7% of cells unfinished); the headline claim needs that condition stated.

Likely outcome at OR Spectrum is unchanged from round 7 (scope/contribution risk dominates; I would not move the estimate of about 25% minor, 40% major, 35% reject).

## 2. Status of the round-7 items

### MUST

| # | Round-7 item | Status | Evidence and residual |
|---|---|---|---|
| M1 | Headline timing times more than "the bound" | **Resolved** | Sec. 7.2 (`sec_evidence.tex:19`): "The timed interval holds the row-state, box and combined bounds and the graph audit; the combined bound is 99.9% of it (Table S57)"; Table 2 caption (`:24`) says the same; ESM S16.15 (`esm_snapshot.tex:417`) gives the part shares by status from the R7 rerun, and says that seconds are the headline run's and that the rerun's seconds are "not mixed in". The 1.7x (4,328/2,588 = 1.673) and 13.4x (`r7_numbers.txt`: 13.358) are on the headline machine; the invalid 0.88x/7.1x are not quoted. Residual: the description of the menu product and the audit (new M2); the cap on exact search (new M3). |
| M2 | Table 2 mislabels (ii); (iii)/(iv) not measured | **Resolved** | Row (ii) is "Bounds on small; exact on small, LP on large" (`tab_r7_pipes.tex`); (iii), (iv), (iv-c) now use measured LP and certificate results on the 2,279 certified cells (3 plans changed, 0 gain, certificate adopts none; ESM Table S58 matches `r7_l_certified_lp.csv`). The "(iv) 0.04 pp lower" sentence is kept as a measured contrast (-0.036 [-0.098, 0.028], Holm 0.54) and described as "cannot be told from zero". Residual: LP/certificate seconds on certified cells are the rerun's seconds divided by 0.533 (13 s); the Table 2 caption says only "one machine" (S8). |
| M3 | Caveats lost at the recommendation of the proposal; "0.55 per cell" ambiguous | **Mostly resolved; one new overstatement (new M1)** | 7.4 last sentence: "suggest pipeline (v) ... as a working pipeline and not as a tested rule: defined after the results were seen, the increment comes from Yantai, and most of its individual proposals lose". 8.1 and 8.3 repeat the caveats and the -22% to +7% interval. "0.55 per cell" is now "raises the pooled gain by 0.55 per cell [0.19, 0.89] (1.95 per such cell)" (abstract) and "0.55 per base cell (1.95 per skipped cell)" (Sec. 1, 7.4). Residuals: "all from Yantai" / "entirely from Yantai" (M1); no argument for (v) over (iv) (S1). |

### SHOULD

| # | Status | Evidence |
|---|---|---|
| S1 Name the two 0.76% | **Resolved** | 7.3: "(filled comparator; these two figures coincide with those of pipeline (v) by accident)"; 8.3: "(filled comparator, in which 20.3% of the multi-option routes ...)". |
| S2 One resampling convention | **Resolved** | `sec_evidence.tex:45` now lists every result from the 2,000-resample run (even/odd split, recorded and EDD comparisons, threshold rule, joint law, rolling refits, look-ahead). |
| S3 Extend sensitivity wording | **Resolved** | 8.2 (`sec_discussion.tex:11`): per-km "only doubled (one value)"; dispatch fee, breach and lateness charges and bay count "not varied separately". |
| S4 Describe the certificate that was run | **Resolved** | 7.4: "single-candidate form (the proposal against the prior-mean plan, 2,000 draws, delta = 0.05, so |X| = 1), not a simultaneous certificate"; Sec. 6.5 (p. 18) says where the simultaneous form was checked (12 small menus and the 97-route family). |
| S5 Loss rate of adopted certificate changes (67.6%) | **Not done** | Not in the main text or ESM (grep "67.6" finds nothing). Optional now. |
| S6 Rolling refit on half the days | **Resolved** | 7.3: "on every other day". |
| S7 Cross-reference S39/S40 | **Resolved** | "Tables S40 and S39". |
| S8 Table 4 Holm entry | **Resolved but see nit n1** | Table 4 and 7.3 both print "<0.001"; the source value is 0.0010 (raw p 0.0002 x 5). |

### NICE / nits

| # | Status |
|---|---|
| N1 README word count | Resolved (README says 249; source has 249). |
| N2 Conclusion "filled comparator" and 20.3% | Resolved. |
| N3 `r4b_trimmed.csv` in ESM | Resolved (no `.csv`/`.py` names in the ESM prose except the data-file names and digests). |
| N5 cost clause after Theorem 3 | Not done (optional). |
| N6 "cannot improve the plan under the fitted law" | Resolved (Sec. 1 intro and related work). |
| N7 "skipped on size" | Resolved (Sec. 7.2 "not skipped on size"). |
| N8 define "cell" in the abstract | Not done ("13,506 cells" still undefined in the abstract). |
| N9 optional citations (Kunsch; Escudero/Maggioni-Wallace) | Not done (optional). |
| N10 "1.5 for each customer served later" vs code | Unchanged (harmless). |
| N12 2,261 coincidence sentence | Resolved (removed). |
| Round-7 mismatch (b) Table 2 (ii) | Resolved. (c) (iii)/(iv) imputations | Resolved (measured). (d) "skipped by the bound" | Resolved. (e) stray ",." | Resolved. (m) S39 vs S40 | Resolved. |

## 3. MUST-fix list

**M1. "All from Yantai" / "entirely from Yantai" contradicts the paper's own 66%.**
Location: abstract (`ipr_orsp.tex:17`: "all from Yantai"); Sec. 1 final results paragraph (`sec_intro.tex`: "entirely from Yantai"). Sec. 7.4, 8.1, Table 2 caption and ESM S16.15 say 66%.
Problem: `r7_i_increment.csv` / ESM Table S61 give the shares of the pooled increment of (v) over (0): Yantai 65.7%, Shanghai 21.5%, Chongqing 16.9%, Jilin -1.8%, Hangzhou -2.3%. "All" and "entirely" are false by a third of the effect; the true statement is "about two-thirds from Yantai, the only city where it is significant", which is what 7.4 says. This is the same abstract sentence that round 7 asked to be tightened; it is now tight in the caveats and wrong in the attribution.
Fix: abstract "two thirds of it from Yantai"; Sec. 1 the same; keep "not significant in the other four cities".

**M2. The "menu product" is not what the text says it is, and it is not untimed.**
Location: Sec. 7.2 ("The menu product that decides whether a cell is small is a product of menu sizes, is not timed and costs next to nothing: the size rule is free"); Table 2 caption ("the menu product that defines a small cell ... is untimed"); Sec. 7.4 ("the menu product exceeds 16,384 (median 186,624)"); ESM Table S56 caption ("product of the numbers of options of the routes") and S16.15 ("a product of integers computed from the menu sizes and is not timed"); ESM Table S18 and the city-comparison caption.
Problem (from the code): `run_r2_snapshots.py:276` skips a cell if `graph[2] > MAX_PRODUCT`, and `graph[2]` is returned by `graph_audit` (`run_external_vrptw.py:279-303`) as `max over matching components of prod(len(laws[i]))`, where `laws[i] = option_rows(menu, charges)` is the set of merged joint option states of route i (`dispatch_milp.py:14-28`). So (a) the quantity is the scenario count of the largest matching component (consistent with the ESM exact-search description, `esm_exact.tex:25`: "merge intervals on which all these weights agree. Take the product of these route laws"), not the product of the numbers of menu options; and (b) it is computed inside `graph_audit`, which sits inside the timed interval (`run_r2_snapshots.py:252-275`), not outside it. Numerically nothing changes: the whole audit is 0.05% of the interval (about 18 s on the headline machine), so "costs next to nothing" is true as an upper bound, but "not timed" and "computed from menu sizes" are not. The paper's own Table 2 note ("bounds timed with the graph audit") and S16.15 contradict each other on this point.
Fix: define the quantity once, in the text of 7.2, as "the number of scenarios of the largest component of routes that share standbys (product of the route-law sizes)"; say "computing it needs the route laws and the component structure; the audit that does so is 0.05% of the timed interval"; delete "untimed"/"product of menu sizes" in the five places above. I read the code, not a log; if there is a separate untimed routine that produces the same number, say so and cite it, but then `graph[2]` in the run would be redundant.

**M3. "Certifies but saves no time" compares an uncapped bound with a capped search; say so where the claim is made.**
Location: abstract; Sec. 1 (`sec_intro.tex:9`); Sec. 7.2 "What the bound is worth"; Table 2; 8.1; 8.3; cover letter.
Problem: exact search is stopped at two seconds; it is unfinished on 5.7% of the cells (17.1% in Hangzhou, 6.2% in Shanghai; ESM Table S18). The 2,574 s of search time is therefore a lower bound on the time that a search to completion would take; with about 770 unfinished cells at up to 2 s, the cap alone can account for up to about 1,500 s of it. The bound is not capped. The ratio 1.7 (bound to search where search runs) could be below 1 for a search that is allowed to finish, in which case certification would save time on the certified cells. Round 7 asked for the timing to say what it measures; it still does not say that the comparator has a cap, nor that both are implementation-specific (Python research code for the bound; HiGHS or enumeration for the search). Sec. 8.2 mentions that "stopped plans depend on the machine" but only in connection with the gains.
Fix: add one clause at 7.2 and in the abstract/Sec. 1 ("with exact search capped at two seconds, and in our implementation"); optionally report the bound/search ratio on the cells whose search finished (6,689; the per-cell data are in the R5/R7 files), which is the fair comparison. The conclusion ("we do not recommend computing the bound before searching") can stay, since on the 3,788 skipped cells the bound is 87% of the cost with no search to replace.

## 4. SHOULD list

**S1. Why (v) and not (iv).** Sec. 7.4 and 8.1 suggest (v) (exact search where small, LP where large). By the paper's own Table 2, (iv) (LP everywhere, no bound, no search) runs in 89 s against 2,619 s, and its gain differs from (v) by -0.04 pp with a tight interval [-0.10, 0.03] (the tightest contrast in the study). On the stated evidence a practitioner would pick (iv). If the reason for (v) is that exact search carries an in-model certificate of zero regret on the cells where it runs, say so; otherwise say that (iv) is equally supported and that the choice is a point estimate. Round 7's M3(d) asked for this and it is not done.

**S2. Cities under the proposal.** "Two of five cities carry the estimate" (abstract, Sec. 1, 7.3, 8.1-8.3) is a statement about pipeline (0), which counts the 28% skipped cells as zero gain. Skipping is 50.5% in Shanghai and 44.7% in Chongqing against 1.5% in Jilin, so the weak cities are the ones with most zero-filled cells. The text notes that the ranking is the same on non-skipped cells (ESM Table S38) and that Chongqing is negative in Table 4, but Chongqing's increment under the proposal is +0.55 per base cell (S61), enough to turn -0.51 into about +0.04. Add one sentence (or a column in Table 4) giving each city's gain under (v), or state that the city ranking is conditional on how skipped cells are treated.

**S3. "60.5% of the uncertified cells" (7.2).** 6,799 improvable cells over 11,245 uncertified base cells includes the 3,788 cells where no exact search was run. Over the 7,457 uncertified cells where search ran, the share is 91%. The sentence is correct as a lower bound (the text says so), but the more informative number is 91%, and Jilin's 91.6% in Table S18 uses the same denominator problem in the other direction. State the denominator.

**S4. Multiplicity at city level.** The Yantai contrast of (iv-c) against (v) (-0.76 pp, "p < 0.001", 7.2) is one of 15 city-level contrasts (3 contrasts x 5 cities) and is a post hoc pipeline comparison. Call it exploratory or give the Holm-adjusted value; the pooled Holm is over three contrasts only. Same for "(v) minus (0) Yantai p < 0.001".

**S5. Table 2 caption and the conversion of times.** "Sum of per-cell wall times over all 13,524 cells on one machine" should read "on the machine of the headline run"; add that LP and certificate seconds on the certified cells were measured on a faster machine and rescaled by 1/0.533 (ESM S16.15 mentions the rerun but not the rescaling of LP seconds; the effect is 13 s of 89 s in (iv)). Also note that the split of each status's headline screen seconds by the rerun's part shares assumes the shares do not depend on the machine (reasonable; one clause).

**S6. Loss rate of adopted certificate changes** (round-7 S5, optional): add "67.6% of the adopted changes lose" in 7.4 (`r5_numbers.txt`), because "adopts 62%" otherwise reads as a quality filter.

**S7. Table 6 / 7.4 wording.** "On the 7,457 cells in which exact search runs" excludes the 2,261 certified cells, where exact search also ran (13 s); say "the 7,457 uncertified cells in which exact search runs".

**S8. p. 28 after the placeholders.** The page is full (conclusion plus five declarations). Filling the LLM-use statement and the repository URL can move "Author contribution" to p. 29; that still satisfies "text ends by p. 28" only if the declarations are not counted as text. Recheck after filling.

## 5. Nits

- n1. Holm p for Yantai in Table 4 and 7.3 is printed "<0.001"; the source is 0.0010 (raw 0.0002, which is two exceedances in 10,000 resamples, i.e. at the resolution of the bootstrap). Print "0.001" (or "about 0.001"). Same for "p < 0.001" in the (v)-(0) and (iv-c)-(v) Yantai contrasts (raw 0.0002 and 0.0006).
- n2. `sec_evidence.tex:19`: "(2,619 seconds, 0.76% [0.48, 1.03]); The proposal on every cell" has a stray semicolon and capital.
- n3. Table 2 lists (v) before (iii); the labels (i)-(v) are in the order in which they were defined, which the reader does not know. Renumber in table order, or add "(labels follow the order in which the pipelines were defined)".
- n4. "Cell" is still undefined in the abstract (round-7 N8); "13,506 cells" is the first number a reader meets.
- n5. Abstract is 249 words (limit 250); any added clause (M1, M3) will exceed it. Cut "(not shown equivalent)" or shorten the Yantai/post hoc clause when editing.
- n6. The `.tex` source still has `r5`, `r6`, `r7` in file names and labels (`tab_r7_pipes`, `tab:r5-sens`, `sec:r3-*`), invisible in the PDF; ESM S16.15's text mentions "Section S16.14" for the time of the bound while the table captions refer to "Table S56"; consistent but easy to trip over.
- n7. ESM is 54 pp (round 7: 52). No limit appears in `ORSP_GUIDELINES.md`; if the portal states one, ESM S10 and S13 are the cuts.
- n8. 7.4: the certificate's "2,000 draws, delta = 0.05" is in the text but the corresponding interval is not (span from the single-route envelopes); optional.

## 6. Numbers checked (40; all match unless noted)

Main-text number first, then source.

1. Abstract 16.7% certified of 13,506 vs `r5e_status_shares.csv` 0.1674; skipped 28.0% (0.2805); unfinished 5.7% (0.0569).
2. Headline 0.74 [0.39, 1.09], 0.44 [0.23, 0.65], weekly [0.24, 0.66] vs `r6_numbers.txt` (0.743 [0.391, 1.092]; 0.438 [0.230, 0.647]; [0.238, 0.658]) and `r7_d_pipelines.csv` row (0) pooled.
3. 6,799 changed of 13,506 (50.3%) vs `r3_numbers.txt` / `r6_numbers.txt`.
4. Table 4, all five cities and Holm p: Jilin 68%, 1.09 [0.13, 2.06], 2.00 [0.25, 3.74], 0.10; Yantai 60%, 1.93 [1.11, 2.73], 1.48 [0.85, 2.10], Holm 0.0010 (printed "<0.001", n1); Shanghai 0.44 [-0.22, 1.09], 0.56; Hangzhou 0.49 [-0.43, 1.40], 0.56; Chongqing -0.51 [-1.38, 0.33], 0.56 (`r6_numbers.txt` "headline ...").
5. Table 5 (all ten rows; recomputed from `r6_a_sensitivity.csv` pooled rows): fee 2.5 0.51 [0.18, 0.85], 0.31, -0.12 [-0.26, 0.01], p 0.072, status 6.3%; fee 10 1.28 [0.88, 1.68], 0.72 [0.49, 0.94], +0.28 [0.09, 0.47], p 0.003, 12.8%; speed 15 (13,474 cells) 0.78, +0.02; speed 40 0.65, -0.05; response 4 0.90, 31.5%; response 15 0.68; random bays 0.50 [0.25, 0.76], 0.26 [0.13, 0.39], -0.18, 55.5%; emergency fee 20 0.82 [0.60, 1.04], 0.71, +0.27 [0.07, 0.47], p 0.0066; fee 80 0.93 [0.36, 1.49], 0.35, -0.09; km 0.20 0.71, 0.40, -0.04, 0.6%.
6. "Factor of about three": 0.72/0.26 = 2.77; "extend up to 0.24 pp from their point estimates": response 4 min +0.07 [-0.17, 0.31] gives 0.24.
7. Table 2 times: (0) 2,588 = 2,574 + 13; (i) 37,183 = 34,608 + 2,574; (iii) 34,684 = 34,608 + 76; (iv) 89 = 76 + 13; (v) 2,619 = 2,588 + 31; (ii) 6,956 = (53 + 4,297) + 2,574 + 31, against `r7_d_pipelines_headline_machine.csv` and `r7_d_components.csv`.
8. Table 2 gains: (ii)/(v) 1.29 [0.81, 1.76], 0.76 [0.48, 1.03], weekly [0.43, 1.08]; (iii)/(iv) 1.23 [0.72, 1.73], 0.72 [0.42, 1.02], [0.39, 1.08]; (iv-c) 1.25 [0.82, 1.67], 0.74 [0.48, 0.99], [0.49, 1.00] (`r7_numbers.txt`).
9. Contrasts: (iv)-(v) -0.036 [-0.098, 0.028], Holm 0.54; (iv-c)-(v) pooled -0.021, Holm 0.81, Yantai -0.759 [-1.181, -0.342]; (v)-(0) +0.322 [0.114, 0.519], Holm 0.0066 ("0.007"), Yantai 1.293 (`r7_numbers.txt`).
10. Timing ratios on the headline machine: 1.673 ("1.7"), 13.358 ("13.4"), 0.8748 ("87%"), 14.4 ("14 times"); part shares 99.875% ("99.9%"), 97.0% certified, 99.9% skipped; 53 s and 13 s on certified cells; median product 3 and 288 (R7, `r5_numbers.txt`). The mixed-machine 0.88/7.1 do not appear in the paper.
11. Increment of (v) over (0): 0.546 [0.194, 0.885] per base cell; 1.948 [0.687, 3.180] per skipped cell; 0.633 [0.226, 1.026] of skipped cells' prior; Yantai share 0.657, Shanghai 0.215, Chongqing 0.169, Jilin -0.018, Hangzhou -0.023 (`r7_i_increment.csv`; Table S61 reproduces them). Basis of M1.
12. Certified-cell LP: 3 of 2,279 changed (0.13%), solved 99.2%, 0 adopted, gain 0 (`r7_l_certified_lp.csv`; Table S58).
13. Table S56 deciles: bound seconds sum to 34,608; exact-search column sums to 2,573 (text 2,574); 30,840 s in deciles 8-10 (4,324 + 8,224 + 18,292 = 30,840).
14. Table 3 (operating curve): bins 1,413 / 1,086 / 2,419 / 1,791 / 748, means -0.06, -1.15, 1.22, 3.32, 3.31, changed 80/94/94/95/93%, lose 71/80/75/69/64%; total 9,718 = 2,261 + the bins; Spearman -0.094 [-0.128, -0.064]; rule +0.171 [-0.089, 0.419], p 0.185 ("0.19"), 50.8% vs 71.5% ("51% vs 71%") (`r6_numbers.txt`; Table S55).
15. Sec. 7.2 city skip rates 1.5 / 50.5 / 44.7% and certified range 10.8-25.5% vs `r5e_status_shares.csv` (0.0153, 0.5055, 0.4466; 0.1077-0.2548). Note: the "60.5% of the uncertified cells" is 6,799/11,245 (S3).
16. Daily series: min -4.345, max 4.653, 31 negative days, lag-1 -0.225; even/odd 0.279 / 1.204, difference -0.925 [-1.611, -0.296], p 0.009; shuffle p 0.0087 (`r4_numbers.txt`, `r5_numbers.txt`).
17. Concentration: median -0.0391, share positive 0.2618, top 5% 1.852, bottom 5% 1.686 (the text writes 185% and -169%; sign convention of the file column) (`r4_numbers.txt`).
18. Capacity: p75 0.976 [0.547, 1.396], 1.029%; p90 0.426 [0.094, 0.764], 0.855%, weekly [-0.013, 0.876]; overflow 0.181, 0.077; median 0.358 overflow ("36%") (`r6_numbers.txt`).
19. Section 7.4 and Table 6: skipped LP 1.95 [0.69, 3.18], 0.63 [0.23, 1.03]; certificate 1.80 [0.78, 2.80], 0.59; searched exact 1.35, LP 1.24, difference -0.11 [-0.30, 0.09], p 0.27; certificate +0.01 [-0.33, 0.33], p 0.96; augmented 1.29, 0.76; Jilin 43 skipped cells (`r5_numbers.txt`, `r7_i_increment.csv`).
20. Per-city skipped base cells 43 / 626 / 1,380 / 727 / 1,012 sum to 3,788 (`r7_i_increment.csv`); cell counts 2,810 + 2,886 + 2,730 + 2,814 + 2,266 = 13,506.
21. Table S60 contrasts by city (Jilin 0.050, Yantai -0.131 [-0.274, 0.002], p 0.054, ...) vs `r7_numbers.txt`.
22. Abstract word count: 249 (limit 250); keywords 6 (limit 4-6).
23. Tightness: 6,689 solved, 6,353 positive, median 1.26, 40% within 10%, 77% within 2x (`r5_numbers.txt`; unchanged from round 7).
24. Certified/aligned-law check: 18 of 2,261 (0.80%), mean 0.15, max 0.56 (`r4_numbers.txt`).
25. Cover letter numbers: 0.44% [0.23, 0.65], ten variants, factor of about three, two of five cities, 13,506 cells, 92 days; BATON DOI as in the manuscript's note.

Cross-checks of text against ESM: Sec. 7.2 "Table S57" (parts), S58-S61 labels resolve to the tables described; "Tables S40 and S39" for the city shares/leave-out; ESM S17.2 "every other day (6,730 cells)" matches 7.3.

## 7. Overall assessment

**Correctness.** I found no wrong number in the tables or the text. The two description errors (M2, the Yantai attribution in M1) change no result. The hand-checked theory (Table 1, Proposition 1) was verified in round 7 and is unchanged.

**Statistical honesty.** Good and improving: one interval convention with the exceptions listed, ten sensitivity variants with Holm, the day-cluster and weekly-block intervals, "not an equivalence result", "not pre-specified" at every recommendation, and the even/odd instability reported without explanation. What remains is the attribution (M1), the cap (M3), the untested choice of (v) over (iv) (S1), the zero-filled skipped cells behind the city ranking (S2) and post hoc city-level p-values without adjustment (S4).

**Contribution and fit.** Unchanged from round 7: a sharp bound with a sharpness statement, an NP-completeness result, and an unusually candid calibration against recorded data. A strict editor can still read it as an OR-theory paper with a modest empirical section whose theory lives in a 54-page Online Resource, and the "data-driven" element as a model-based certificate on recorded geometry; the paper says plainly what is modelled. Not an error, a scope risk.

**Order of work.** (1) Wording only, no compute: M1, M2 (definition and five captions), the M3 clause, n1, n2, n5, S3, S7. (2) Short text additions: S1, S2, S4, S5, S6. (3) Rebuild both PDFs and check that the text still ends on p. 28 and the abstract stays at or below 250 words. (4) Author items (placeholders) and recheck p. 28.
