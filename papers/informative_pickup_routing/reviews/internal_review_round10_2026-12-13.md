# Internal referee report, round 10: OR Spectrum special issue "Data-Driven Optimization"

Date: 2026-12-13. Read-only review of `submission_orsp/` as committed in `e1527190` (PDFs built 2026-12-13 00:20 UTC): `ipr_orsp.pdf` (30 pp; text and declarations end on p. 29, references p. 29-30), `ESM_1.pdf` (56 pp), `cover_letter.tex/.pdf` (dated 13 December). Checked against `reviews/internal_review_round9_2026-12-13.md`, `R5..R8_RESULTS.md`, `manuscript_results/r{5,6,7,8,9}/`, `submission_orsp/r4..r9_numbers.txt`, `make_orsp_r9_tables.py`, `ORSP_GUIDELINES.md`. Nothing edited or committed. The three author placeholders (LLM statement, repository URL, LaDe/OSM licence) are not counted as defects.

## 1. Verdict

**READY TO SUBMIT after trivial touch-ups (no MUST items; at most "minor" in the sense of the SHOULD list below).** All round-9 SHOULDs and nits are resolved in text and tables. I found no wrong number among 28 spot checks (section 5). Abstract 246 words (limit 250), six keywords, Statements and Declarations present before the references, numbered citations, Online Resource 1 named ESM_1.pdf and cited throughout, no unresolved references ("??") in either PDF. Absolute times are headline-machine seconds everywhere; the one rescaled item is disclosed in the Table 2 caption.

Estimated outcome at the journal (unchanged in kind from round 9, because the risks are scope and contribution, not execution): accept as is 5%, minor revision 30%, major revision 40%, reject 25%. Reject risk: the data-driven element is a model fitted to recorded counts on top of modelled standbys, observation and costs; the headline benefit is small (0.44%) and carried by two cities (Yantai alone Holm-significant); the paper's own results say its main algorithmic product (the bound) saves no compute. The candour is its strength and its exposure.

## 2. Status of round-9 items

| Item | Status | Evidence |
|---|---|---|
| S1 one-sided trim | Resolved | Sec. 7.3 "Wins and losses" (`sec_evidence.tex`, Wins and losses paragraph): "without the 100 smallest it is 1.17, and dropping 100 in each tail leaves 0.71 [0.42, 1.02]" (`r4_numbers.txt`: 0.710 [0.416, 1.018]; 1.174). |
| S2 Table 5 readability | Resolved | Table 5 (p. 23) now `\footnotesize`, `\tabcolsep` 3 pt, all ten rows and the Status column kept; columns are separated and legible (rendered and inspected). `\scriptsize` and the 0.7 pt padding are gone (grep: no `scriptsize`, no `looseness` in `ipr_orsp.tex`/`sec_*.tex`/`preamble_common.tex`). |
| S3 "(v) proof only where search finishes"; proposal vs exact on finished cells | Resolved | Sec. 7.4: "(v) ... provides only where the search finishes (6,689 of the 7,457 ..., 89.7%; the 768 capped cells carry the best plan found in two seconds)"; same in Sec. 8.1. New finished-cells comparison: -0.07 [-0.23, 0.08], -5.4% [-20.7, 6.2], and all-cells -0.11 [-0.30, 0.09], -8.2% [-29.9, 6.3]; ESM Table S (`tab:r9-lpexact`) reproduces `r9_lp_vs_exact.csv` / `r9_numbers.txt` (finished n 6689, exact 1.359, proposal 1.285; capped n 768, -0.422 [-1.689, 0.924]; weighted check (6689x1.359 + 768x1.235)/7457 = 1.346). Sec. 8.1 states "not an equivalence result". |
| S4 Table 2 order/labels | Resolved | Rows grouped (0,i / v,ii / iv,iii,iv-c); caption "Rows are grouped by what runs on which cells, and each group lists the version without the bound first"; (ii) now "Bounds on small cells only". Labels are no longer alphabetic in sequence (see nit n1). |
| S5 "cell" in the abstract | Resolved | Abstract: "A cell is a city, region, day, planning hour, fleet size and window design." |
| S6 abstract estimand | Resolved | Abstract: "gains 0.74 ... counting cells beyond exact search (28 percent) and certified cells as zero." |
| S7 no cross-family correction | Resolved | Sec. 8.2: "No correction was applied across the families of tests ..., and a p-value outside its own Holm family is descriptive"; even/odd instability sentence added. |
| S8 cover letter date | Resolved | `cover_letter.tex`: 13 December 2026. |
| Nits n3-n7 (round 9) | Resolved | 18 cells without a choice stated (Sec. 7.2, Table 2 caption); intro contribution 2 now "not cheaper than search on average"; "per cell with a choice" retained in Table 4 caption (acceptable). |
| Round-8 S8 (p. 28 after placeholders) | Open, low risk | Text and declarations end p. 29 now; filling the LLM statement and URL adds 4-6 lines; the reference list simply starts later. No page limit applies. |

## 3. MUST list

None.

## 4. SHOULD list

**S1. ORCID missing from the title page.** `ORSP_GUIDELINES.md` says the title page gives title, author, affiliation, corresponding e-mail and ORCID. `ipr_orsp.tex` has `\email{...}` but no ORCID (the cover letter has it; no `\orcid` in the author block, and the PDF title page shows none). Add the ORCID (0000-0002-3877-8024) to the author block (sn-jnl supports `\orcid{}`) or confirm Editorial Manager captures it. Not an academic issue, but the guideline text is explicit and a technical check may return the file.

**S2. Table 2 columns still touch.** With `\tabcolsep` 2 pt (`sec_evidence.tex:26`) the numeric columns of Table 2 run together on p. 20 ("2,588 0.74 [0.39, 1.09] 0.44 [0.23, 0.65]", "89 1.23 [0.72, 1.73]"). It is legible, unlike the old Table 5, but it is the one remaining cramped table. Setting 4 pt and a narrower first column (6.1 cm to 5.4 cm) costs nothing, since there is no page limit.

**S3. Abstract on the proposal versus exact search.** "Where both run, the proposal is not detectably different from exact search" is precise, but a skimming editor will read it as equivalence; the interval is -30% to +6% of the exact gain (Sec. 8.1 says "not an equivalence result"). The abstract has 4 spare words: "not detectably different (interval -30% to +6%)" fits, or replace "not detectably different from" by "within noise of" only if you accept the same risk. Optional but cheap.

**S4. "Where exact search runs, the combined bound alone costs 1.7 times that search" (Sec. 7.2).** The 1.673 in `r8_a_ratio_finished.csv` (row "all searched + certified", 9,736 cells) pools the 7,457 searched cells with the 2,279 certified cells on which search was run only afterwards as an audit. The sentence is followed by the finished/capped split, so nothing misleads, but "where exact search runs or is run as a check" would be exact. Optional.

## 5. Nits

- n1. Pipeline labels in Table 2 appear as (0), (i), (v), (ii), (iii), (iv), (iv-c); fine as grouped, but a reader meets (v) before (ii). Renumbering would touch many places; leave as is unless the author wants tidiness.
- n2. `Unknown theoremstyle 'thmstyleone'` and 4-pt font-size substitutions in `ipr_orsp.log` (pgfplots): no visible effect.
- n3. Table S numbering out of order in the text (S62-S65 vs S64, S65 first) from float placement; harmless.
- n4. Intro contribution 3 and Sec. 7.4 both describe the certificate as single-candidate; consistent.
- n5. `r5/r6/r7` strings in `.tex` labels are invisible in the PDF.
- n6. ESM is 56 pp; no ESM limit in `ORSP_GUIDELINES.md`.

## 6. Fresh-read assessment

**Correctness vs data and code.** Every number I traced matches the CSV/numbers files. Cap handling is now explicit and symmetrical: the bound-versus-search timing is shown on finished cells (2.9x, faster on 18.9%) and capped cells (0.84x), the proposal-versus-search gain on finished (n 6,689) and capped (n 768) cells.

**Statistical honesty.** Good. Post hoc status is stated wherever a pipeline is recommended (abstract, Sec. 1, 7.2, 7.4, Table 2 caption, 8.1-8.3); symmetric and one-sided trims both reported; Holm families named, with an explicit statement that no cross-family correction was made; the even/odd split is reported with its limitation; one-city dependence (Yantai 55.4%, with Jilin 85.9%) is in the abstract and conclusion. The headline cell was the one the study opened with, and the paper does not hide it.

**Layout and readability.** Tables 3-6 readable at 100% (Table 5 inspected at 70 dpi on page render, clear). Table 2 is the only tight one (S2). No `\looseness` or `\scriptsize` compression remains. 30 pp main text, no overfull box beyond harmless underfull vbox warnings.

**Front matter and Springer requirements.** sn-jnl, Numbered; abstract 246 words (python count of the `\abstract{}` block) without references; six keywords; decimal headings to three levels; Statements and Declarations (funding, competing interests, data, code, author contribution) before references; Online Resource 1 cited with the S-prefix; DOIs in references (spot-checked via bbl only, not re-verified online); ORCID missing on title page (S1); no figures in the main text so figure-caption rules do not bite; single-blind, author named; cover letter mentions BATON (published) as required.

**Contribution and fit.** Unchanged: two theory results (interaction proposition, sharpness of the price bound; NP-completeness), a calibrated negative-leaning empirical study on recorded appointments. Fit is arguable (data-driven only through fitted count laws and menus), and the cover letter and Sec. 3.3/8.2 delimit the recorded versus modelled inputs. This is the main acceptance risk, not an error.

## 7. Numbers checked (28; all match)

1. Abstract/Table 4/Table 2 headline 0.74 [0.39, 1.09], 0.44% [0.23, 0.65], weekly [0.24, 0.66]: `r7_numbers.txt` (0.743 [0.391, 1.092], 0.438 [0.230, 0.647], wk7 [0.238, 0.658]).
2. 6,799 changed of 13,506 (50.3%); 60.5% of 11,245; 91.2% of 7,457: `r8_d_improvable.csv` (0.6046, 0.9118).
3. 16.7% certified, 28.0% skipped, 5.7% capped (768/13,506 = 0.0569); 2,261 + 7,457 + 3,788 = 13,506.
4. Pipeline times 2,588 / 37,183 / 2,619 / 89 / 1,767 / 6,956 / 34,684 and gains 1.29, 1.23, 1.25: `r7_numbers.txt`; ratio 37,183/2,588 = 14.4.
5. Bound versus search: 6,689 cells, 2,988/1,033 = 2.89, faster on 18.9%; capped 768, 1,288/1,542 = 0.84, 75.4%; all 4,328/2,588 = 1.67: `r8_a_ratio_finished.csv`.
6. Contrasts (iv)-(v) -0.036 [-0.098, 0.028] Holm 0.54; (iv-c)-(v) Yantai -0.759 [-1.181, -0.342], p 0.0006; pooled -0.021, Holm 0.81; (v)-(0) +0.322 [0.114, 0.519], Holm 0.0066; Yantai share 0.657; per-base-cell increment 0.546 [0.194, 0.885]; per skipped cell 1.948 [0.687, 3.180]: `r7_numbers.txt`.
7. r9 comparison: 6,689 finished, exact 1.359, proposal 1.285, difference -0.074 [-0.232, 0.079], -5.4% [-20.7, 6.2]; all 7,457: 1.346 / 1.237, -0.110 [-0.303, 0.087], -8.2% [-29.9, 6.3]; 6,689/7,457 = 0.897: `r9_numbers.txt`.
8. Weighted-mean consistency of the r9 split (exact 1.346, proposal 1.236).
9. Table 4 city rows (Jilin 1.09/2.00/0.10, Yantai 1.93/1.48/0.001, Shanghai 0.44/0.15/0.56, Hangzhou 0.49/0.23/0.56, Chongqing -0.51/-0.32/0.56): `r8_c_city_gains.csv`, `r4_numbers.txt`.
10. Table 5 (10 rows) against `r6_numbers.txt` and Holm over ten: transfer 10 0.003 x 10 = 0.03 (0.032); emergency fee 20 Holm 0.059; random bays status shares 0.643/0.334/0.022 vs 0.167/0.552/0.280; Yantai -0.803, Chongqing +0.528; 0.898 matched cells.
11. 0.53 of mean fitted regret: 1.48/2.77 = 0.534.
12. Mean realised cell cost 170: 0.743/169.8 = 0.438%.
13. Trims: top-100 dropped 0.280 [-0.026, 0.594]; symmetric 0.710 [0.416, 1.018]; smallest 100 dropped 1.174: `r4_numbers.txt`.
14. Leave-out: without Yantai 0.42 [0.02, 0.85]; without Yantai and Jilin 0.18 [-0.26, 0.62]; shares 55.4% + 30.5% = 85.9%.
15. Even/odd days 0.28 / 1.20; difference -0.93 [-1.61, -0.30], p 0.009.
16. Capacity: 0.80, 0.72, 0.74, 0.98, 0.43; p75 - p90 = 0.55 [0.12, 0.96], Holm 0.047.
17. Table 6 (`tab_r5_methods.tex`) against 7,457 / 3,788 / 13,506 blocks: 1.95 [0.69, 3.18], 1.80, 1.35 vs 1.24 (-0.11), certificate +0.01, headline-to-proposal +0.55 [0.19, 0.89].
18. LP on 3,788 skipped cells: median 7 ms, 31 s total, plan changed 99%; certificate adopts 62% with 67.6% losing.
19. Certified cells: 2,279 rows (2,261 base + 18 no choice); proposal changes 3 plans, certificate none: `r7_l_certified_lp.csv`.
20. Validity and tightness: 6,689 finished, 6,353 positive regret, median 1.26, within 10% 40%, within 2x 77%.
21. Bins sum: 2,261 + 1,413 + 1,086 + 2,419 + 1,791 + 748 = 9,718 (= 7,457 + 2,261).
22. Recorded/EDD comparisons -0.54, -0.41, 1.29, 2.12, 1.15; 20.3% outside the menu; strict subset 4,076 cells (30%).
23. 13,524 = 13,506 + 18 (Table 2 caption).
24. 7.5 panel: 693 of 768 certified, 57 more than row-state, 96 combinations x 8 = 768.
25. Abstract: 246 words (python); six keywords.
26. Discussion: -30% to +6% (all searched) and -21% to +6% (finished) match -29.9/6.3 and -20.7/6.2.
27. Cover letter: 13,506 cells, 92 days, 0.44% [0.23, 0.65], ten variants, factor of about three, BATON DOI.
28. Absolute times: no mixed-machine times (83, 0.88, 7.1 s) in the main text or the ESM tables checked; (iv) is 89 s, not 83.

## 8. Pre-submission checklist for the author

1. Add ORCID to the title-page author block (S1).
2. Optional layout tweak of Table 2 padding (S2); rebuild `ipr_orsp.pdf` and `ESM_1.pdf`.
3. Optional abstract tweak (S3) and the "where exact search runs" wording (S4).
4. Decide the LLM-use statement; fill [repository URL]; decide the licence line (author items). Rebuild and check that references still start after the declarations.
5. Run `build.sh` twice so the cross-references to ESM_1 resolve; confirm no "??" (currently none).
6. Upload through Editorial Manager (special issue, not Open Choice): LaTeX source with `sn-jnl` style files, bibliography, compiled PDF, ESM_1.pdf named exactly so, cover letter. Mention BATON in the cover letter (done).
7. Freeze the folder and tag the submission commit; update `STATUS.md` and `CLAUDE.md` after submitting.
