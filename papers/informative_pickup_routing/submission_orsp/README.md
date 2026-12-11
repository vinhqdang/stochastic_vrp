# OR Spectrum submission package (special issue "Data-Driven Optimization")

Title: *When is it worth optimising the first visit? Screening standby dispatch from appointment logs in last-mile
parcel collection*. Single author. The working manuscript one directory up (`informative_pickup_routing.tex` and its
`\input` files) is untouched and remains the research record; this folder is the submission version.

## Manifest

| File | Content |
| --- | --- |
| `ipr_orsp.tex` | Main article: front matter, abstract (244 words), keywords, Statements and Declarations, bibliography |
| `sec_intro.tex`, `sec_model.tex`, `sec_data.tex`, `sec_mechanism.tex`, `sec_screen.tex`, `sec_search.tex`, `sec_evidence.tex`, `sec_discussion.tex` | Sections 1-8 of the article (`\input` by `ipr_orsp.tex`); Section 8 holds the implications, limitations and conclusion |
| `ESM_1.tex` | Online Resource 1 (compiles to `ESM_1.pdf`; 10 pt, 2.2 cm margins) |
| `esm_notation.tex`, `esm_screen.tex`, `esm_exact.tex`, `esm_hardness.tex`, `esm_exante.tex`, `esm_experiments.tex`, `esm_lade.tex`, `esm_audit.tex`, `esm_snapshot.tex`, `esm_lookahead.tex` | Sections S1-S17 of Online Resource 1: notation (S1); price-envelope algorithms, sharpness, refinements and proofs (S2-S9); exact algorithms (S10); hardness (S11); proof for the proposal (S12); additional computational experiments (S13); recorded pickup counts (S14); independence check, audit counts and published-tour panel (S15); snapshot experiments at H = 20 (S16); look-ahead sensitivity at H = 60 (S17) |
| `../make_orsp_r1_tables.py`, `make_orsp_r2_tables.py`, `make_orsp_r3_tables.py`, `make_orsp_r4_tables.py`, `make_orsp_r5_tables.py` | Table generators, one per analysis stage; each reads CSV files in `../manuscript_results/` and writes `tab_*.tex` and a numbers file (`r2_numbers.txt`, `r3_numbers.txt`, `r4_numbers.txt`, `r5_numbers.txt`). Never edit the tables by hand. Run in numerical order |
| `make_orsp_r5_tables.py` | Writes `tab_r5_*.tex`, `fig_r5_daily.pdf` and `r5_numbers.txt` from `../manuscript_results/r5/*.csv`. It also parses `../manuscript_results/r5/r5_tables.md` for the leave-two-cities-out gains at p75 and p90, the bound-validity line and the winsorising mass (no CSV holds them); `r5_numbers.txt` flags these. The r5 bootstraps use 10,000 resamples (seed 0), the earlier tables 2,000, so a last digit can differ |
| `tab_r1_*.tex` ... `tab_r5_*.tex` | Generated tables (the main article uses `tab_r3_screen`, `tab_r4_head`, `tab_r4_cap`, `tab_r4_decomp`, `tab_r5_curve`, `tab_r5_sens`, `tab_r5_contrast`, `tab_r5_methods`; the others are in Online Resource 1; some older files are no longer input) |
| `fig_r3_gain.pdf`, `fig_r5_daily.pdf` | Histogram of the realised gain of changed cells; histogram of the daily gain |
| `title_page.tex` | Title page (author, affiliation, e-mail, ORCID, acknowledgements: none) |
| `references.bib` | Bibliography (published works and data citations only) |
| `preamble_common.tex` | Macros shared by both documents, including the `\todophase` marker |
| `sn-jnl.cls`, `sn-basic.bst` | Template files (see "Template status") |
| `build.sh` | Builds everything |
| `ipr_orsp.pdf`, `ESM_1.pdf`, `title_page.pdf` | Compiled output |

## How to build

```
sh build.sh
```

`ipr_orsp` and `ESM_1` cross-reference each other with `xr-hyper` (the article cites Online Resource 1 sections
as "S2" and so on, and the Online Resource cites article equations), so each is compiled twice, alternately, with
`bibtex` after each. Requires a TeX Live with `pdflatex`, `bibtex`, `pgfplots`, `xr-hyper`. Build files (`.aux`,
`.log`, `.bbl` ...) are ignored by `.gitignore`. Hide the TODO boxes by setting `\showtodosfalse` in
`preamble_common.tex`.

## Page counts (2026-12-11 build)

Article: 30 pages in total (`ipr_orsp.pdf`); the conclusion ends on page 28, the Statements and Declarations start on page 29 and the references follow.
Online Resource 1: 48 pages.

## What moved where

| Material (working manuscript) | Now |
| --- | --- |
| Introduction, related work | Rewritten around the last-mile collection problem (Section 1); related work shortened, 9 references added; technical related work (Tutte polynomial, treewidth, Benders) moved to Online Resource S1 |
| Model, Prop. 1 (interaction), Prop. 2, Table 1 example, Fig. 1 | Sections 2 and 4, text unchanged apart from a notation table and the section heading |
| New | Section 3 "From appointment logs to the screen" |
| Price-envelope screen, regret certificate | Section 5, rewritten 2026-12-07 (explicit price classes, Lemma 1, sharpness statement); algorithms and proofs in S1-S2; refinements (probability tier, finite-sample bounds, uncertain eligibility) in S3 |
| Advance-information bound and optimal coupling | Section 6.2 (the bound is optimal within the relaxation class, not tight to the optimum; example added) |
| NP-hardness | Statement (Theorem 4) in Section 6.1; proof, strong hardness and the uniform-probability polynomial case in Online Resource S2 |
| Local-state LP and rounding theorem | Statement in Section 6.4; proof and sharpness in S3 |
| Paired-sample certificate | Section 6.5, rewritten 2026-12-07 (explicit one-route bounds, range lemma, sample-size derivation); proofs in S4-S5 |
| LaDe appointment audit | Section 7.1 (lead evidence; construction details shortened, see Section 3) |
| Published-tour (Gehring-Homberger) panel, controlled connected menus | Sections 7.2 and 7.3 (robustness) |
| Road-network replay, operating outcomes, staging, historical workload replay | Online Resource S13.1; summarised in Section 7 |
| Branch-and-bound, scenario MILP, Benders, profile separation, sparse-rank hardness and treewidth oracle, corridor oracle, union-graph approximation scheme | Online Resource S1 |
| Solver benchmarks, external VRPTW | Online Resource S13 |
| Discussion | Section 8: implications, limitations, conclusion |

Every number in new text was copied from the working manuscript or its archived results (`../manuscript_results/`).
Theorem statements are unchanged. Not moved and not in the submission: Citi Bike, `BENCHMARK.md`,
`FLEET_BATCHES.md`, `ROUTE_MENUS.md` and `TWO_EPOCH_DISPATCH.md` results (side notes, not claimed).

## Open items

The four TODO-PHASE2 boxes are replaced by phase 2 content (Sections 3.4-3.6, 7.1-7.2, Online Resource 1 Section S5). Tables `submission_orsp/tab_*.tex` are generated from `manuscript_results/phase2` by `make_orsp_phase2_tables.py`; the E4 bootstrap interval comes from `run_phase2_e4_ci.py` (run it first).

Author decisions:
- The statement required by Springer policy (see `../ORSP_GUIDELINES.md`): a comment marks the place in `ipr_orsp.tex`. Nothing is written.
- `[repository URL]` in the Code availability statement.
- Confirm the "Author contribution" wording, the LaDe licence and whether the Hugging Face dataset has a DOI (`../VERIFY_CITATIONS.md`).
- Figures: Fig. 1 is a `pgfplots` figure drawn in the source; Springer asks for separate files named `Fig1.eps` or similar and 84/174 mm widths. Export before upload.
- Cover letter: mention BATON (in press) and the shared City plan cache used by the replays in Online Resource S4, and run a text-overlap check against TEMPO (plan items 9 and 10).

Possible error found in the working manuscript: none in the theorem statements. Two points to know. (1) The
screen section refers to equation `eq:clone-reward`, which sits in the sparse-rank part; it is now cited as
Online Resource Eq. (S7). (2) The arXiv preprint of Sixta and Rosenthal is named in the text of Section 1 only and is not in `references.bib` (see `../VERIFY_CITATIONS.md`).

## Template status

The Springer Nature LaTeX template could not be downloaded from CTAN (no `sn-jnl` package) or from
springernature.com (the template archive is not served to scripts). `sn-jnl.cls` (v0.1, 2019/11/18) and the bst file
were taken from the public `rstudio/rticles` repository, which redistributes Springer's files under the LaTeX Project
Public License. The bst file in that repository carries the header `spbasic.bst`; it is the Springer basic numbered
style, renamed `sn-basic.bst`, and has not been compared with the file in the current official template. Before
submission, replace both files by the current official `sn-jnl.cls` and `sn-basic.bst` from the Springer Nature
template and rebuild. The class option `Numbered` gives numbered square-bracket citations as required. The class
loads the fonts as Computer Modern with some size substitutions (harmless font warnings).
