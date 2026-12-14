# OR Spectrum submission package (special issue "Data-Driven Optimization")

Title: *Selecting the first pickup in last-mile parcel collection with standby vehicles*. Single author. The working manuscript one directory up is untouched and remains the research record; this folder is the submission version.

## Manifest

| File | Content |
| --- | --- |
| `ipr_orsp.tex` | Main article: front matter, abstract (250 words), keywords, Statements and Declarations, bibliography |
| `sec_intro.tex`, `sec_model.tex`, `sec_mechanism.tex`, `sec_screen.tex`, `sec_search.tex`, `sec_data.tex`, `sec_evidence.tex`, `sec_discussion.tex` | The six sections of the article (`\input` by `ipr_orsp.tex`): 1 Introduction; 2 Model (`sec_model`, with `sec_mechanism` as Section 2.3, Information and access under competition); 3 Methods: certification bound and search (a short lead-in in `ipr_orsp.tex`, then `sec_screen` = 3.1 and `sec_search` = 3.2); 4 Data: from appointment logs to model inputs (`sec_data`; it follows Methods because it describes how the inputs of the bound are built); 5 Evidence; 6 Discussion and conclusion. All `\label`s are unchanged, so the Online Resource cross-references (xr) resolve to the new numbers |
| `ESM_1.tex` | Online Resource 1 (compiles to `ESM_1.pdf`; 10 pt, 2.2 cm margins) |
| `esm_notation.tex`, `esm_screen.tex`, `esm_exact.tex`, `esm_hardness.tex`, `esm_exante.tex`, `esm_experiments.tex`, `esm_lade.tex`, `esm_audit.tex`, `esm_snapshot.tex`, `esm_lookahead.tex`, `esm_why.tex` | Sections S1-S18 of Online Resource 1: notation (S1); price-envelope algorithms, sharpness, refinements and proofs (S2-S9); exact algorithms (S10); hardness (S11); proof for the proposal (S12); additional computational experiments (S13); recorded pickup counts (S14); independence check, audit counts and published-tour panel (S15); snapshot experiments at H = 20 (S16); look-ahead sensitivity at H = 60 (S17) |
| `../make_orsp_r1_tables.py`, `make_orsp_r2_tables.py`, `make_orsp_r3_tables.py`, `make_orsp_r4_tables.py`, `make_orsp_r5_tables.py` | Table generators, one per analysis stage; each reads CSV files in `../manuscript_results/` and writes `tab_*.tex` and a numbers file (`r2_numbers.txt`, `r3_numbers.txt`, `r4_numbers.txt`, `r5_numbers.txt`). Never edit the tables by hand. Run in numerical order |
| `make_orsp_r6_tables.py` | Writes `tab_r6_*.tex` (sensitivity, split, operating curve, pipelines, headline, capacity, and the Online Resource tables) and `r6_numbers.txt` from `../manuscript_results/r6/*.csv` and the r3 to r5 files. The r6 bootstraps use 10,000 resamples (seed 0). Run it last |
| `make_orsp_r7_tables.py` | Writes `tab_r7_*.tex` (the pipeline table of the article; the timing shares, pipeline contrasts, increment by city, proposal and certificate on certified cells, and the two combined-bound-only pipelines of Online Resource S16.15) and `r7_numbers.txt` from `../manuscript_results/r7/*.csv` and `../manuscript_results/r5/r5b_c_screen_timing.csv`. All absolute seconds are headline-machine seconds (`r7_d_pipelines_headline_machine.csv`); the faster machine of the r7 rerun contributes only shares and measured gains. Run it after `make_orsp_r6_tables.py` |
| `make_orsp_r8_tables.py` | Writes `tab_r8_city.tex` (gain by city under pipelines (0), (v), (iv)), `tab_r8_agree.tex` (LP plan against exact-search plan), `tab_r8_ratio.tex` (combined bound against exact search by search outcome) and `r8_numbers.txt` from `../manuscript_results/r8/*.csv` (written by `../run_r8_stats.py`). The Holm (15 cities) column of `tab_r7_contrasts.tex` is written by `make_orsp_r7_tables.py` from `r8_e_city_contrasts_holm.csv`; `tab_r6_sens_wk.tex` (weekly-block intervals of the sensitivity table) is written by `make_orsp_r6_tables.py`. Run order: r6, r7, r8 |
| `make_orsp_r9_tables.py` | Writes `tab_r9_lpexact.tex` (proposal minus exact search by city, where the search finished or was capped) and `r9_numbers.txt` from `../manuscript_results/r9/r9_lp_vs_exact.csv` |
| `make_orsp_r5_tables.py` | Writes `tab_r5_*.tex`, `fig_r5_daily.pdf` and `r5_numbers.txt` from `../manuscript_results/r5/*.csv`. It also parses `../manuscript_results/r5/r5_tables.md` for the leave-two-cities-out gains at p75 and p90, the bound-validity line and the winsorising mass (no CSV holds them); `r5_numbers.txt` flags these. The r5 bootstraps use 10,000 resamples (seed 0), the earlier tables 2,000, so a last digit can differ |
| `tab_r1_*.tex` ... `tab_r5_*.tex` | Generated tables (the main article uses `tab_r3_screen`, `tab_r4_head`, `tab_r4_cap`, `tab_r4_decomp`, `tab_r5_sens`, `tab_r5_contrast`, `tab_r5_methods`; the others are in Online Resource 1; some older files are no longer input) |
| `make_orsp_figs.py` | Generates `fig_pipes.pdf`, `fig_city.pdf` and `fig_curve.pdf` (main-text figures 2, 3 and 5) from the archived result CSVs in `../manuscript_results/` (nothing typed by hand). Run from this folder: `python3 make_orsp_figs.py` |
| `fig_pipes.pdf`, `fig_curve.pdf`, `fig_city.pdf` | Compute time and gain of the seven pipelines (Sec. 5.2); gain by size of the combined bound (Sec. 5.2); gain by city under three pipelines (Sec. 5.3) |
| `fig_map_cities.pdf`, `fig_map_case.pdf`, `fig_why.pdf` | Main-text Figures 6, 7 and 8 (Sec. 5.4; Figures 6 and 7 are drawn on OpenStreetMap tiles, see Map figures below; "Where and why a change of first visit pays"): regions of the five cities coloured by gain per base cell; one real Yantai win cell and one loss cell; outcome mix and dispatch value of the changed cells |
| `fig_why_esm.pdf` | Online Resource 1 Figure S3 (Section S18): overflow tercile by routes-versus-standbys, and standby reach (the null results) |
| `make_orsp_maps.py` | Writes the four figures above, `../manuscript_results/r10/r10_why.csv`, `r10_why_contrasts.csv`, `r10_regions.csv`, `r10_cells.json` and `r10_tables.md` (every number in Sec. 5.4). About 2 minutes when `r10/reach_by_cell.csv` exists (`--maps-only` redraws only the two map figures and leaves the other outputs untouched); do not use `orsp_reach.py --force` unless the covariates must be rebuilt (about 10 minutes, 4 cores) |
| `orsp_capture.py`, `orsp_reach.py` | Helpers of `make_orsp_maps.py`: cell reconstruction through the headline code path (`run_r2_snapshots._run`), and the reachability / dispatch-value covariates for every cell |
| `make_orsp_r10_tables.py` | Writes `tab_r10_why.tex`, `tab_r10_contrasts.tex`, `tab_r10_regions.tex` and `tab_r10_cases.tex` (Online Resource S18) from the r10 CSV and JSON files; nothing typed by hand |
| `fig_r3_gain.pdf`, `fig_r5_daily.pdf` | Histogram of the realised gain of changed cells (main text, Figure 4, Sec. 5.3); histogram of the daily gain (Online Resource 1). Figure 1 (the decision problem) is TikZ inside `sec_model.tex` |
| `title_page.tex` | Title page (author, affiliation, e-mail, ORCID, acknowledgements: none) |
| `references.bib` | Bibliography (published works and data citations only) |
| `preamble_common.tex` | Macros shared by both documents, including the `\todophase` marker |
| `sn-jnl.cls`, `sn-basic.bst` | Template files (see "Template status") |
| `build.sh` | Builds everything |
| `ipr_orsp.pdf`, `ESM_1.pdf`, `title_page.pdf` | Compiled output |

## Upload list

Files that go to the journal (the article is `ipr_orsp.tex`; Online Resource 1 is `ESM_1.pdf`):

- Article source: `ipr_orsp.tex`, `title_page.tex`, `preamble_common.tex`, `sec_intro.tex`, `sec_model.tex`, `sec_data.tex`, `sec_mechanism.tex`, `sec_screen.tex`, `sec_search.tex`, `sec_evidence.tex`, `sec_discussion.tex`, `references.bib`, `sn-jnl.cls`, `sn-basic.bst`
- Online Resource source: `ESM_1.tex`, `esm_notation.tex`, `esm_screen.tex`, `esm_exact.tex`, `esm_hardness.tex`, `esm_exante.tex`, `esm_experiments.tex`, `esm_lade.tex`, `esm_audit.tex`, `esm_snapshot.tex`, `esm_lookahead.tex`, `esm_why.tex`
- Figures: `fig_pipes.pdf`, `fig_city.pdf`, `fig_curve.pdf`, `fig_r3_gain.pdf`, `fig_r5_daily.pdf`, `fig_map_cities.pdf`, `fig_map_case.pdf`, `fig_why.pdf`, `fig_why_esm.pdf`; generators `make_orsp_figs.py`, `make_orsp_maps.py` with helpers `orsp_capture.py`, `orsp_reach.py`, and `make_orsp_r10_tables.py` (optional for the journal)
- Cover letter: `cover_letter.pdf` (source `cover_letter.tex`)
- Compiled files: `ipr_orsp.pdf`, `ESM_1.pdf`
- Tables that are `\input` by the sources above:
- `tab_audit.tex`
- `tab_esm_calib.tex`
- `tab_esm_dispatch.tex`
- `tab_esm_screen.tex`
- `tab_r1_ceiling8.tex`
- `tab_r1_corr.tex`
- `tab_r1_e1flips.tex`
- `tab_r2_e.tex`
- `tab_r2_flips.tex`
- `tab_r3_cmp_city.tex`
- `tab_r3_decomp_city.tex`
- `tab_r3_dist.tex`
- `tab_r3_joint.tex`
- `tab_r3_rule.tex`
- `tab_r3_screen.tex`
- `tab_r3_status.tex`
- `tab_r4_cap_city_h20.tex`
- `tab_r4_cert.tex`
- `tab_r4_city.tex`
- `tab_r4_daysplit.tex`
- `tab_r4_decomp.tex`
- `tab_r4_missing.tex`
- `tab_r4_trim.tex`
- `tab_r5_boot.tex`
- `tab_r5_cityshare.tex`
- `tab_r5_contrast.tex`
- `tab_r5_daily.tex`
- `tab_r5_deciles.tex`
- `tab_r5_evenodd.tex`
- `tab_r5_holm.tex`
- `tab_r5_levels.tex`
- `tab_r5_loo.tex`
- `tab_r5_methods.tex`
- `tab_r5_p90p75.tex`
- `tab_r5_robust.tex`
- `tab_r5_searchcity.tex`
- `tab_r5_skipcity.tex`
- `tab_r5_tails.tex`
- `tab_r5_tight.tex`
- `tab_r6_cap.tex`
- `tab_r6_capstatus.tex`
- `tab_r6_curve.tex`
- `tab_r6_curve_city.tex`
- `tab_r6_deciles.tex`
- `tab_r6_head.tex`
- `tab_r6_sens_wk.tex`
- `tab_r7_certlp.tex`
- `tab_r7_contrasts.tex`
- `tab_r7_incr.tex`
- `tab_r7_parts.tex`
- `tab_r7_pipes.tex`
- `tab_r7_pipes_c.tex`
- `tab_r8_agree.tex`
- `tab_r8_city.tex`
- `tab_r8_ratio.tex`
- `tab_r9_lpexact.tex`
- `tab_r10_cases.tex`
- `tab_r10_contrasts.tex`
- `tab_r10_regions.tex`
- `tab_r10_why.tex`
- `tab_r6_rule.tex`
- `tab_r6_sens.tex`
- `tab_r6_sens_city.tex`
- `tab_r6_sens_con_city.tex`
- `tab_r6_split.tex`
- `tab_r6_split_city.tex`
- `tab_r6_split_city_levels.tex`
- `tab_sens_full.tex`

Do not upload: this `README.md`, `r*_numbers.txt`, the `make_*.py` scripts, `build.sh`, the unused `tab_r*.tex` (including `tab_r6_pipes.tex`, replaced by `tab_r7_pipes.tex`) and `fig_*` files (every `tab_*.tex` and `fig_*` file that is not listed above, including `fig_r2_gain.pdf`, `fig_r3_gain_stats.txt` and the older `tab_r1` to `tab_r5` files no longer input), and the build files (`*.aux`, `*.log`, `*.bbl`, `*.blg`, `*.out`, `*.toc`).

## How to build

```
sh build.sh
```

`ipr_orsp` and `ESM_1` cross-reference each other with `xr-hyper` (the article cites Online Resource 1 sections
as "S2" and so on, and the Online Resource cites article equations), so each is compiled twice, alternately, with
`bibtex` after each. Requires a TeX Live with `pdflatex`, `bibtex`, `pgfplots`, `xr-hyper`. Build files (`.aux`,
`.log`, `.bbl` ...) are ignored by `.gitignore`. Hide the TODO boxes by setting `\showtodosfalse` in
`preamble_common.tex`.

## Map figures (basemaps, 2026-12-13)

`fig_map_cities.pdf` (six panels: five cities plus a detail of the Yantai cluster, dashed box on the Yantai panel) and `fig_map_case.pdf` (win and loss cell) are drawn in Web Mercator on OpenStreetMap standard-style tiles faded towards white, by `make_orsp_maps.py` with the helper `orsp_basemap.py` (tile fetch via contextily 1.7.1, GCJ-02 conversion, km scale bars corrected for latitude, attribution on each panel and in the captions). The CARTO Positron style was tried first but its tiles now return an "API key required" watermark, so it is not used. **Datum:** LaDe coordinates are GCJ-02, not WGS-84. At the densest Yantai pickup clusters the raw points lie on roads, a railway and a park, about 470 m east and 100 m north of their converted position, where they fall inside residential blocks; all drawn coordinates go through `gcj02_to_wgs84` (fixed-point inverse of the standard formula). Only the drawing is converted; the model keeps the recorded coordinates. Tiles are cached outside the repository (`ORSP_TILE_CACHE`, default a scratch directory) and are not committed; an OSM-compliant User-Agent is set. Both figures are vector marks over a raster basemap (PDFs about 1 to 2 MB). Attribution: map data \copyright{} OpenStreetMap contributors (ODbL). The Data availability statement and Online Resource 1 Section S18 mention the basemap and the datum conversion.

## Page counts (2026-12-13 build, round 9: maps, mechanism, six-section restructure)

Article: 37 pages in total (`ipr_orsp.pdf`); Section 5.4 is on pages 28 to 31 (Figure 6 on page 28, Figure 7 on page 29), and the text ends before the references. OR Spectrum states no page limit, so tables are set at natural width (the sensitivity table in `\footnotesize`, with the weekly-block column in Online Resource Table S46).
Online Resource 1: 60 pages (new Section S18 on pages 55 to 58). The pooled operating-curve table (now Online Resource 1, `tab:r5-curve`) moved there from the article, which shows the same data as Figure 3.

## What moved where

Section numbers in this table are those of the eight-section version; the current article has six sections (see the Manifest).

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
- Code availability: the submitted version (commit `b67dbc44`) still had the placeholder `[repository URL]`; it was filled in on 2026-12-14 with the public repository URL and sent to the editorial office as a corrected file.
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
