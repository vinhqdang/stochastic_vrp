# TEMPO — Transportation Research Interdisciplinary Perspectives (TRIP) submission package

Prepared as a new submission for double-anonymised review. Authors (title page only):
Quang-Vinh Dang (British University Vietnam), Dat Le (Ho Chi Minh City University of Economics
and Finance; corresponding author), Minh Ngoc Dinh (Millennia Education), Hoang-Viet Vu (British
University Vietnam), Phuc-Son Nguyen (University of Economics Ho Chi Minh City).
Funding (title page and non-anonymous build only): partly funded by UEH; the anonymised
manuscript says "Funding information is provided on the title page." 

| Portal slot | File |
|---|---|
| Title page with author details | `title_page.pdf` (source `title_page.tex`): five authors, affiliations, e-mails, ORCIDs (none given for Vu and Nguyen), corresponding author, funding, competing interests, data availability, note on self-citation |
| Manuscript without author details | `TEMPO_TRIP_manuscript_anonymised.pdf` (empty PDF author metadata) |
| Cover letter | `cover_letter.pdf` (source `cover_letter.tex`; signed by Dat Le on behalf of all authors) |
| Highlights | `highlights.docx` (five bullets, at most 85 characters each; plain text in `highlights.txt`) |
| LaTeX source | `TEMPO_TRIP_latex_anonymised.zip`: exactly one `tempo_trip.tex` (tables and bibliography inlined, no author details) plus the seven `fig_*.png` figures |
| Declaration of interest | `declaration_of_interests.docx` (all five authors, none declared) |
| CRediT authorship statement | `credit_author_statement.docx` (**placeholders: the authors must fill in each author's roles**) |
| Figures (if requested separately) | `Figure_1.png` … `Figure_7.png` (300 dpi, in the order of the paper) |

Manuscript source: `../tempo_trip.tex` with `../tempo_trip.bib` (BATON updated to
*Computers & Operations Research* 197 (2027) 107752; LaDe added; Meituan and Ele.me courier records added 14 Dec 2026, Section 6.9 and Tables 11-12). It has an `\ifanon` switch
(author block, funding, competing-interest and data-availability sections). `figures/` holds the figure PDFs used by
`tempo_trip.tex`: the TEMPO figures redrawn with every font at least 9 pt and markers as a second
encoding, so they read in grayscale.

Rebuild from `papers/tempo/`: `sh submission_trip/make_flat.sh` (compiles `tempo_trip.tex`, writes
the anonymised single-file source with `anon_source.py`, which refuses to write if any author
name, e-mail or affiliation remains, renders the PNG figures, zips, and compiles the PDF from the
single-file source). Title page and cover letter: `pdflatex title_page`, `pdflatex cover_letter`
in this folder.

Courier-data section (added 14 Dec 2026): Section 6.9 reports experiment R (specification
`../EXPERIMENT_REAL.md`, outcome in `../RESEARCH_LOG.md`). Its tables `tables/courier_est.tex`
and `tables/courier_cost.tex` are written by `svrpspd_wdro/scripts/tempo_courier_tables.py`
from `svrpspd_wdro/results/tempo_real/`. The Meituan acknowledgement required by its licence is
in the manuscript and on the title page; the Meituan records are never redistributed.
