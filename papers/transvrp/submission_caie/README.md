# TRANSVRP — Computers & Industrial Engineering submission package

CAIE uses double-anonymised review: the manuscript has no author details;
they are on the separate title page.

| Portal item | File |
|---|---|
| Cover letter | `cover_letter.pdf` |
| Title page (author details, funding, competing interests, CRediT, data link) | `title_page.pdf` |
| Manuscript (anonymised PDF) | `TRANSVRP_CAIE_manuscript_anonymised.pdf` |
| LaTeX source (anonymised) | `TRANSVRP_CAIE_latex_anonymised.zip`: one `transvrp.tex` (numbers, tables and bibliography inlined) plus the five figures as PNG |
| Figures | `Figure_1.png` … `Figure_5.png` (300 dpi, in the order of the paper) |
| Highlights | `highlights.docx` |
| Declaration of competing interests | `declaration_of_interests.docx` |

Abstract 248 words; 7 keywords. Figures 1 (`route`) and 4 (`dose`) are
written by `make_figs_extra.py`, the others by `make_tables.py` /
`make_tables_c.py`.

Rebuild from `papers/transvrp/` after a full build of `transvrp.tex`:
`sh submission_caie/make_package.sh`.
