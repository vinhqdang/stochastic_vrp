# TEMPO — Transportation Research Part B submission package (transferred from C&OR)

TR Part B uses double-anonymised review: the manuscript carries no author
details; they are on the separate title page.

| Portal item | File |
|---|---|
| Cover letter | `cover_letter.pdf` |
| Title page with author details | `title_page.pdf` (author, affiliation, e-mail, ORCID, funding, competing interests, CRediT, data link) |
| Manuscript (anonymised) | `TEMPO_TRB_manuscript_anonymised.pdf` |
| LaTeX source (anonymised) | `TEMPO_TRB_latex_anonymised.zip`: exactly one `tempo.tex` (tables and bibliography inlined) plus `fig_rmse.png`, `fig_sz.png` |
| Highlights | `highlights.docx` |
| Figures | `Figure_1.png`, `Figure_2.png` (300 dpi) |
| Declaration of competing interests | `declaration_of_interests.docx` |

Anonymisation: `tempo.tex` has an `\ifanon` switch (author block, funding,
competing interests and the repository link in the data statement). The
anonymised source is produced by `anon_source.py`, which resolves every
`\ifanon` block so the author's details are not in the uploaded source;
the PDF author metadata is empty. BATON (Dang, Vu and Nguyen 2026) is
cited in the third person.

Rebuild from `papers/tempo/` after a full build of `tempo.tex`:
`sh submission_trb/make_flat.sh` (the PDF is compiled from the single-file source).
