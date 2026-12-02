# TEMPO — Transportation Research Part B submission package (transferred from C&OR)

Checked against the Elsevier guide for authors (single anonymised review;
abstract <= 250 words; 1-7 keywords; 3-5 highlights <= 85 characters;
Harvard references; figures as separate files; research data Option C).

| Portal item | File |
|---|---|
| Manuscript (PDF) | `TEMPO_TRB_manuscript.pdf` |
| LaTeX source (flat, compiles as is) | `TEMPO_TRB_latex.zip` |
| Highlights (editable, "highlights" in name) | `highlights.docx` (text: `highlights.txt`) |
| Figures | `Figure_1.pdf` (RMSE by stop), `Figure_2.pdf` (s_z sweep) |
| Declaration of competing interests (.docx) | `declaration_of_interests.docx` (or generate with the portal's declarations tool, "I have nothing to declare") |
| Cover letter | `cover_letter.pdf` |
| CRediT statement (single author, optional) | `credit_author_statement.pdf` |
| Research data link | https://github.com/vinhqdang/stochastic_vrp |

Rebuild everything from `papers/tempo/`: full LaTeX build of `tempo.tex`,
then `sh submission_trb/make_flat.sh`.

Single author: Quang-Vinh Dang (corresponding author).
