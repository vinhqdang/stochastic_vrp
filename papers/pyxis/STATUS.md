# STATUS: PYXIS (paper 13)
**UNDER REVIEW at Naval Research Logistics (Wiley), submitted 24 December 2026. Frozen: no edits to the manuscript, supplement, tables, figures or code until a decision arrives.**

| Date | Venue | Event |
|---|---|---|
| 2026-12-24 | Naval Research Logistics | submitted by the author (manuscript number not yet recorded) |

Package as prepared for the submission: `submission_nrl/` (`pyxis.pdf` 33 pages, `pyxis_supplement.pdf` 6 pages, `cover_letter.pdf`, `pyxis_latex_source.zip`), built from commit `15f0401`. Code and outcomes: "available from the author on request"; not published.

## Notes
Started 22 December 2026.
Main results (213 incidents, 24 settings): `tables/pooled.tex`, `tables/losses.tex`. Theory: index rule (Theorem 1), state price with a guarantee, what a constant price can and cannot guarantee (1/4, about 1/2), no constant factor for a fixed risk level.
Known weak points: gains over tuned alternatives are small in absolute terms; a tuned constant price is close when lost drones carry a cost, and one scaled to each mission is closer still (0.5 to 0.8% behind on the incidents, the smallest not significant); the advantage over a reserve falls from 3.6 to 1.2% (c=0.02, mean of three fleet sizes) when the hazard map is wrong, and is not significant for one drone; simulation only; the baselines are our own implementations; the method was developed on the same incidents.
Protocol and its changes: PROJECT.md, `code/SPEC_R1.md`.
Revision 1 (23 December 2026, after a full review): general index, price theorem with arbitrary scale and search error, pool corollary and exact tests on general sorties are in. Common candidate pool on the Yosemite incidents and the frozen validation on synthetic missions (`code/SPEC_R1.md`) are complete and written up. Muntendam (2025, BSc thesis, University of Twente) read and cited; its conjecture is proved for any number of targets and agents (Proposition on the rescue game).
Revision 2 (24 December 2026, after a second full review): proof of the constant-price proposition covers every tie-breaking rule; supplement `pyxis_supplement.tex` holds parameters, further tables, sensitivity details and history; wide candidate set and unused-slot check done (SPEC_R1.md, section F). Submission package: `pyxis.pdf`, `pyxis_supplement.pdf`, cover letter. The code is still "available from the author on request".
Reorganised into six sections with a conclusion (24 December 2026): introduction, related work, model and theory, algorithm (flow chart, pseudocode, worked example), computational experiments (design, results, discussion), conclusion. No result changed.
