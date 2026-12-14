# TEMPO paper — status

- **Title:** When to Replan: A Decision-Relevant E-Process for
  Anytime-Valid Re-Optimization in Stochastic Vehicle Routing
- **Venue:** Transportation Science (INFORMS), TS-2026-0425 —
  **REJECTED (November 2026)**: AE and two referees reject, one major
  revision. Reports in `reviews/` (`trsc_decision.md`,
  `trsc_referee3_report.pdf`). Analysis and redesign plan:
  `REVISION_PLAN.md`. Next target: a journal of equivalent standing
  (recommended Transportation Research Part B), after the redesign.
- **Current state (14 Dec 2026): UNDER REVIEW at Transportation Research Interdisciplinary
  Perspectives** (submitted 14 Dec 2026 as a new submission; package `submission_trip/`,
  manuscript `tempo_trip.tex`, submitted version commit `cca5691`; manuscript number to be
  recorded). **Frozen while under review**: edit only in response to the editor or reviewers.
- **Previous state (13 Dec 2026): REJECTED at Transportation Research Part E after review**
  (AE: empirical validation relies on simulated scenarios and proxy bike-sharing data;
  resubmission not allowed; `reviews/tre_decision_2026-12-13.md`). **OPEN** while the next
  venue is chosen; the pending BATON citation update (see the end of this file) can now be
  made.
- **Previous state (7 Dec 2026):: UNDER REVIEW at Transportation Research
  Part E: Logistics and Transportation Review** (submitted 7 Dec 2026;
  package `submission_tre/`). **FROZEN while under review** — edit only in
  response to the editor or referees.

### Submission history

| # | Date | Journal | Manuscript | Outcome | Record |
|---|---|---|---|---|---|
| 1 | 2026 (date not recorded) | Transportation Science (TS-2026-0425) | e-process version (`main.tex`) | Rejected after review, Nov 2026 | `reviews/trsc_decision.md`, `reviews/trsc_referee3_report.pdf` |
| 2 | 30 Nov 2026 | Computers & Operations Research | pooling version (`tempo.tex`) | Desk-rejected 2 Dec 2026 (scope; advised a transportation journal) | `submission_cor/`, `reviews/cor_decision_2026-12-02.md` |
| 3 | 2 Dec 2026 | Transportation Research Part B (transfer from C&OR) | same, anonymised | Desk-rejected 7 Dec 2026 (fit; no reviewer comments) | `submission_trb/`, `reviews/trb_decision_2026-12-07.md` |
| 4 | 7 Dec 2026 | Transportation Research Part E | same + managerial implications section | Rejected after review 13 Dec 2026 (AE: validation relies on simulated scenarios and proxy bike-sharing data; resubmission not allowed) | `submission_tre/` (commit `a76e074`), `reviews/tre_decision_2026-12-13.md` |
| 5 | 14 Dec 2026 | Transportation Research Interdisciplinary Perspectives (Elsevier transfer offer; treated as a new submission; 5 authors, corresponding Dat Le; no funding statement; APC covered) | Submitted 14 Dec 2026 (commit `cca5691`); includes the courier-data section (Meituan, Ele.me); under review | `submission_trip/`, `tempo_trip.tex` |

- **Policy (TRSC era, superseded):** OPEN for the redesign. The TRSC manuscript (`main.tex`)
  is kept unchanged as the record of that submission; the new paper is
  written in `tempo.tex`. Every reference must be verified before
  submission (one non-existent reference reached the TRSC version).
- Submission set: `main.pdf` (35-page main body + Appendix, INFORMS
  `informs4` template), title/abstract/area/keywords/running
  head/cover letter text (prepared in-session, not stored as separate
  files — see conversation history if needed again).
- Author: Quang-Vinh Dang (British University Vietnam) — kept
  anonymous in the manuscript itself pending the double-blind review
  decision.
- Relationship to the other two papers in this repo: `papers/baton/`
  is the frozen, separately-under-review sibling (planning layer,
  this paper is the execution/monitoring layer); `papers/csonet2026/`
  is an independent, unrelated combinatorial-scheduling paper — no
  shared results, code, or evaluation instances with either.

## 27 November 2026 — new manuscript drafted

- `tempo.tex` (fleet-pooled learning for recourse, "direction 1") is
  complete: theory (Lemma 1, Theorem 1, Proposition 2), computational
  study on 73 instances x 8 scenarios x 150 days, conclusion.
- Results: `svrpspd_wdro/results/tempo_pool/` (CSVs, `tables.md`);
  LaTeX tables regenerate with `python scripts/tempo_pool_latex.py`
  from `svrpspd_wdro/`. Never hand-edit `tables/*.tex`.
- An internal referee pass was addressed: the theory is restricted to
  the in-model setting with uniform constants, the baselines' oracle
  variances are disclosed, a wrong-zone scenario was added, and
  overclaims were removed.
- Bibliography author names were checked against OpenAlex. The only
  open item is the BATON volume/DOI.
- Journal: not chosen yet; the draft carries `\journal{Computers & OR}`.

## 29 November 2026 — target chosen: Computers & Operations Research

- The author chose C&OR (single-anonymised, as for BATON; the
  manuscript carries the author block).
- Manuscript expanded to 30 pages: full method with Algorithm 1 and
  computational cost, longer related work, notation and instance tables,
  sensitivity subsection (error by stop, s_z sweep, history length,
  number of zones; figures `fig_rmse`, `fig_sz`, tables `sens_*`,
  `timing`, regenerated by `svrpspd_wdro/scripts/tempo_pool_figs.py`).
- Two internal number-check passes addressed (Dethloff saving range,
  six not five mixed-type scenarios, Gaussian-approximation scope of
  the error floor, softened causal and "never" claims, Florio et al.
  ten-per-cent figure removed as unverified).
- Submission package in `submission_cor/`: highlights, cover letter,
  declaration of interests, CRediT statement, manuscript PDF and flat
  LaTeX ZIP (`make_flat.sh`). Funding, competing-interest and data
  availability statements are at the end of `tempo.tex`.
- Single author confirmed by the author (29 Nov 2026). Package checked
  against the C&OR guide (abstract 247 words, highlights, Word
  declaration, separate figure files); see `submission_cor/README.md`.
- Generative-AI declaration added at the end of the manuscript at the
  author's request (29 Nov 2026).
- Open before upload: whether to
  declare generative-AI use under Elsevier policy (author's decision),
  dang2026baton volume/DOI once BATON is in press.
- **Not yet submitted.** Freeze the manuscript once it is uploaded.

## 30 November 2026 — internal-review revision (R1)

- New experiments (all from `svrpspd_wdro/`, results in
  `results/tempo_pool/r1_*.csv`, tables by `scripts/tempo_r1_tables.py`,
  `scripts/tempo_r1_stats.py`, `scripts/tempo_r1_theory_table.py`):
  - replay of 94 days of Divvy station pickups (`ev/replay.py`), with a
    7-day block bootstrap and four orientations of the station map;
  - asynchronous information with reporting delays;
  - four further scenarios (history variance, history mean, spatial
    field, correlated deliveries);
  - baselines with estimated variances, ML variances, Bayes and
    Thompson rules on all three families;
  - Holm adjustment over 96 tests, non-inferiority, share intervals,
    slope regression;
  - in-model check of Theorem 1 (`theory_check.csv`, appendix table).
- Key outcomes: EB beats per-vehicle learning in all 24 combinations in
  point estimate, 12 after Holm; replay gain 1.0–1.8% on Dethloff under
  all orientations, neutral on the other two families; the bound holds
  in all 255 cases but is loose by ~10^3.
- Manuscript 48 pages, abstract 248 words; package rebuilt with
  `sh submission_cor/make_flat.sh`.

## 30 November 2026 — submitted to Computers & Operations Research

- Submitted by the author on 30 November 2026 through the Elsevier
  portal: manuscript PDF, flat LaTeX ZIP, cover letter (updated to the
  revised study), highlights, declaration of interests, two figures,
  CRediT statement. Manuscript number: to be recorded when received.
- Submitted version: commit `145b90bc` (cover letter update; manuscript
  and package unchanged since).
- **Frozen while under review.** Edit only in response to the editor or
  referees. Open item for the revision: BATON (`dang2026baton`)
  volume/DOI once it is in press.

## 2 December 2026 — desk rejection at C&OR (scope)

- The Editor-in-Chief rejected without review: not within C&OR's scope
  (constructive algorithmic complexity and extensive numerics), with the
  advice to target a transportation journal; explicitly no assessment of
  merit. Letter: `reviews/cor_decision_2026-12-02.md`.
- `submission_cor/` is kept as the record of that submission.
- Next venue: to be chosen by the author. TRANSVRP (paper 10) is under
  review at Transportation Research Part C, so prefer another journal.

## 2 December 2026 — transferred to Transportation Research Part B

- The author accepted the article transfer to *Transportation Research
  Part B: Methodological*.
- `submission_trb/`: manuscript with `\journal{Transportation Research
  Part B: Methodological}` (text otherwise unchanged), cover letter
  addressed to TR Part B (states the transfer and that BATON is accepted
  in C&OR), highlights, declarations, figures, flat LaTeX ZIP
  (`sh submission_trb/make_flat.sh`).
- TRANSVRP (paper 10) is under review at TR Part C; TEMPO's cover letter
  does not need to mention it (different journal, different method).
- **Frozen while under review.** Manuscript number: to be recorded.

## 7 December 2026 — desk rejection at Transportation Research Part B

- Rejected after the initial suitability review: not the best fit with
  Part B; other journals handle the subject area. No reviewer comments.
  Letter: `reviews/trb_decision_2026-12-07.md`.
- Third desk-level decision on fit in a row for this manuscript
  (TRSC rejected the earlier e-process paper after review; C&OR and TR
  Part B declined the current paper on scope).
- `submission_trb/` is kept as the record. Next venue: to be chosen by the
  author. Avoid Computers & Industrial Engineering while TRANSVRP is under
  review there.

## 7 December 2026 — package for Transportation Research Part E

- Author chose *Transportation Research Part E: Logistics and
  Transportation Review*.
- `tempo.tex`: journal line; a paragraph in the introduction on the
  operator's decision (share pickup records, what, how fast); new
  Section "Managerial implications" (five recommendations, every number
  taken from the results sections). Abstract unchanged (248 words).
- Package `submission_tre/` (anonymised PDF and single-file LaTeX ZIP,
  title page, cover letter addressed to TR Part E, highlights,
  declaration, figures).
- **Submitted to Transportation Research Part E on 7 December 2026** by the
  author (title page, anonymised manuscript PDF, cover letter, highlights).
  Submitted version: commit `a76e074`. Manuscript number: to be recorded.
  **Frozen while under review.**

- **Pending at the next revision or proofs (noted 2026-12-11):** BATON is published,
  *Computers & Operations Research* 197 (2027) 107752, doi:10.1016/j.cor.2026.107752;
  `tempo.bib` entry `dang2026baton` still says "In press". Not changed now because the
  manuscript is frozen while under review at TR-E.

## 14 December 2026 — submitted to Transportation Research Interdisciplinary Perspectives

- Submitted by the author as a new submission (Elsevier transfer offer after the TR-E
  rejection). Five authors: Quang-Vinh Dang, Dat Le (corresponding), Minh Ngoc Dinh,
  Hoang-Viet Vu, Phuc-Son Nguyen. No funding statement (removed at the authors' request).
  APC covered.
- Manuscript `tempo_trip.tex`; package `submission_trip/` (anonymised PDF and single-file
  LaTeX ZIP, title page PDF/DOCX, abstract DOCX, cover letter, highlights, declaration of
  interests, CRediT statement, Figures 1-7). Submitted version: commit `cca5691`.
- New since TR-E: Section 6.9 on recorded courier operations (Meituan, Ele.me; experiment R,
  frozen at `2ef35ca`, outcome in `RESEARCH_LOG.md`), Figure 1 over an OpenStreetMap basemap,
  BATON cited as published, Meituan acknowledgement.
- Manuscript number: to be recorded. **Frozen while under review.**
