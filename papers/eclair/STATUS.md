# ECLAIR — status

- **Working title:** ECLAIR: E-process Certification of LLM-generated
  Constraint Models with Adaptive Instance Routing
- **Venue:** *Constraints* (Springer), **Special Issue on Large
  Language Models for Combinatorial Constraint Solving (LLM-Solve)**.
  Submission track: "SI: Large Language Models for Combinatorial
  Constraint Solving" via the journal's Editorial Manager.
  **Deadline: October 1, 2026.** Two-phase review: Phase 1 editorial
  desk review (fast-track scope/rigor screen), Phase 2 full peer
  review. Guest editors: Serdar Kadıoğlu (lead — inquiries to
  serdark@cs.brown.edu), Tias Guns, Louis-Martin Rousseau, Stefan
  Szeider, Dimos Tsouros. Full call recorded verbatim in `CFP.md`
  (received 2026-08-07; companion to the LLM-Solve workshop at
  CP'26/FLoC'26).
- **State: UNDER REVIEW** at *Constraints*, SI LLM-Solve (confirmed by the author on
  2026-12-14). Submission-system entry (screenshot, 2026-12-14): *Anytime-Valid Screening
  and Certification of LLM Constraint Models*, journal Constraints, state "Peer review",
  last updated 14 Aug 2026 (so submitted on or before that date, after the last repo
  revision of 12 Aug). That title is the running title of `eclair.tex`; the submitted file
  is presumably the 12 Aug `eclair.pdf`. Manuscript number not recorded. **FROZEN while under review**: edit only in
  response to the editor or referees. Last manuscript state in the repo: `eclair.pdf`,
  37 pages, 2026-08-12, after seven internal review rounds (`REVIEWS.md`).
### Submission history

| # | Date | Journal | Manuscript | Outcome | Record |
|---|---|---|---|---|---|
| 1 | On or before 14 Aug 2026 (exact date and manuscript number not recorded) | *Constraints* (Springer), SI LLM-Solve | *Anytime-Valid Screening and Certification of LLM Constraint Models* (`eclair.tex`, presumably the 12 Aug 2026 `eclair.pdf`, 37 pp) | Peer review (submission system, last updated 14 Aug 2026; checked 14 Dec 2026) | this file; internal reviews in `REVIEWS.md` |

- **Previous state (to 2026-08-12):** ACTIVE — open for edits. **Manuscript at 28 pages**
  (2026-08-08): Springer sn-jnl, numbered citations, 5 figures (incl.
  TikZ architecture), 12 tables, 4 theorems/propositions + no-regret
  routing result, and 5 appendices-grade back-matter sections (MR
  proofs, NL specs/prompts, mutation catalogue, extended tables,
  complete 48-row generation record). Experimental record now
  includes: mutation testbed, alpha sweep with kill costs, tier
  ablation, external baselines (fixed-sample breaks alpha at 0.061,
  peeking at 0.075; ECLAIR 0.905 detection at 0.0000), end-to-end LLM
  study, ambiguity study (honest negative: models normalize boundary
  conventions), robustness sweeps (per-family, reversed calibration
  split, pool/prior sensitivity — validity 0.0000 everywhere). TODOs
  in-file: author list, two verification-framework citations, repo
  URL, AI-disclosure statement. Spec:
  `PROJECT.md`; implementation + results: `code/`. This is the repo's
  only open paper (papers 1–3 frozen under review, paper 4 abandoned
  — see root `CLAUDE.md` and `RESEARCH_LOG.md`).
- **Freeze policy:** frozen (under review).
- **Authors:** TBD.
- **Adopted:** 2026-08-07, as the strategy change out of DRO theory
  that `RESEARCH_LOG.md` (2026-07-27) called for. Recorded there as
  candidate #8, the first adopted after seven rejections.
- **Self-containment:** shares no code, instances, or results with
  BATON / TEMPO / the JOCO paper — argument in `README.md` and
  PROJECT.md §9. Code stays inside this directory.
