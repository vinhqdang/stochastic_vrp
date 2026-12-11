# TRANSVRP — status

- **Title:** *Recorded pickups and deliveries improve learned recourse in
  stochastic vehicle routing* (single author, Quang-Vinh Dang).
- **State (11 Dec 2026):** **UNDER REVIEW at Operations Research Letters** (short theory
  note, single author, submitted 11 Dec 2026; frozen while under review). Earlier:
  **DESK-REJECTED at Computers & Industrial
  Engineering** ("not a significant contribution to the literature of
  industrial engineering"; no review; `reviews/caie_decision_2026-12-08.md`).
  **OPEN** while the next venue is chosen.
- **Redesign (9–11 Dec 2026):** five redesign directions were tested and dropped
  (`ALGORITHM_V2.md`, `ALGORITHM_V3_STANDBY.md`, `ALGORITHM_V4_RESEQ.md`; literature scans
  `LIT_GAPS_*.md`). **Author decision 2026-12-11:** pursue direction D2 of
  `LIT_GAPS_SYNTHESIS.md` (consistency–robustness for multi-stage first-passage stopping;
  design `ALGORITHM_V5_ROBUST.md`), **target venue Computers & Operations Research**. The C&OR direction failed its
  practical test (Q4, 11 Dec); **author decision 11 Dec: write a short theory note for
  Operations Research Letters** (`orl/regret_stopping.tex`, *Minimax-regret stopping before a
  barrier crossing with stage-dependent stopping costs*; online appendix with proofs;
  novelty record `NOVELTY_ORL.md`; independent proof check passed). Submission files in
  `orl/submission/` (built by `make_package.sh`). **Submitted to Operations Research
  Letters on 11 Dec 2026** (subject area: Stochastic Optimization and Machine Learning,
  Area Editor A. Georghiou); frozen while under review.

### Submission history

| # | Date | Journal | Outcome | Record |
|---|---|---|---|---|
| 1 | 1 Dec 2026 | Transportation Research Part C | Rejected at prescreening 3 Dec 2026 (not enough theory or emerging-technology angle) | `submission_trc/` (tag `transvrp-trc-submitted`), `reviews/trc_decision_2026-12-03.md` |
| 2 | 3 Dec 2026 | Computers & Industrial Engineering | Desk-rejected 8 Dec 2026 (not a significant contribution to industrial engineering) | `submission_caie/` (commit `e010702`), `reviews/caie_decision_2026-12-08.md` |
| 3 | 11 Dec 2026 | Operations Research Letters (new short theory note, *Minimax-regret stopping before a barrier crossing with stage-dependent stopping costs*) | Under review | `orl/submission/` (tag `transvrp-orl-submitted`) |

- **Venue:** Transportation Research Part C: Emerging Technologies (decided
  2026-12-01; was Transportation Science, judged a stretch: modest effect, simulated
  demand only). Manuscript converted to Elsevier `elsarticle` (author names shown,
  `nontrue` anonymises); TS version tagged `transvrp-trsc-draft`. Submission files
  in `submission_trc/` (highlights, cover letter, CRediT). Own method section
  (rich-state regression, Proposition 1, Algorithm 1) added 2026-11-30.
- **Experiments:** **A, B and C complete (C: 2026-11-30); manuscript
  `transvrp.tex` includes all three (reviewed by two agents, revised 2026-11-30).**
  - *Experiment C* (spec `EXPERIMENT_C.md` rev 2; F_C `bb5840fd`, M `b99da4c`, L
    `9fa10d5`, results `6695804`): family of 9 (C5/C6 descriptive: CDP failed
    G-CDP-node, interpolation bias). C3 (F2 vs F1) better for BOOST +0.58 and RLSM
    +0.55; C1, C2, C4, C7 (FULL vs DOS +0.22) equivalent. The standardised deviations
    carry the gain (F1 recovers ~19%, F2 ~100%). Gain over BATON: ~0 at rho 0,
    +0.5/+0.7/+0.6 at 0.3/0.6/0.9, +1.2 in WS. CDP ≈ learners in W3–W9, −5% vs BATON
    in WS (mis-specified). PPO-long (3.6x budget) still −1.26% vs FULL. Report:
    `code/results/expC/analysis_test_c/summary.md`.
  - *Experiment A* (test stream opened once at `c37ad7c`): FULL vs BATON at equal
    paths (10^5) **WIN**, +0.82% [CI95 +0.65, +0.99], 19/20 instances. The gain is
    information (H2), architecture is irrelevant (ARCH, MLP ~ set encoder; boosted
    trees M11 equivalent). Crossover N = 500; FULL worse at N = 100. Report:
    `code/results/expA/analysis_test/summary.md`.
  - *Experiment B* (published 2023–2026 baselines, spec `EXPERIMENT_B.md` rev. 3.4;
    fit `bf3edab`, gate M `5d47d9e`, FAMILY line L `fab25c5`, results `744d7b6`).
    Cuts (i)–(iii) by compute trigger: DOS dropped, 6 tuning routes, 2 replicates.
    Dev gates: THR fails B-THR (descriptive), ALP-Z, RLSM, DQN, PPO in the family.
    test_b, FULL vs arm (Holm over 4): ALP-Z (Zhu et al. 2026) +11.3% WIN; PPO
    (Kadyrov et al. 2025) +1.7% WIN; RLSM (Herrera et al. 2024) +0.16% and DQN
    (Dastpak et al. 2023 style) +0.16% TIE_STRONG (within ±0.7%). THR (Yang–Mathur–
    Ballou / Venkateshan–Mathur) +11.0% descriptive. RE-EVAL FULL vs BATON +0.85%.
    Independence world: FULL = BATON = THR = ALP-Z within ±0.1%, so the load-only
    methods lose through dependence between stops. Report:
    `code/results/expB/analysis_test_b/summary.md`.
  - Story: **the state matters, the learner does not** — any regressor or TD
    learner given the rich state reaches the same cost; load-only DP/ALP lose 11–13%.
  - Weaknesses to state: DQN/PPO budgets far below their source papers; DOS cut for
    time; 2 replicates; THR fails its own-model check (5 of 7 failures are SE = 0
    routes); DQN tuning noisy.
  - **BATON accepted at C&OR (24 Nov 2026)** — it can now be cited (in press).
- **Freeze policy:** frozen while under review (from 2026-12-01). Changes only
  in response to the editor or reviewers, as a revision in a new folder.
- **Seed paper:** Liu et al., OR-Transformer, arXiv 2609.01933v2 (full text
  read). Local copy in `refs_local/`.
- **Separation from papers under review:** BATON (C&OR, r2) and TEMPO (TS) are
  frozen. This paper may *read* BATON's engine as a baseline (as TEMPO does) but
  must not edit `papers/baton/`, `papers/tempo/`, or `svrpspd_wdro/core/`/`ev/`
  behaviour. **Decided 2026-11-15 (author): self-contained.** The needed BATON
  files, instances and plans were copied into `code/` (provenance in
  `code/transvrp/baton/PROVENANCE.md`); nothing imports `svrpspd_wdro/`.
- **Manuscript (decided 2026-11-25, venue changed 2026-12-01 to TR Part C):** single author (Quang-Vinh Dang), story "the state matters, the learner does not"; plan in `OUTLINE.md`.

## Submission history

| Date (GMT+7) | Venue | Event | Record |
|---|---|---|---|
| 2026-11-25 | Transportation Science | Manuscript drafted (INFORMS template); not submitted, venue judged a stretch | tag `transvrp-trsc-draft` |
| 2026-12-01 | Transportation Research Part C | Converted to elsarticle, retargeted, reviewer-style pass | commits `46c3d73b`, `18dce462` |
| 2026-12-01 ~10:50 | Transportation Research Part C | **Submitted** (manuscript 42 pp., cover letter, highlights, CRediT); title shortened before submission | commit `64977025`, tag `transvrp-trc-submitted`; files in `submission_trc/` |

Open items at submission: `dang2026baton` cited as in press without DOI (add at
revision); generative-AI declaration handled by the author on the portal.

## 3 December 2026 — package for Computers & Industrial Engineering

- Author chose *Computers & Industrial Engineering* (Elsevier, double-anonymised).
- `transvrp.tex`: journal line, abstract cut to 248 words, keyword
  "pickup and delivery" -> "simultaneous pickup-delivery", two new figures
  (`figures/route.pdf`: sampled net-load paths of one route; `figures/dose.pdf`:
  saving over BATON by copula correlation; script `make_figs_extra.py`).
- Package `submission_caie/` (see its README); author details only on the
  title page. Declaration of generative-AI use added before submission.
- **Submitted to Computers & Industrial Engineering on 3 December 2026** by
  the author (manuscript PDF, title page, cover letter, highlights).
  Manuscript number: to be recorded. **Frozen while under review.**

## 8 December 2026 — desk rejection at Computers & Industrial Engineering

- Rejected by the receiving editor without review: "does not represent a
  significant contribution to the literature of industrial engineering".
  Letter: `reviews/caie_decision_2026-12-08.md`.
- Second desk-level rejection in a week. Unlike the TR Part C letter, this
  one is about the size of the contribution, not only about scope.
- `submission_caie/` is kept as the record. Next venue: to be chosen by the
  author. Avoid Transportation Research Part E while TEMPO is under review
  there, and OR Spectrum while *informative pickup routing* targets its
  special issue.
