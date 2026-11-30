# TRANSVRP — research log (experiment A)

Every tuning decision, deviation from `EXPERIMENT_A.md`, and every run that
touches data is logged here with date (GMT+7) and reason, **before** results are
looked at where possible. Short commit hashes only in ordinary entries.

**Test-stream gate.** `transvrp/expa/paths.py::verify_test_gate` opens the test
stream only for a full 40-character commit hash that appears in this file and
equals the checked-out commit on a clean tree. No such hash is recorded yet: the
test stream is closed. The freeze entry, when made, will be the only place a full
hash appears, under a heading "FROZEN COMMIT".

## Log

### 2026-11-15 — specification and review
- `EXPERIMENT_A.md` revision 2 written after review `REVIEW_A.md` (12 findings,
  10 accepted, 2 partly). Margin delta = 0.7%, unit of analysis = instance (n = 20).
- Disclosure (spec section 12.1): while re-measuring BATON refit noise, one
  BATON-only pass ran on the 20,000 test days. No neural model existed; no number
  from that pass is used. The paper must state this.
- Erratum (spec section 12.2): acceptance test M3(d) cannot hold for alive rows;
  the leakage guarantee is fit/apply disjointness (M3(b)).

### 2026-11-15 to 2026-11-16 — implementation and code review
- Modules M0-M11 implemented (commits 7ff6af4, 269b8b6, 368e61e).
- Code review `CODE_REVIEW_A.md`: 5 majors (test gaps for cross-fit, SCALAR
  columns, 80% statistics; gate only at CLI; analysis swallowed missing
  contrasts). Fixed in 1e73246 and e0979b4 (175 tests).
- Re-review `CODE_REVIEW_A2.md` (9ba6ae9): no blocker for the dev pilot; P5
  projection never computable, gate gaps under adversarial use, minors. Fix batch C
  follows before the pilot.

### Environment for the pilot
- 4 CPU cores, 15 GB RAM, about 27 GB free disk (fixed session allowance),
  Python 3.13, torch 2.15 CPU. The chunk cache goes outside the repository.

### 2026-11-16 — pilot started on the DEV stream (commit e5fb8da)
- Fix batch C committed (207 tests green). Pilot = spec section 7.3, stage `pilot`,
  CON3-0 (4 routes), dev stream only; test stream stays closed.
- Order: eligibility table on the 20 instances (dev) -> fit (4 workers) -> eval dev ->
  merge -> 10^6 timing pass (FULL, 10^5 nets) -> pilot report with P1-P6.
- Chunk cache outside the repository (session scratch); results under
  `code/results/expA/` (chunks and models git-ignored).
- P2 (rerun reproducibility) is not run in this first pass; it will be reported as
  missing rather than assumed.
- The P5 extrapolation rule was fixed in code before any pilot timing existed
  (plan_cells docstring); MLP cost is a prior (0.2 x FULL), not measured.

### 2026-11-16 — pilot outcome (dev stream only)
- Run 12:05-13:06 GMT+7: eligibility (80 routes, 62 eligible), fit 73 jobs in 39 min
  on 4 workers, eval + merge 1 min, 10^6 timing pass 20.5 min (stop updates 19.5 min,
  peak RSS 1.8 GB).
- Two bugs found by the pilot and fixed before the report was accepted (7d9b3b7):
  (1) the report step could not load models pickled under `python -m` (class recorded
  as `__mp_main__.Job`); fixed by `load_payload` plus a root-cause change, existing
  pickles reused unchanged; (2) the P5 projection added wall MINUTES to the 3 h term
  and labelled the sum hours (printed 149.6 days). Corrected: 14,353 job-minutes /
  60 / 4 + 3 h = **62.8 h = 2.62 days -> CPU** (spec platform rule: <= 4 days).
- P2 rerun: cell full / CON3-0 / route 0 / N = 10^4 / rep 0 refitted at 7d9b3b7 (main
  pilot models were fitted at e5fb8da; the changes between them touch loading,
  reporting and job filtering, not fitting) — max |diff| = 0 on mean_cost, handoff_rate,
  fail_rate. Rerun table: `code/results/expA/pilot/p2_rerun_*.csv`.
- Pilot report `code/results/expA/pilot_report.md`: P1-P6 all PASS. P3: SCALAR /
  BATON-eq = 1.00017 (tolerance 2%). P6: warm-start chosen on 7.6% of stages, fold
  disagreement 0.47%. Monotonicity: 0% of SCALAR curves decrease. No lr/S_k iteration
  was needed, so nothing in the design was tuned on the pilot.
- The P5 projection rests on 2 measured FULL cells and a linear a + bN extrapolation
  to 10^6 (one route); treat it as order-of-magnitude.
- Pilot cost numbers are not read as evidence for any hypothesis (one instance; design
  frozen).

### 2026-11-16 — local machine for the full sweep; Windows portability fix (before any fit)
- Machine (author's laptop): Intel i9-13950HX (24 cores / 32 threads), 64 GB RAM,
  Windows 11 Pro, Anaconda Python 3.13.11, torch 2.6.0+cu124 **run on CPU**, numpy
  2.2.6, scipy 1.15.3, scikit-learn 1.8.0, pandas 2.3.3. These differ from the
  pinned pilot versions (`requirements-expA.txt`); every model of the sweep is fitted
  in this one environment, and no pilot model is reused.
- Platform: CPU, as the platform rule of spec 7.2 requires (projection 2.62 days ≤ 4).
  The author asked about the GPU; it was kept off to preserve the pre-registered
  platform and bit-identical reruns (P2). Workers: `--jobs 12` instead of 4 (more
  cores; worker count changes wall time only, not any computed value).
- The code did not run on Windows: `measure.py` imported the POSIX-only `resource`
  module, text files were read/written in the cp1252 default encoding (breaking the
  research-log gate read and `summary.md`), and concurrent workers creating the same
  chunk could hit `PermissionError` on `os.replace`. Fix (value-neutral: no seed,
  array, model or cost changes): Windows peak-working-set fallback for peak RSS,
  explicit UTF-8 on text I/O, `_publish_chunk` (drop tmp if another worker already
  published the deterministic chunk, else retry). Implemented with mutation-checked
  tests, independently reviewed (no blocker; residual rare lock risks covered by
  resumable fitting, run under a restart loop). 235 tests pass on this machine.

### 2026-11-16 14:56 GMT+7 — full sweep started at commit c37ad7c
- Fit stages `main` then `big`, `--jobs 12`, chunk cache outside the repository
  (C:/work/transvrp_chunks), eligibility `results/expA/eligibility_dev.csv` (frozen on
  dev in the pilot). Machine as in the previous entry. Restart-on-crash loop (fitting is
  resumable). No code change until the test evaluation is done.

### 2026-11-17/18 — fit complete (commit c37ad7c)
- `main`: 2,604/2,604 models, 2026-11-16 14:56 -> 2026-11-17 19:07 GMT+7 (28.2 h, 12
  workers, one try, no restart). `big`: 36/36, 19:07 -> 23:03 (3.9 h). Total 32.1 h,
  well under the 7-day ceiling; no cut of section 7.2 applied. Chunk cache 32+ GB.
- An unrelated job of the author briefly took ~24 GB RAM on 2026-11-17 ~10:15; the
  sweep was not affected (no failed job).

### 2026-11-18 07:14 GMT+7 — dev evaluation and sanity (dev only; nothing changed because of it)
- eval + merge (main, big) on dev at c37ad7c. Coverage 20 instances / 62 routes /
  3 reps; every row fitted at c37ad7c on a clean tree.
- 0 rows below the oracle for every policy. 7 cells above 1.005 x none, all at
  N = 100 (5 tuned_tau, 2 nn_full): small-data overfitting, plausible. All costs finite.
- **Analysis bug found (dev):** `analysis.curve()` built its grid from every N of
  nn_full; with the big stage combined, nn_full has N = 10^6 (descriptive 12-route
  subset, contrast S10) but baton_eq has no 10^6 rows, so `write_summary` raised
  "no rows for policy 'baton_eq' at N = 1000000". Spec section 8 item 5 defines the
  curve on the ladder grid only. Fix: grid = N where both nn_full and baton_eq have
  rows; any N other than 10^6 present for only one of them raises (guard). Tests
  added and mutation-checked; independent review: acceptable, guard added on its
  advice. Fitting, evaluation, contrasts, Holm and the primary are unchanged.
- **Procedure (author's decision, deviation from handoff "fix then refit"):** the
  models were fitted at c37ad7c and the fitting code is unchanged, so no refit. The
  patch is pre-registered here BEFORE the test stream is opened:
  `papers/transvrp/patches/analysis_curve_grid.patch`,
  sha256 8cef74f5fc11de6544b321326d822c313a42ab1ce280d431898d4fed4db3a183.
  It is stashed, test eval + merge run at the frozen commit on a clean tree (gate
  enforced), then the identical patch is restored and only the analysis step runs
  with it. The patch is committed afterwards; its hash can be checked against the
  commit diff of analysis.py and the test.
- Dev analysis with the patch: completes (output in results/expA/analysis_dev).
- Disclosure: the dev analysis CLI printed its dev branch (WIN, crossover N = 500 on
  dev). It is a dev sanity output only and changed nothing.

FROZEN COMMIT: c37ad7c4685714b0991b5c4b0f857ee00c0ddb55

### 2026-11-18 08:48 GMT+7 — test evaluation at the frozen commit; primary decision WIN
- Test eval + merge (main, big) at c37ad7c4685714b0991b5c4b0f857ee00c0ddb55 on a clean
  tree, gate enforced (`--frozen-commit`): 07:15 to 08:47 (1 h 32 min, 12 workers).
  main: 2604 models evaluated, 0 skipped, 6324 rows; big: 36 models, 72 rows.
- The pre-registered analysis patch was then restored from the stash; the restored
  diff of `papers/transvrp/code` hashes to 8cef74f5…a183, identical to the value
  logged above before the test stream was opened. Analysis ran with it at 08:48.
- **Primary (section 1.4): WIN.** FULL vs BATON-eq at N = 10^5: mean Δ̄ = +0.823%,
  CI95 [+0.65, +0.99], s = 0.365, exact one-sided Wilcoxon p = 1.9e-06, 19/20
  instances better (δ = 0.70%). All four WIN conditions hold.
- Attribution (1.5): H2 FULL vs SCALAR @ 10^5 better (+0.83%, 20/20; the gain is
  information); H3 SCALAR @ 10^5 vs DP @ 10^6 equivalent; ARCH FULL vs MLP @ 10^5
  equivalent by the δ margin (+0.31%, CI95 [+0.21, +0.40], 20/20 better), so the paper
  says "neural regressor" only; M11 (boost) pending, run next because of WIN.
- Secondary family (Holm S1–S11) as in `results/expA/analysis_test/summary.md`.
  Notable: S1 (N = 100) FULL worse than BATON-eq (−1.34%, Holm p = 0.043); S10, S11
  FULL @ 10^5 better than BATON and DP at 10^6 paths. Data-size curve crosses at
  N = 500 (same crossover as the dev sanity output).
- Nothing else unexpected. Test suite with the patch: 237 passed.
- Results storage (author's decision): CSVs, merged tables and analysis outputs are
  committed; the 5353 per-day `.npz` arrays (1.2 GB, variance item 2(b)) stay local
  and are git-ignored; their sha256 list is committed as
  `code/results/expA/npz_manifest.sha256`.

### 2026-11-18 09:10 GMT+7 — boost arm M11 (WIN branch) started at commit 9f2a29b
- Same machine, CPU, 12 workers, same chunk cache. `sweep fit --stage boost`
  (HistGradientBoostingRegressor on the FULL globals, 10^5, reps 0-2, eligible routes),
  then dev eval + merge for sanity, then a second `FROZEN COMMIT` line for this arm,
  then test eval + merge with `--frozen-commit`.
- M11 analysis procedure, fixed now before any boost result: the analysis CLI has no
  boost input; M11 is computed when the merged table holds policy `boost`. So
  `main.test.csv` and `boost.test.csv` are concatenated row-wise (no code change)
  into `main_boost.test.csv`, and the analysis is run on it into
  `results/expA/analysis_test_m11`. The primary and S1-S11 there must equal
  `analysis_test` exactly (checked); only the M11 line is new. M11 has its own
  alpha = 0.05, outside Holm (section 1.5).
- Boost fit 09:11 to 09:23 (186/186 models, 0 skipped); dev eval + merge 09:23 to
  09:25. Dev sanity: 20 instances / 62 routes / 3 reps, every row fitted at 9f2a29b,
  0 rows below the oracle, 0 above 1.005 x none, all finite. No dev contrast with
  nn_full was computed.

FROZEN COMMIT: 9f2a29bff90081251a60302d0af5e9f0258377fd

### 2026-11-18 09:31 GMT+7 — boost arm M11 test result: equivalent
- Test eval + merge (boost) at frozen commit 9f2a29b, gate enforced: 09:25 to 09:29,
  186 models, 186 rows. Concatenation and analysis as fixed above, into
  `results/expA/analysis_test_m11`. Its summary equals `analysis_test` line for line
  except the M11 line, and curve.csv is byte-identical (checked).
- **M11 (FULL vs BOOST @ 10^5, alpha 0.05, outside Holm): equivalent.** Δ̄ = +0.254%,
  median +0.189%, CI95 [+0.17, +0.34], CI90 [+0.19, +0.32], 20/20 instances FULL
  cheaper, two-sided p = 1.9e-06. The CI90 lies inside ±δ (0.70%), so by section 1.5
  the paper's claim is about the state (information), not about neural networks:
  "trees on the same state suffice". FULL is consistently but immaterially cheaper.
- Experiment A is complete. Next: plan the manuscript with the author.

### 2026-11-18 19:37 GMT+7 — experiment B adopted (spec revision 3)
- Reason: BATON is under review and cannot be cited; the paper needs comparisons with
  published 2023–2026 algorithms. In the paper A's `baton_eq` is presented as
  Longstaff–Schwartz isotonic regression on (k, W). Literature: `LIT_2025_2026.md`
  (DOIs checked in Crossref); methods of Zhu et al. (Networks 2026) and Kadyrov et al.
  (ORP 2025) read from the PDFs: `METHODS_ALP_PPO.md` (PDFs local, git-ignored).
- Spec `EXPERIMENT_B.md` revision 3 after two independent reviews (`REVIEW_B.md`,
  `REVIEW_B2.md`, both "accept with required changes", all items addressed).
  Arms: THR, ALP-Z, RLSM, DOS, DQN (GPU), PPO; fresh stream test_b; A's test streams are
  never read by B.
- The author asked to implement every arm and keep the "good" ones; told that arm
  selection after test_b is forbidden. Arms leave the family only by the dev gates of
  section 7, decided before the FAMILY line; every arm in the family is reported.
- The author signed off all design thresholds T1–T15 of section 0 as written.
- Platform: DQN on RTX 5000 Ada (torch 2.6.0+cu124, CUDA checked), other arms CPU,
  12 workers.

### 2026-11-18 21:34 GMT+7 — experiment B implementation progress (M12–M18)
- Source verification of DQN, RLSM, DOS and the PPO code done (`VERIFY_CITATIONS.md`,
  spec revision 3.1). DQN code is `moda707/vrpvcsd_of` (the `vrp-sdo` link in the draft
  was the 2026 paper's instances). Material differences from the sources are listed in
  spec 3.0/12: the DQN source trains 3 to 5 million trials with an MLP on hand-built
  features (ours at most 240k transitions per pass with the set encoder); the PPO code has
  no value net (the paper does; the spec follows the paper); DOS source trains 3,000+d
  steps per date (ours at most 400); RLSM source regularises by K, not ridge.
  Reporting rule: the paper states the budget ratio plainly.
- Implemented with tests and mutation checks (`code/MUTATION_B.md`): M12 gate and test_b
  stream (reviewed independently: `CODE_REVIEW_B_M12_M13.md`; the review's required
  changes were applied), M13 THR, M14 ALP-Z, M15 RLSM, M16 DOS, M17 padded set encoder,
  M18 DQN. The edit to A's gate fixtures only changes the log line form to the anchored
  `FROZEN COMMIT: <hash>`; A's gate accepts a subset of what it accepted before. Full
  suite: 396 passed.
- Measured on the RTX 5000 Ada: one DQN update (batch 256, m = 17) takes 22.8 ms against
  the 5 ms prior of spec 9.1. The pilot (spec 9.3) replaces all priors; if the
  projection exceeds the trigger the ordered cuts apply, and launch-overhead
  optimisation of the DQN update (no change of the algorithm, equality tested) is
  allowed before the freeze.
- Not yet implemented: M19 PPO, M20 codecs/registry, M21 sweep integration (records
  `libraries` in payloads, family/model/library columns), M22 fidelity, M23 analysis_b.

### 2026-11-18 22:18 GMT+7 — experiment B: M19 PPO, M20 codecs/registry, DQN update speed-up
- M19 PPO and M20 codecs/registry implemented with tests and mutation checks
  (`code/MUTATION_B.md`). The DQN update (M18) was optimised before any fit without
  changing the algorithm (host syncs removed, packed copies, fused Adam, CUDA graph):
  17.9 ms to 2.15 ms per update; CPU path bitwise equal to the old path, GPU parameter
  difference about 1e-6 relative (fused Adam), tested with a kept reference path.
- Full suite: 461 passed in the first run; one test-isolation failure (a `reload` in
  test_expb_padded left a second class object for later isinstance checks) fixed in the
  test, not in the code.
- Open for M21: top-level `payload["libraries"]` for the gate; `dos.init_net` ignores
  `cfg.width` (defect, fix with a test); per-pass checkpoint selection for PPO (spec 6.3).

### 2026-11-18 23:06 GMT+7 — experiment B: M21 sweep integration
- B stages, per-pass curves for DQN/PPO, test_b row columns (family_sha256, model_sha256,
  library versions), top-level payload `libraries`, `manifest` CLI, DOS width fix.
  `b_smoke` fit + eval + merge on dev yields exactly the ten policies. A's stage job
  lists are unchanged (snapshot test). Full suite: 492 passed. test_b was never read.
- Note for cut (i) (reuse of A's FULL/ladder models): A's payloads do not record
  `libraries`, so gate item 8 refuses reuse stages; cut (i) cannot apply unless a
  provenance note for A's models is added first. With the faster DQN update it may not be
  needed; the pilot decides.

### 2026-11-18 23:58 GMT+7 — experiment B: M22 fidelity, M23 analysis_b, DOS diag; spec 3.2
- M22 `expb/fidelity.py` (dev gates, FAMILY derivation, `fidelity_dev.md` machine-parsed
  back by the gate) and M23 `expb/analysis_b.py` (refuses mismatched family hash,
  missing or extra arms, non-test_b rows, coverage != 20) implemented with tests and
  mutation checks. DOS now records the never-stop validation objective (and objectives
  for constant and carry stages), which gate B-DOS reads; without it DOS would have been
  dropped for a defect of ours. Fitted models are bitwise unchanged (digest test).
- Spec revision 3.2 (before any pilot): "G2 route-reps" defined as rep 0 of every
  eligible route (62 route-reps). No threshold of section 0 changed.
- Full suite: 582 passed. All of M12–M23 are implemented; no fit, pilot or dev run of B
  has been made, and test_b has never been read.
- Next: independent review of the whole B code, then the pilot (spec 9.3).

### 2026-11-19 05:45 GMT+7 — experiment B: whole-code review and fixes; spec revision 3.4
- Independent whole-code review (`CODE_REVIEW_B.md`, accept with required changes): 2 critical,
  8 major. No path to test_b without the gate, no future-information leak, no hidden
  handicap on THR, ALP-Z, RLSM, DQN or PPO were found. All findings fixed (mutation-checked):
  results directory of B stages (expB), manifest CLI, one GPU process, per-stage cut switches
  and `dos:cut` spelling, gate-side analysis cleanliness check, committed tuning record and
  the section 6.1 selection rule, `derive_family` for cut arms, per-route B-THR statistic,
  shared PPO predictor (evaluation about 11x faster), additional analysis reports.
- **Decisions by the author (2026-11-19), made before any pilot or fit; they only decide
  which arm is dropped for a defect of ours and never compare with FULL:**
  (1) T4: 3 SE becomes 4 SE (a correct THR was falsely dropped about 15% of the time at 3 SE,
  about 0.4% at 4 SE). (2) B-DOS: absolute tolerance 1e-6 replaced by relative
  0.02 x |always-stop - never-stop|, 400 steps per stage (the absolute tolerance is unreachable
  with a sigmoid output: best 94.9% of stages against the 95% rule). Evidence:
  `DOS_GATE_INVESTIGATION.md` (dev data only).
- Decision by the lead: cut (i) (reuse of A's models) struck; it cannot pass gate item 8 and
  is not needed with the faster DQN update. Cuts renumbered (i) drop DOS, (ii) 6 tuning
  routes, (iii) reps 3 to 2, (iv) P = 1.
- Spec is now revision 3.4 (changelog inside). Full suite: 682 passed. No pilot, tuning, fit
  or evaluation of B has been run; test_b has never been read.

### 2026-11-19 08:55 GMT+7 — experiment B pilot (spec 9.3), dev only, HEAD dda41a8
- Run: stage `b_pilot` (CON3-0, 4 eligible routes; every arm at N = 10^4, reps 0 and 1; timing
  cells at N = 10^5, route 3), fit 05:55–08:05, dev eval to 08:06. 70 models, 86 dev rows. No
  code or default changed; test_b not read.
- **Q1** done (682 passed). **Q2** pass: one cell per arm (thr, alpz, rlsm, dos, ppo, nn_full;
  route 0, N = 10^4, rep 0) refit in a separate directory gives bit-identical dev costs.
  The DQN rerun difference was not measured (not required to be bitwise).
- **Q3** pass: refit of FULL and ladder on 6 routes (CON3-0 routes 0, 1, 3; SCA3-0 routes
  0, 1, 3) at N = 10^5, rep 0, equals A's `main.csv` dev costs exactly (difference 0.0 on
  all 24 rows).
- **Q4** no violations: C_oracle <= C <= 1.005 C_none on every pilot cell. Observation
  (diagnosis, not a gate): PPO at N = 10^4 equals the never-handoff cost on 2 of 8 cells
  (no learning in one pass); tuning (spec 6) decides, nothing is changed here.
- **Q5** measured, route 3 (m = 17), N = 10^5, one pass, contention from other jobs included:
  DQN 53 s fit (76 s wall alone including start-up); PPO 2672 s (0.74 h, prior 1.15 h);
  DOS 134 s; THR 126 s; RLSM 3 s; ALP-Z 0.3 s. GPU concurrency: two simultaneous DQN
  processes took 198 s wall against 76 s for one, i.e. 0.77x throughput, below the 1.5x
  needed, so one GPU process is kept (as in 9.1).
- Projection with measured times, worst-case route times applied to all 186 jobs, P = 3 for
  DQN and PPO, sequential sum: FULL refit 10.0 h (A's measurement), ladder 0.2 h, THR + ALP-Z
  + RLSM + DOS 1.1 h, DQN main 9.4 h, PPO main 37.6 h (11 workers), tuning about 13.7 h (PPO
  8.9 h scaled by 0.74/1.15, DQN 4.2 h, RLSM and DOS 0.6 h), independence world 0.8 h,
  evaluation 4 h: **about 77 h <= 134.4 h. The trigger does not apply; no cut is made**
  (`ACTIVE_CUTS` unchanged). The DQN and tuning rows are estimates built from one timing cell
  and are checked again during tuning.
- **Q6** coverage: all six arms plus FULL and the ladder produced rows.

### 2026-11-19 17:50 GMT+7 — experiment B: tuning run times, cuts (i)–(iii) applied (compute only)
- Tuning on dev, 12 subset routes, rep 0, no cut yet: THR, ALP-Z, RLSM c0–c5, DOS c0–c1 and
  DQN c0–c3 finished (13:32 for DQN); PPO c0 finished 17:40 after 7.4 h wall. Measured on
  the 12 jobs (12 concurrent CPU workers): PPO 3-pass job 6.59 h mean (5.36–7.34 h), i.e.
  about 2.2 h per pass, three times the pilot's 0.74 h (a single timing cell with little
  contention); DQN 3-pass job 270 s mean. The PPO c1 run (started 17:40) was stopped at
  17:41 and discarded. **No PPO or DQN tuning score had been read when the following was
  decided; the decision uses run times only.**
- Projection with these measurements (sequential sum, P = 3, 3 replicates, 12-route tuning,
  no cuts): tuning done 12.1 h + PPO c1–c3 22.2 h; main: FULL 10.0, ladder 0.2, cheap arms
  1.1, DQN 186 x 270 s = 14.0, PPO 186 x 6.59 h / 12 = 102.1; independence world 0.8;
  evaluation 4: **about 166 h > 134.4 h**. Trigger (spec 9) applies; cuts in the order of 9.2:
  (i) drop DOS (-0.6 h of main; its tuning is sunk and stays on disk, not used): 165.9 h;
  (ii) tune on 6 routes for the unfinished PPO configs c1–c3 (6 jobs each, run concurrently,
  about 9.9 h): 153.6 h; (iii) replicates 3 to 2 for every arm including FULL and the
  ladder: main 126 h -> 85 h: **about 112 h <= 134.4 h**. Cut (iv) (P = 1) is not needed
  and is not applied. The scoring routes of every already tuned arm (THR, ALP-Z, RLSM, DQN,
  PPO c0) are restricted to the same 6 routes by `choose.py` (the rows already contain them;
  nothing is re-run).
- Action: `stages.ACTIVE_CUTS = Cuts(drop_dos=True, tune_routes="subset6", reps=(0, 1))`;
  FAMILY line will carry `dropped=[dos:cut]`; two tests that pinned the default are updated.
  test_b has never been read.

### 2026-11-20 03:30 GMT+7 — experiment B: tuning finished, configurations chosen by the 6.1 rule
- Tuning on dev only (rep 0, N = 10^5, the 6 routes of cut (ii) for scoring), all runs under
  the cut set logged on 2026-11-19 17:50, code `11ad4d8` for PPO c1–c3 (PPO c0, DQN, RLSM,
  THR, ALP-Z and DOS were fitted on the 12 subset routes before the cut; their scores are
  taken on the 6 routes). Wall: PPO c1–c3 ran concurrently 18:24 to 03:13 (about 8.8 h).
  DOS tuning (c0, c1) is sunk by cut (i) and is not used.
- Selection by `expb/choose.py` (rule 6.1, tie window 0.10 points, fewer passes, lower
  seconds, lower index), record `results/expB/tuning_record.json` (every score, fit seconds,
  hashes of the tuning CSVs). Scores are mean 100 (C_cfg − C_baton_eq) / C_baton_eq; negative
  means cheaper than BATON-eq on the tuning routes:
  - DQN: config c1 (lr 1e-4, target period 32,000 transitions), **P = 1** (c1@p1 −0.857;
    c3@p3 −0.838 is within 0.10, so the smaller pass count wins).
  - PPO: config c1 (lr 1e-4, gamma 1.0), **P = 3** (c1@p3 +0.245; c1@p2 +0.381, the drop
    from pass 2 to 3 is 0.14 < 0.5, so PPO is not labelled budget-limited by the 6.3 rule).
    PPO is dearer than BATON-eq on the tuning routes for every config (+0.24 to +3.7).
  - RLSM: config c2 (K = 100, ridge 1e-6) (−0.522; c4 and c5 are within 0.10 and slower).
  - THR and ALP-Z have no grid. DOS is cut.
- The DQN selection is noisy: scores of one config differ by up to 0.28 points between
  passes. This is reported as such; nothing is re-run.
- test_b has never been read. Next: the dev gates and the main fit (spec 5.3 and 7).

### 2026-11-24 07:30 GMT+7 — experiment B: dev gate run (spec 5.3 step 4) crashed after the gates; rerun by arm in parallel
- `python -m transvrp.expb.fidelity ... --chosen dqn=1,ppo=1,rlsm=2 --p-main 1 --cut dos` at F
  (`bf3edab`) ran 2026-11-23 13:54 to 2026-11-24 07:08 (about 17 h, one process, one core),
  computed every arm gate, then stopped with `ValueError: no tuning rows for rlsm@p1`: an
  operator error, `--chosen` takes only the arms with a pass curve (DQN, PPO), and RLSM was
  passed. Nothing was written; `fidelity_dev.md` does not exist; no gate result was read.
- Rerun with `--chosen dqn=1,ppo=1` (the tuning record's configs). To avoid another 17 h, the
  arm gates run in five processes through a driver outside the repository
  (`transvrp_run/fidelity_par.py`) that calls the frozen `gate_report`, `derive_family`,
  `budget_label`, `render_report` and `write_report` exactly as `fidelity.main` does, keeps the
  arm order of `B_ARMS`, and checks the budget labels before the gates. CODE is unchanged
  since F. Each arm gate depends only on its own stage files, so the report is the same as
  one sequential run (up to floating-point thread order inside tolerance-based checks).
- Lesson for later code (after test_b): long scripts must print progress.
- test_b has never been read.

### 2026-11-24 21:30 GMT+7 — experiment B: dev gates (spec 7), THR fails B-THR; no repair
- `fidelity_dev.md` written 21:05 by the parallel driver (arm wall times: RLSM 0.07 h, PPO
  0.35 h, DQN 1.48 h, ALP-Z 1.71 h, THR 13.9 h). Every arm passes B0 and P1. ALP-Z, RLSM,
  DQN, PPO pass their bug gates. THR passes monotonicity but fails (a): 55/62 routes within
  4 SE (88.7% < 99%). Budget labels: DQN not limited (gain 2→3 = 0.02), PPO not limited (0.14).
- Diagnosis (read-only, `transvrp_run/thr_diag.py`, same frozen functions, dev only):
  - 5 of the 7 failing routes (CON3-0 r0, r2; CON3-8 r1; SCA3-2 r1; SCA3-8 r0) have a
    simulated dev cost of exactly 0 on all 5,000 days, so SE = 0, while the DP value is a
    positive 0.0004–0.0067 (at most 0.009% of E0): a degenerate band, not a THR error.
  - The other 2 (CON3-2 r3, z = −5.0; CON3-9 r2, z = −4.75) are genuine; the z values lean
    negative overall (simulated cost below the DP value on 40 of 62 routes, largest gaps about
    2% of E0).
- Decision: no repair. The spec allows one repair for a bug in the arm; none was found, and
  changing the gate after reading its result is not allowed. Even without the 5 degenerate
  routes the share would be 55/57 = 96.5% < 99%, so the verdict does not depend on them.
  THR is evaluated on test_b as a descriptive arm. FAMILY from `fidelity.py`:
  family=[alpz, rlsm, dqn, ppo]; descriptive=[thr]; dropped=[thr:b_thr, dos:cut];
  references=[full, ladder]; independence=[b_alpz_ind, b_full_ind, b_ladder_ind, b_thr_ind].
- Reported, not fixed: the zero-SE degeneracy of the B-THR band and the negative lean of the
  THR simulated-minus-DP gap (an open question for the paper, not a gate change).
- test_b has never been read.
- Full test suite at F (`bf3edab`): 682 passed (2026-11-24, 2 h 37 min under load from
  another session). Commit M follows: manifests, merged dev CSVs, `fidelity_dev.md`, this
  log; no CODE change.

### 2026-11-25 00:05 GMT+7 — experiment B: test_b gate closed (spec 5.3 step 8), M = `5d47d9e`
- Lines printed by `gatecheck family-line --commit 5d47d9e946c241193613fc1c6cdee1c442fe5f35`;
  test_b has never been read. Next: test_b evaluation of every stage below, no commit until
  the last one.

FROZEN COMMIT (test_b): bf3edabd9857644c28ac4d301ea82063950715ff stages=[b_alpz,b_alpz_ind,b_dqn,b_full,b_full_ind,b_ladder,b_ladder_ind,b_ppo,b_rlsm,b_thr,b_thr_ind]
TEST_B FAMILY CLOSED: family=[alpz,rlsm,dqn,ppo] descriptive=[thr] dropped=[thr:b_thr,dos:cut] references=[full,ladder] independence=[b_alpz_ind,b_full_ind,b_ladder_ind,b_thr_ind] fidelity_sha256=10de648a66b15694a3d735f29a22a0a0bb8de0a10a2e29589be53394caa9267e manifests_sha256=c9a17214d138babdcc8c40b890b4226d0c0452768d9c5a959c6fa8eaaddb2483 code_sha256=62d89cd311ec66037067f266d49f2fb454e4eac66f6902707a854d1a63d6f64f analysis_sha256=179beae5100e74f950423e4457659253173200d516ac94dc1f0eae530a4d6e9f

### 2026-11-25 01:45 GMT+7 — experiment B: test_b evaluated and analysed (spec 5.3 steps 10–11)
- Correction: the heading of the previous entry (commit L) says 00:05 on 2026-11-25; the
  lines were written at about 23:55 on 2026-11-24. Nothing else in that entry changes.
- test_b evaluation of all 11 stages at HEAD `fab25c5` (frozen fit commit `bf3edab`), CPU,
  12 workers, 2026-11-24 23:55 to 2026-11-25 01:34; every gate check passed, no commit in
  between. `analysis_b` output in `code/results/expB/analysis_test_b/` (summary.md and CSVs);
  per-day `.npz` stay local, hashed in `code/results/expB/npz_manifest_test_b.sha256`.
- Primary family (FULL vs arm at 10^5, Holm over 4, positive = FULL cheaper):
  ALP-Z +11.33% [8.76, 13.91] WIN (20/20); RLSM +0.16% [0.09, 0.24] TIE_STRONG (17/20);
  DQN +0.16% [0.11, 0.21] TIE_STRONG (19/20); PPO +1.68% [0.46, 2.90] WIN (20/20).
  THR (descriptive): +11.01% [8.48, 13.54], 20/20.
- RE-EVAL FULL vs baton_eq: +0.85% [0.68, 1.02], 20/20 (A: +0.82%). Versus baton_eq:
  RLSM +0.69%, DQN +0.70% (cheaper), PPO −1.12%, THR −13.2%, ALP-Z −13.6% (dearer).
- Independence world (12 routes, rep 0): FULL, baton_eq, THR and ALP-Z are within ±0.1%
  (no difference). The loss of THR and ALP-Z in the main world comes from the dependence
  between stops that a load-only state cannot see, not from the DP itself.
- The compute table covers FULL only (`--models` takes one stage); other arms' fit times are
  in the merged CSVs.

### 2026-11-25 (afternoon) GMT+7 — experiment C adopted (spec revision 2)
- Reason: internal referee report on the TS draft (major revision) asked which features
  carry the gain, how it scales with dependence, for a model-based rich-state rival, and for
  the baselines B cut (DOS) or ran at one budget (PPO). The author asked to run all four
  (2026-11-25).
- `EXPERIMENT_C.md` revision 1 reviewed independently (`REVIEW_C.md`: accept with required
  changes; blocking: margin too wide for Q1, undefined estimand at rho = 0). Revision 2
  answers every blocking and required finding (changelog section 11).
- Nothing of C has been run. A's and B's test streams are not read again; C uses a new
  gated stream test_c.

### 2026-11-25 14:35 GMT+7 — experiment C: integration and pre-freeze fixes (no run on any C stream except a smoke)
- The five C modules were integrated, and the review findings were fixed: stage names, RLSM pickling, CDP tables
  rebuilt at eval rather than stored, CDP load grid, test gaps, breach table, and row-file naming.
  Full suite: 936 passed, 0 failed. 15 of 15 targeted mutations were caught.
- Bug found and fixed before any C fit: the B codec (`expb/codecs.py`) stored an RLSM
  predictor's weights but not its feature-set mask. Unpacking therefore rebuilt the unmasked
  featurizer, so RLSM arms F0/F0n/F1/F2 would have been evaluated on inputs different from
  those they were fitted on. The codec now stores the set name and rebuilds the masked
  featurizer. B's payloads store set=None and are unchanged, so B's results are not affected
  (all B RLSM arms used the full feature set).
- Deviation (declared before any C fit): BOOST-C predictions are clipped to [0, E0], whereas A's BOOST was
  not clipped. The clip guards against extrapolation by trees on feature subsets and does not apply to
  A or B.
- CDP load grid: the lower bound equals THR's data-driven bound computed on the training paths, and loads below it
  are clamped to the first grid point. The spec gives a 1001-point grid without fixing its
  lower end, so this is a specification, not a deviation.
- A smoke run on one CON3-0 route (dev, N=2000) wrote only to C:\work\transvrp_run\smoke_C and is not
  a result.

### 2026-11-25 17:15 GMT+7 — experiment C: independent code review answered; code commit (not F_C)
- Independent review of the integrated code: no blocking finding. It raised three
  should-fix items, all now fixed with mutation-checked tests:
  - The reuse identity check for B's FULL and PPO models (spec 4.3(b)) was never run and
    its test could not fail. It now runs against a worktree at `bf3edab`, writes
    `results/expC/identity_bf3edab.json`, and the test_c gate requires that record from a
    clean tree.
  - The test_c gate skipped the code hash for reused stages. It is now enforced; only the
    comparison of the fit commit with HEAD is skipped.
  - `analysis_c` ignored the family, descriptive and dropped lists of the pinned line. Holm
    now runs over the pinned family only.
- Minor items:
  - WS dimension: delivery and pickup active sets agree on all 20 plans (2m' holds), and an
    assertion was added.
  - A `rho` argument that conflicts with `world` now raises an error.
  - `dos_choice.json` now hashes the 48 DOS tuning row files; the choice is still c0.
- Identity on uncommitted code: all differences are 0.0 for b_full and b_ppo on 4 dev routes
  from 4 instances. It is re-run on the clean tree after this commit.
- Full suite: 970 passed, 0 failed (1:16:52).

### 2026-11-25 19:25 GMT+7 — experiment C: pilot (spec section 8) and fit commit F_C (heading time corrected from 19:40 on 2026-11-28; F_C was committed about 19:25)
- Pilot: CON3-0's 4 eligible routes (m = 9, 12, 12, 17), rep 0, N = 10^5, dev only, every C stage
  except c_ppolong_w6 (43 c_pilot_* stages). The run was at code `74a6163`, 12 workers, from
  17:15 to 19:22 on 2026-11-25. All 43 stages fitted, evaluated and merged; no NaN.
  - A first attempt at 17:14 omitted `--eligibility` for every stage; nothing was written,
    and the run was restarted.
  - Merged pilot CSVs: `code/results/expC/c_pilot_*.csv`. Models and rows stay local.
- Mean fit time per route-replicate on the pilot routes:
  | arm | fit time |
  |---|---|
  | ladder | <1 s |
  | THR | 195–211 s |
  | CDP | 164–203 s |
  | BOOST | 26–37 s |
  | RLSM | 21–36 s |
  | DOS | 279 s |
  - CDP is under the 10-min rule (spec 1.7), so the factor grid stays at 25 points per factor.
  - CDP evaluation also rebuilds the tables (about 3 min per job).
- Projection from these times:
  - All stages except PPO-long: 106 CPU-h of fit = 8.8 h wall at 12 workers, or about 11–12 h
    after scaling to the mean m of 14.6 (CON3-0 mean m is 12.5). Dev evaluation adds about
    3 h, mostly CDP table rebuilds.
  - PPO-long runs concurrently (spec estimate about 22 h).
  - Total about 22–25 h, under the 72 h ceiling, so no cut.
- Observation (pilot, dev; no decision depends on it): in W6 the fitted ρ is 0.599–0.601 on
  every pilot route, so CDP-true (ρ = 0.6 plugged in) gives the same decisions and costs as
  CDP. The CDP-true sensitivity is therefore expected to be nearly null at N = 10^5; it stays
  descriptive as specified.
- **F_C** is the commit that carries this entry. CODE is unchanged from `74a6163`
  (code_sha256 `cb9d59aa…3888`, as recorded in `identity_bf3edab.json`). From here on,
  CODE changes are allowed only as logged bug repairs (one per arm), until test_c has been
  evaluated.

### 2026-11-28 21:00 GMT+7 — experiment C: fit and dev evaluation finished; 72 h ceiling exceeded by PPO-long (deviation)
- Main stream (every C stage except c_ppolong_w6, 10 workers) ran from 2026-11-25 19:27 to
  2026-11-27 13:09 at HEAD `bb5840fd`, about 41.7 h. All 45 stages were fitted, evaluated on
  dev and merged; no FAIL. Two of the 45 stages (c_full_w6, c_ppob_w6) are eval-only reuse.
  - Throughput was about one third of the pilot projection. Each worker got about 0.6 of a
    core while it shared the machine with PPO-long's 12 workers and an unrelated GPU job.
  - Examples: THR fit took about 2.1 h per stage, CDP fit about 1.6 h plus 1.6 h of dev
    evaluation, and DOS fit 2.4 h.
- PPO-long (c_ppolong_w6, 12 workers, 12 subset routes, 9 passes) ran from 2026-11-25 19:27
  to 2026-11-28 20:50 (fit_wall 264121 s = 73.4 h, dev evaluation 60 s). All 12 models fitted.
  - Models finished from 2026-11-27 16:47 to 2026-11-28 20:49, so per-route wall time was
    21–73 h. Per-route CPU time was 31–47+ h, against the spec's 12.8–21.5 h.
- **Deviation (spec section 8, 72 h ceiling):** the run ended at about 73.4 h, which is 1.4 h
  past the ceiling of 2026-11-28 19:27. No cut from the spec's cut order was applied.
  - Cuts (i) and (ii) concern stages that had already finished before the ceiling.
  - Cut (iii), PPO-long to 6 passes, would have meant discarding 8 finished 9-pass models and
    retraining from scratch. That would end later than letting the run finish.
  - The 9-pass PPO-long of the pre-registration is therefore kept unchanged. The overrun
    affects wall time only, not any estimate.
- Next steps: dev gates (`python -m transvrp.expc.gates`), commit M, family-line gatecheck,
  commit L, then test_c with no commits in between.

### 2026-11-29 07:45 GMT+7 — experiment C: dev gates rerun with G-CDP-node parallelised (infrastructure only)
- The first run of `python -m transvrp.expc.gates` (started 2026-11-28 20:50) was still in
  G-CDP-node after 10.7 h. It ran single-threaded and printed no progress.
  - G-CDP-node rebuilds the CDP tables and runs a 20 000-path node check for every rep-0 route
    of six CDP stages, 372 routes in all, about 5 min each.
  - It was stopped at 07:36 without having written any output.
- Rerun at 07:38 with an out-of-repo driver, `C:\work\transvrp_run\gates_par.py`, on 14
  worker processes. The driver replaces `gates.gate_cdp_node` at runtime with a version
  that, per route, calls the same functions with the same arguments:
  - `sweep._spec_of`
  - `stages.cdp_train_paths`
  - `stages.cdp_tables_of`
  - `cdp.node_check(n=20000, seed=0)`
- Per-route results, and so the gate, are unchanged; only the order and the wall time
  differ. No repository code was changed, so CODE and the analysis hash are untouched.

### 2026-11-29 13:45 GMT+7 — experiment C: dev gates; CDP fails G-CDP-node (approximation, not a bug); C5 and C6 leave family C
- Gate report: `code/results/expC/fidelity_c_dev.md` (gates_par run, 07:38 to 12:07).
  - Pass: G0 on every fitted stage; P1 on every learned and DP arm in W6; G-W6 (hashes
    equal to A's); G-CDP0 62/62; G-DOS 3376/3376 stages; G-PPO on c_ppolong_w6.
  - G-CDP-node: W0 62/62 and W9 61/62 pass. W3 52/62, W6 46/62, WS 47/62 and CDP-true W6
    46/62 fail the 95% bar.
- Diagnosis on W6 (scripts `C:\work\transvrp_run\node_diag*.py`, read-only, no repo change):
  - In 59 of 62 routes the table value at the node (0.5, −0.5) is above the simulated mean
    cost of the node's own policy (median relative gap −0.4).
  - No simulated load falls below w_lo, so the load-grid clamp is not involved.
  - The 16 failing routes were re-checked two ways:
    - At the on-grid node (1/3, −1/3), with no interpolation between factor nodes, all 16
      pass.
    - At (0.5, −0.5) with tables rebuilt from 1024 instead of 256 eps draws, 5 of 16 pass
      and the gap barely moves.
  - Cause: the continuation cost is strongly convex in the factor. Adjacent nodes, 1/3
    apart, differ by up to a factor of three. Bilinear interpolation between nodes, the
    deployed design of section 1.7, therefore overstates C off the grid.
  - The tables, the posterior and the node check are coded as specified, so this is a
    limitation of the pre-registered approximation, not a coding bug. No bug repair is
    made: changing the interpolation or the grid would be a design change after F_C.
- Consequence, by the rule of section 6: the contrasts involving CDP, C5 (CDP vs BATON) and
  C6 (FULL vs CDP), leave family C and are reported descriptively. The CDP-true sensitivity
  and the Q2/Q3 CDP numbers were already descriptive.
  - Family C, as derived by the gate script: C1-B, C1-R, C2-B, C2-R, C3-B, C3-R, C4-B,
    C4-R, C7 (9 members; Holm over these 9).
  - The paper states the interpolation bias as a measured limitation of CDP.

### 2026-11-29 14:05 GMT+7 — experiment C: test_c gate closed, M = `b99da4c`
- Lines printed by `gatecheck family-line --stream test_c --commit b99da4c9fc3fb6be44a43ec8e5bdec901fc0a128`;
  test_c has never been read. Next: test_c evaluation of every stage below, no commit until
  the last one.

FROZEN COMMIT (test_c): bb5840fd00c743884319b22294683a5d178adfae stages=[c_boost_F0_w0,c_boost_F0_w3,c_boost_F0_w6,c_boost_F0_w9,c_boost_F0_ws,c_boost_F0n_w6,c_boost_F1_w6,c_boost_F2_w6,c_boost_F3_w0,c_boost_F3_w3,c_boost_F3_w6,c_boost_F3_w9,c_boost_F3_ws,c_cdp_w0,c_cdp_w3,c_cdp_w6,c_cdp_w9,c_cdp_ws,c_cdptrue_w6,c_dos_w6,c_ladder_w0,c_ladder_w3,c_ladder_w6,c_ladder_w9,c_ladder_ws,c_ppolong_w6,c_rlsm_F0_w0,c_rlsm_F0_w3,c_rlsm_F0_w6,c_rlsm_F0_w9,c_rlsm_F0_ws,c_rlsm_F0n_w6,c_rlsm_F1_w6,c_rlsm_F2_w6,c_rlsm_F3_w0,c_rlsm_F3_w3,c_rlsm_F3_w6,c_rlsm_F3_w9,c_rlsm_F3_ws,c_thr_w0,c_thr_w3,c_thr_w6,c_thr_w9,c_thr_ws]
FROZEN COMMIT (test_c): bf3edabd9857644c28ac4d301ea82063950715ff stages=[c_full_w6,c_ppob_w6]
TEST_C FAMILY CLOSED: family=[C1-B,C1-R,C2-B,C2-R,C3-B,C3-R,C4-B,C4-R,C7] descriptive=[C5,C6] dropped=[cdp:g_cdp_node,cdp_true:g_cdp_node] references=[baton,ladder,ppo_b] fidelity_sha256=add9f752cec1af49a4cc0013a278a9e9fbf477a2b82757caf987a0061e5a208e manifests_sha256=a7d501b84a881ec54e5411c6fc4e5e242dc93ff3340607e393d5ade9b7d8bb7a code_sha256=cb9d59aa168e8ac4ce059bf0370f41e2ec8f46c8f630eda1ce47ea8b54573888 analysis_sha256=1e45f1bd50e32d7563596799a4e691da3e3a85e652e94d33445e03d306db4a58

### 2026-11-30 05:20 GMT+7 — experiment C: test_c evaluated, analysis
- test_c evaluation of all 46 stages ran from 2026-11-29 13:53 to 2026-11-30 05:10 (about
  15.3 h, 16 workers, HEAD `9fa10d5`, no commit in between, no stage failed). Frozen commits
  as in the FROZEN lines above.
- `python -m transvrp.expc.analysis_c` → `code/results/expC/analysis_test_c/` (summary.md
  plus CSVs). The table heading still says "11 contrasts"; Holm is taken over the 9 family
  members (holm_k = 9), as the family line requires.
- Family C (Holm over 9; positive = first arm cheaper, % of cost):
  - C1 (F1 vs F0): BOOST +0.127, RLSM +0.130; both inside the ±0.25 margin → equivalent.
  - C2 (F1 vs F0n): BOOST −0.073, RLSM −0.131; equivalent.
  - C3 (F2 vs F1): BOOST +0.583, RLSM +0.550; Holm CIs above the margin → better.
  - C4 (F3 vs F2): BOOST −0.009, RLSM +0.003; equivalent.
  - C7 (FULL vs DOS): +0.222, Holm CI [−0.001, 0.445] inside ±0.7 → equivalent.
- Descriptive: C5 CDP vs ladder +0.94; C6 FULL vs CDP −0.096 (CDP ahead of FULL in W6).
  F2 carries the gain: share of the F0→F3 gain 1.01 (BOOST), 1.00 (RLSM). FULL closes 5.2%
  of the BATON-to-oracle gap in W6. PPO-long on its subset is 1.26 behind FULL and not
  distinguishable from B's PPO (+0.19, CI [−0.08, 0.45]). CDP-true vs CDP −0.003 (n.s.).
  In WS, CDP loses heavily to BATON (−5.0) and to THR (−15.9).
