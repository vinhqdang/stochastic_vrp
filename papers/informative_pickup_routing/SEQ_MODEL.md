# Sequential model specification (extension phase P0)

Companion to `EXTENSION_PLAN.md`. Fixed before any sequential result is computed; later
changes go to the changelog at the end with their reason and date, and must say whether an
outcome had been seen.

## 1. Cells and data

- Same LaDe pickup files (5 cities, pinned commit, SHA-256 digests as in the submitted ESM),
  same six regions per city, same days: training 05-01..07-31 (92 days), evaluation
  08-01..10-31 (92 days), snapshots at 08:00 and 10:00.
- A **cell** is (city, region, day, snapshot). Its couriers are all couriers of the region
  with at least one pending task and a pickup GPS fix within the preceding hour (the
  submitted eligibility rule, without the "at least two tasks" condition, so that couriers
  with one task can act as helpers).
- Pending tasks, positions, requested windows, travel model (25 km/h, 2 min dwell,
  distances as in the audit) and the region depot (region centre, as in `--bays depot`) are
  unchanged.

## 2. Volumes and information

- Volume of task j in area α: v_j = 1 + X_α / n_α, where X_α is the count of orders booked in
  area α in [t, t+H), H = 20 min, and n_α the number of pending tasks of α in the region at
  the snapshot (the submitted construct). X_α is treated as a latent quantity of the day that
  the dispatcher learns only by visiting.
- **Reveal:** the first completed visit to any task of α reveals X_α (so all of α's
  volumes).
- **Prior and posterior:** the prior is the day-aligned joint empirical law of
  (X_α)_α over the 92 training days in the same clock window (equal weights). After
  observations O = {α: x_α}, training day d gets weight
  w_d ∝ Π_{α∈O} exp(−(x_α − X_{α,d})² / (2 s_α²)), s_α = max(1, 0.5·sd_α), sd_α the
  training standard deviation of X_α. This keeps the cross-area dependence that the
  submitted model dropped (product law). Exact DP (§6) instead uses the 92 days as the
  support and exact conditioning on equality, applied to the training days themselves.
- **Sensitivity (look-ahead):** H = 20 with the window [t − H, t) instead.

## 3. Capacity, overflow and costs (cost units of the submitted paper)

- Courier capacity Q_k: p50 over training days of the courier's route load (capacity rule
  `p50` of `r2_lib.capacity_rule`); sensitivity p30, p75.
- A visit whose volume would push the load above Q_k is an **overflow**: the courier picks
  up what fits, drives to the depot, unloads and returns (detour km and time charged; the
  rest of its tasks shift later).
- Costs: courier km 0.10; late task 1.5 per task completed after its requested window close;
  on-demand driver: fee 8 (dispatch 5 + transfer 3) + 1.2 × 0.10 per km, starts at the
  depot; reassignment to another courier: coordination fee 1 + 0.10 per km of the
  helper's insertion detour; preemptive return: its km and time only. Sensitivities:
  coordination fee 0 and 3, on-demand fee 5 and 15, late penalty 0.5 and 5.

## 4. Decision process

- **Epochs:** whenever a courier completes a stop (and at the snapshot for all couriers).
- **Courier action at its epoch:** next task among its unvisited tasks, or a preemptive
  return to the depot.
- **Dispatcher action at the same epoch:** reassign any subset of that courier's unvisited
  tasks to (a) another courier, inserted by cheapest insertion, if its expected load after
  insertion stays ≤ its capacity under the current posterior, or (b) an on-demand driver
  (one per reassigned bundle, unlimited supply). A reassigned task is final.
- Objective: expected total cost to complete all pending tasks of the cell.
- The submitted two-stage model is the special case: one decision for the first visit,
  one dispatch at τ = t + 20, help only from dedicated standbys, no later decisions.

## 5. Policies

| Id | Policy | Learns across areas | Recourse |
|---|---|---|---|
| P0 | Recorded order (LaDe completion order), recourse only at overflow | no | forced return |
| P1 | A-priori EDD order + reactive recourse at overflow (cheapest of: forced return, on-demand driver, helper) | no | reactive |
| P2 | Restocking-based rollout (Goodson, Ohlmann & Thomas 2013; Goodson, Thomas & Ohlmann 2016; preemptive returns as Yang, Mathur & Ballou 2000): rollout over next stops; base = EDD order with optimal preemptive-return thresholds from a single-courier load DP under independent prior marginals | no | preemptive return |
| P3 | Fixed-sequence recourse DP (BATON type): EDD order; at each stop optimal choice of continue / hand the rest to an on-demand driver / return, from a load DP under independent prior marginals | no | handoff + return |
| P4 | Certainty-equivalent rollout: rollout as P5 but the base policy uses prior means, never posteriors | no | all |
| P5 | **Information-aware rollout (ours):** candidates = 4 nearest-or-earliest-due unvisited tasks + depot; 32 posterior scenarios per candidate; base policy = EDD order with, at each later epoch, the submitted dispatch rule (maximum-weight matching of helpers and on-demand drivers to routes on posterior expected savings); price-envelope bound prunes candidates | yes | all |
| P6 | First-visit-only (the submitted model) | at τ only | at τ only |
| PI | Perfect information (all X_α known at t), same action set | — | — |

Reported decomposition for P5 at every epoch: immediate cost of the chosen task versus the
**information value** = (cost-to-go under P4's base) − (cost-to-go under P5's base) for the
same candidate, the "current cost or information gain" quantity.

## 6. Gates (thresholds fixed now)

- **G1 helpers:** share of evaluation cells (H = 20, p50) in which at least one courier
  pair (k, k') exists with k' able to take one of k's tasks (expected-load slack ≥ 1 parcel
  and arrival before the task's window close). Go if ≥ 20 %; otherwise on-demand drivers
  are the primary help and couriers a secondary case (the paper continues either way).
- **G2 does the sequence matter:** small cells (one courier, ≤ 7 tasks, ≤ 3 areas, on-demand
  driver and returns only), exact DP over the 92-day support. Quantities: V_DP (fully
  adaptive), V_FV (P6), V_FIX (best fixed order with adaptive recourse), V_PI.
  g = Σ(V_FV − V_DP) / Σ(V_FV − V_PI) over cells. **g < 0.05 → stop and decide with the
  author** (the paper becomes "the first stop is almost all that matters"); otherwise go.
  Also report (V_FIX − V_DP), the part due to adapting the order itself.
- **S1 sensitivity map (exploratory, specified 2026-12-19 after G2; not a gate).** Question:
  in which regime does information about pickup volumes pay? Grid: driver fee
  F ∈ {8, 1, 0.25} (km rate unchanged) × spread λ ∈ {1, 4, 16}, where each area's
  training counts are stretched about their mean, X' = max(0, X̄ + λ(X − X̄)) (clipping
  raises the mean slightly; reported). Courier capacity Q kept at the G2 value. Same cells
  as G2 restricted to 3–6 tasks; 60 instances per city, seed 0, the same instances in all
  nine settings. Quantities: V_PI, V_DP, V_FIX, V_FV, V_EDD as in G2, plus the no-learning
  control V_OL (best open-loop plan: a fixed order, fixed return points and a fixed hand-off
  point chosen before any volume is seen, evaluated over the rows; overflow still forced).
  Reported per setting, pooled, as shares of V_DP: value of information V_OL − V_DP, of which
  order adaptivity V_FIX − V_DP; perfect-information gap V_DP − V_PI; share of instances whose
  optimal first action is a hand-off; day-cluster bootstrap 95 % intervals. No threshold;
  the result says where (if anywhere) the information claim can live.
- **G3 benchmark (primary contrast, fixed now):** realised cost of P5 minus P2 per cell,
  all evaluation cells, five cities pooled with day-cluster bootstrap (10,000 resamples,
  seed 0); per-city contrasts with Holm. Secondary: P5 − P3, P5 − P4 (value of learning),
  P5 − P6 (value of the sequence). Go to writing whatever the sign; the sign decides the
  claim.
- **G4 compute:** P5 median time per epoch ≤ 2 s on the evaluation machine.

## 7. Modules (Haiku implements with tests; Sonnet reviews)

1. `seq_cells.py` — build cells (§1) and the per-area prior/posterior (§2); tests: posterior
   weights sum to one, exact-equality conditioning on a toy table.
2. `seq_sim.py` — event simulator of §3–§4 for a given policy and realised day; tests:
   cost decomposition adds up, overflow detour, no task served twice, reassignment final.
3. `seq_dp.py` — exact DP for G2 small cells; tests against brute force on 3–4 tasks.
4. `seq_policies.py` — P0–P6, PI; tests: P1 = P0 when the recorded order is EDD; PI ≤ all
   on every scenario of a toy cell; P5 with one scenario equals P4.
5. `run_seq_g1.py`, `run_seq_g2.py`, `run_seq_eval.py` (checkpointed per cell, resumable),
   `run_seq_stats.py`.

Code stays in this directory (self-contained, no `svrpspd_wdro/` imports beyond what the
submitted code already used).

## 8. Changelog

- 2026-12-18: written (P0).
- 2026-12-18: P2 attributed to the verified Goodson papers (no outcome seen).
- 2026-12-18 (G1 outcome): **G1 fails** at the pre-registered headline (p50 capacity):
  3 of 4,048 evaluation cells (0.07 %, Wilson [0.03 %, 0.22 %]) have a courier with
  expected-load slack ≥ 1 that can reach another courier's task in time. Following the
  rule fixed above, **on-demand drivers are the primary help** and transfers between
  couriers a secondary case. Reason, stated after the outcome: each courier's capacity is
  the median of its own training-day loads, and under the uniform prior its expected load
  is the mean of the same loads; right-skewed loads put the mean above the median, so the
  construct leaves almost no courier with slack. Reach almost never binds (81.6 % of cells
  pass reach alone, i.e. every cell with two or more couriers). A p75 capacity gives 24.4 %;
  it was computed after the p50 outcome was seen and does not change the decision.
  Implementation: `seq_cells.py`, `run_seq_g1.py`, 7 tests; outputs `manuscript_results/seq/`.
  Python 3.11 venv outside the repo (scipy needed by the audit module).
- 2026-12-18 (G2 outcome): **G2 passes** (GO). Pooled g = 0.908, day-cluster bootstrap
  95 % [0.899, 0.917], 1,706 single-courier instances (3–7 tasks, ≤ 3 areas) over five
  cities; per city 0.88–0.93. Zero ordering violations. Decomposition, read after the
  outcome: of the gap Σ(V_FV − V_PI) = 53.9, later recourse decisions with the best fixed
  order recover 48.8 (V_FV − V_FIX), adapting the order to revealed volumes only 0.15
  (V_FIX − V_DP, 0.3 % of the gap; strictly positive in 267 of 1,706 instances), and
  perfect information would add 4.9 (V_DP − V_PI). So the sequence of decisions matters,
  but the information-driven choice of order is small on these cells. Caveat: 64 of 300
  seven-task instances (21 %) exceeded the 60 s / state budget and were skipped, so the
  sample leans to smaller cells. Implementation: `seq_dp.py` (85 tests with seq_cells),
  `run_seq_g2.py`; outputs `manuscript_results/seq/g2_*`.
- 2026-12-18 (G2 review, correction): the decomposition above misreads V_FV − V_FIX.
  V_FIX beats V_FV by (a) a freely optimised static order instead of EDD and (b) preemptive
  returns, which P6 lacks; neither uses revealed volumes. On a re-solved sample of 106 hz
  instances (≤ 5 tasks) the split was about 1/3 order, 2/3 returns. The on-demand driver
  (fee 8 against a mean instance cost of 0.38) was never the optimal immediate action in
  that sample, so the help channel is inert on these cells. Only V_FIX − V_DP (0.15) and
  V_DP − V_PI (4.9) are information quantities. Code matches the spec; one deviation:
  lateness is judged at service start (seq_dp.py), not completion. Missing controls before
  any information claim: V_FIX with the posterior frozen at the prior, and P6 extended with
  returns and an optimal static order.
- 2026-12-19 (S1 outcome, exploratory): 300 instances (3–6 tasks, 60 per city) × 9
  settings, no skips, no ordering violations, 176 tests. Shares of Σ V_DP: order
  adaptivity V_FIX − V_DP ≤ 0.1 % in every setting. Value of information V_OL − V_DP is
  2.4 % at the data (λ = 1, any fee; the driver is never the first action) and reaches 7.0 %
  [5.8, 8.2] only at F = 0.25 with λ = 16, where V_DP − V_PI = 13.1 % and 1.7 % of instances
  hand off at once. Caveat: the clipped stretch is not mean-preserving; mean X rises 2.7×
  at λ = 4 and 9.7× at λ = 16, so the extreme setting changes volume level as well as spread.
  Reading: revealed volumes pay through the help and return decisions when help is cheap and
  volumes are very uncertain; choosing the visit order to learn them does not pay in any
  setting tried. Files: `seq_sens.py`, `run_seq_s1.py`, `test_seq_sens.py`, `seq_dp.py`
  (driver fee, V_OL and first-action options; defaults reproduce G2), `manuscript_results/seq/s1_*`.
- 2026-12-19: the author chose a semi-synthetic study (LaDe geometry, parametric volume
  law) aimed at a less selective journal, with the LaDe results reported alongside.
  Specification fixed before any run: `SIM_SPEC.md` (study S2, 54-setting grid).
- 2026-12-19 (S2 outcome, see `SIM_SPEC.md`): 150 instances (30 per city; the 50-per-city
  plan exceeded the time rule) × 54 settings; 7,128 solves, 972 skipped (955 state limit,
  17 time; about 18 per setting), zero ordering violations, 308 tests. Primary contrast
  P2 − P5 is 0 to 0.3 % of Σ V_DP in every setting; no setting meets the 1 % criterion.
  The certainty-equivalent rollout P4 beats P5 by 1.2–1.5 % in every setting. Value of
  information V_OL − V_DP ≤ 0.5 %, V_DP − V_PI ≤ 0.2 %. Calibration: LaDe gives c = 5.9
  (spiky counts) and ρ = 0.17, so LaDe lies outside the grid (the law needs c < 1); the grid
  chosen before the run was milder than the data. P2's base also ignores within-area
  learning (recorded interpretation). Files: `sim_law.py`, `seq_policies.py`,
  `run_seq_s2.py`, three test modules, `seq_dp.py` (row weights, area hand-off; defaults
  reproduce G2 and S1), `manuscript_results/seq/s2_*`.
- 2026-12-19 (S2b outcome, `SIM_SPEC.md` §8): spike law (p = 0.04) at the LaDe spread
  (CV 4.82) and half of it (2.41); K = 24.61, b = 0.016 and K = 12.81, b = 0.508. Same 150
  instances × 48 settings; 6,984 solves, 216 state-limit skips, zero time-outs, zero ordering
  violations, 384 tests; shares recomputed independently from the CSV. P2 − P5 is positive
  with lower bound above zero in all 48 settings but small: 0.2–1.2 % of Σ V_DP; 0.75 %
  [0.4, 1.3] at the LaDe point (CV 4.82, ρ 0.17, F 8). Only CV 4.82 with ρ = 0.9 exceeds 1 %
  (1.1–1.2 %). The certainty-equivalent rollout P4 beats P5 by 1.1–1.5 % in every setting.
  Value of information V_OL − V_DP is 0.5–1.6 %, V_DP − V_PI ≤ 0.7 %. The capacity quantile
  q has no effect: with p = 0.04 the 0.5 and 0.8 quantiles of the route load coincide.
  Reading: even at the LaDe spread, visiting to learn is worth at most about 1 % and the
  simplest rollout (P4) is the best policy tested. Files: `sim_law.py` (spike law),
  `seq_policies.py` (product weights), `run_seq_s2.py` (study config; S2 reproduced),
  `run_seq_s2b.py`, `test_sim_law.py`, `test_seq_s2b.py`, `manuscript_results/seq/s2b_*`.
- 2026-12-21 — **S2c (manuscript E5; SIM_SPEC §9): base order × treatment of uncertainty.** Two new
  one-step look-ahead rules complete a 2×2 with P5 and P4: P5o (base = best fixed order with
  adaptive recourse under the posterior, i.e. V_FIX from the successor state) and P4e
  (deterministic optimum at posterior means with the order restricted to EDD). Same 150
  instances, q = 0.5: 24 spike-law settings (3,492 solved / 108 state skips) and 27 three-level
  settings (3,564 / 486); zero time-outs, zero ordering violations; V_DP, P4, P5 reproduce the
  S2/S2b checkpoints exactly (max difference 0); 479 tests. Result: the base order explains the
  P4–P5 gap. P5 − P5o is 1.32–1.53 % (three-level) and 1.57–1.73 % (spike), ≥ 99 % of P5's gap
  in every setting; P5o is at most 0.01 % above V_DP pooled in all 51 settings (above V_DP on 3
  of 7,056 tours, max 0.03 % of a tour). Treatment of volumes is second order: P4 − P5o is
  0.00–0.28 % / 0.15–0.49 % (distributions better; interval above zero in 9/27 and 24/24),
  P4e − P5 is 0.00–0.07 % / 0.04–0.41 %. LaDe point: order effect 1.71 % [1.08, 2.49], volumes
  effect with optimised order 0.32 % [0.14, 0.60]. Reading: the best rule tested is a rollout of
  the best fixed order; P4 beats P5 because of its base order, not because it ignores
  uncertainty, and no learning enters these contrasts. Bug fixed during the run: checkpoint
  loader did not convert P5o/P4e (summary step only). Files: `run_seq_s2c.py`,
  `test_seq_s2c.py`, `seq_policies.py` (EXTRA kinds), `manuscript_results/seq/s2c_*`.
- 2026-12-21: S3 (manuscript E6, cost of ignoring cross-area dependence) done on three laws: LaDe empirical 0.028 % [0.013, 0.048] of V_DP with bound 0.915 %, E3/E4 laws at most 0.54 % (rho = 0.9), 0 violations. S4 (E7, information-relaxation certificates) done: validation on 300 tours, LB(W_o) within 0.017 % of V_DP, 0 violations; long part on 50 tours with 7 tasks (8–10 tasks infeasible in memory), certified share 0.199 % [0.056, 0.460], 47 of 50 tours within 1 %. Both studies integrated into `submission_access/ipr_access.tex`.
