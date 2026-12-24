# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project

Research codebase for **stochastic vehicle routing**, structured as one
shared engine (`svrpspd_wdro/`) plus one directory per paper under
`papers/`. More papers will be added over time; new per-paper code goes
in a subpackage of `svrpspd_wdro/` (e.g. `core/`, `ev/`) so everything
shares the same instances, simulator, cost model, and test suite.

### Paper 1 — BATON (papers/baton/, PUBLISHED: Computers & OR 197 (2027) 107752, doi:10.1016/j.cor.2026.107752)

SVRPSPD with two coupled layers:

1. **Planning** — ALNS route construction under six capacity-feasibility
   gates (deterministic, SAA-CVaR, Wasserstein-DRO, plus published robust
   baselines: Gounaris inflation, Bertsimas–Sim budget, moment-DRO).
2. **Execution** — online mid-route handoff policies under demand
   uncertainty. Contribution: **BATON** (Backward-induction AcTion
   pricing for ONline recourse; code labels keep the historical v2_lsm/
   v2_act names): peak-aware labels + a Longstaff–Schwartz optimal-
   stopping trigger over {continue, handoff, depot-restock} — no
   threshold parameter. Benchmarked against the endpoint-threshold
   predecessor (ablation), tuned thresholds, published rule-based
   recourse (pi1–pi3), a plug-in DP, and a clairvoyant oracle.

Costs follow a three-class fleet model (planned / standby / emergency
vehicles) with per-stop price schedules built from real route geometry —
see `svrpspd_wdro/core/costs.py`.

Reviews (3 reviewers, CAOR-D-26-01885) arrived September 2026; revision
1 was submitted 27 September 2026 (`r1/`, git tag `baton-r1`). Second-
round reviews arrived Oct–Nov 2026; revision 2 files are in `r2/` (response letter, portal replies, diff
against `baton-r1`, flat ZIP). A first upload on 6 November lacked the
responses; the complete revision was submitted 8 November 2026 (git tag
`baton-r2`). Accepted 24 November 2026 (CAOR-D-26-01885R3); Reviewer 2's remaining
minor suggestions go into the proofs. Edit only for proof corrections
(see its STATUS.md).

### Paper 2 — TEMPO (papers/tempo/, UNDER REVIEW at Transportation Research Interdisciplinary Perspectives, submitted 2026-12-14)

**Current version (Nov 2026):** `tempo.tex`, *Learning the day as a
fleet: pooled demand evidence for recourse in VRPSPD*; TEMPO now expands
to Team Evidence and Multilevel Pooling for Online recourse (two-level
Bayesian day factors pooled across the fleet, BATON policy library).
Submitted to Computers & Operations Research on 2026-11-30 (package in
`papers/tempo/submission_cor/`); **desk-rejected for scope on 2026-12-02**
(editor: target a transportation journal; `reviews/cor_decision_2026-12-02.md`).
The author accepted the transfer to Transportation Research Part B on
2026-12-02 (package `papers/tempo/submission_trb/`); **desk-rejected there on
2026-12-07** after the initial suitability review (fit only;
`reviews/trb_decision_2026-12-07.md`). Submitted to Transportation Research
Part E on 2026-12-07 (package `papers/tempo/submission_tre/`, adds a
managerial-implications section); **rejected after review on 2026-12-13**
(AE: validation relies on simulated scenarios and proxy bike-sharing data;
`reviews/tre_decision_2026-12-13.md`). **Submitted to Transportation Research
Interdisciplinary Perspectives on 2026-12-14** as a new submission (manuscript `tempo_trip.tex`,
package `submission_trip/`, commit `cca5691`; adds recorded courier operations from Meituan and
Ele.me); **frozen while under review**. Submission
history table in `papers/tempo/STATUS.md`. The e-process description below is the
rejected TRSC version (`main.tex`).

E-process (e-value) monitoring of a running routing plan under multiple
stochastic factors — demand, diurnal/weather travel times, congestion
shocks, accidents, vehicle breakdowns, dwell times. One master
likelihood-ratio martingale tests H0 "the day is following the planning
model"; crossing 1/alpha triggers re-optimization with anytime-valid
type-I error control. The novel coupling: predictable (previsible)
tilt/weighting of the per-channel bets driven by decision-relevance
computed from BATON's fitted continuation costs and price schedules.
TEMPO = Tilted E-Martingale Process for Online re-optimization.
Evaluation set is identical to BATON's (Dethloff + Salhi-Nagy + city,
same plan cache). Spec: `papers/tempo/PROJECT.md`. Code: `svrpspd_wdro/ev/`.

Rejected at TRSC (Nov 2026; reports in `papers/tempo/reviews/`). The
redesign — explicit SVRPSPD + BATON recourse execution layer, a
value-innovation e-process testing a decision-relevant composite null,
fleet-level realised-cost comparisons against tuned periodic, continuous
and cost-based triggers — is in `papers/tempo/REVISION_PLAN.md`. `main.tex` stays as the TRSC record;
the submitted paper is `tempo.tex`.

### Paper 3 — CSoNet 2026 / JOCO combinatorial-scheduling paper
### (papers/csonet2026/, MAJOR REVISION at JOCO)

A standalone, independent combinatorial-optimization theory paper:
Minimum Weighted Hazard-Exposure Dispatch (MWHED), a single-machine
scheduling problem for dispatching a vehicle/crew from one depot to
sites racing a spreading hazard (wildfire, flood, contamination,
congestion) before a per-site deadline. NP-hardness via an equal-
deadline-reduces-to-knapsack argument, an exact pseudo-polynomial DP,
an FPTAS, and a matroid-greedy tractable special case (equal dispatch
cost). Target: CSoNet 2026's Journal Track → Journal of Combinatorial
Optimization. Deliberately shares NO code, instances, or results with
BATON or TEMPO — see `papers/csonet2026/README.md` for why (both other
papers are under review elsewhere; JOCO/CSoNet explicitly prohibit
simultaneous submission and salami-slicing).

### Paper 4 — WRNF (papers/wrnf/, ABANDONED 2026-07-27 — scooped)

Abandoned before drafting. The thesis — that type-1 Wasserstein
robustness over unbounded support leaves the decision unchanged — is
**published**: Mohajerin Esfahani & Kuhn (2018) Remark 6.7 states it
verbatim (naming the newsvendor), and Duque, Mehrotra & Morton, SIAM J.
Optimization 32(3):1499-1522 (2022) do the two-stage version, including
the bounded-support contrast, with a supply-allocation testbed that is
essentially the model we built. Byeon-Fang-Kim (SIOPT 2025) and Byeon
(arXiv:2501.05619) own the dual-vertex modulus mechanism.

Do NOT resume it. `papers/wrnf/PROJECT.md` opens with an abandonment
banner listing every scooping citation plus two technical errors found
in our own claim; `STATUS.md` records the decision. Kept as a
documented negative result. The prototype numerics are correct, just
not novel.

### Paper 5 — ECLAIR (papers/eclair/, UNDER REVIEW at Constraints, SI LLM-Solve)

*E-process Certification of LLM-generated Constraint Models with
Adaptive Instance Routing.* Target: **Constraints (Springer)**, LLM+CP
special-issue CFP. An LLM generates k candidate constraint models from
a natural-language spec; ECLAIR runs a stream of imperfect probes
(exact micro-instance oracles, provably valid metamorphic relations,
cross-model feasibility checks), bets against each candidate's
faithfulness with an e-process (anytime-valid via Ville; e-BH across
the repair tournament), and routes solver-seconds Kelly-style to the
(candidate, probe) pair with the best expected log-evidence per
second. Ports TEMPO's e-process *technique* but deliberately shares
NO code, instances, or results with papers 1–3 (same separation
argument as paper 3) — all ECLAIR code stays inside `papers/eclair/`.
Spec: `papers/eclair/PROJECT.md`; adoption record: `RESEARCH_LOG.md`.

### Paper 6 — PARCEL (papers/parcel/, REJECTED at AAMAS 2027 on 2026-12-22 — open, being extended for JAAMAS)

**Current target: JAAMAS** (Autonomous Agents and Multi-Agent Systems, Springer; no deadline;
IJCAI 2027 considered and dropped). Manuscript: `papers/parcel/jaamas/parcel_jaamas.tex` (complete draft 2026-12-22, not submitted). Plan: `papers/parcel/jaamas/EXTENSION_PLAN.md`; AAMAS review
checklist: `papers/parcel/ijcai/REVISION_PLAN.md`. The influence-maximization
framing described below is dropped in the new version.

*Price-Aware Relay of Context over Endogenous Links.* Target:
**AAMAS 2027**, Hanoi, 3–7 May 2027. Dates verified against the
official call: **OpenReview author registration 2026-09-17**, abstracts
2026-10-01, full papers 2026-10-08, notification 2026-12-21.
**8 pages** + unlimited references, LaTeX mandatory, **double-blind**
(so BATON/TEMPO take third-person citation). Multi-agent LLM systems
forward whole
contexts between agents and pay for it in billed tokens. The obvious
framing is influence maximization, and the paper's first contribution
is that this framing **fails**, for two independent reasons: per-agent
context saturation breaks **monotonicity** (more context measurably
degrades an agent), and complementary facts break **submodularity**
(two inert facts can be jointly decisive). Both are required for the
greedy `(1-1/e)` result and everything built on it (RIS, IMM, the
GPU/learning descendants). The money constraint is *global* (a token
knapsack) while degradation is *per-agent*, and that tension is the
theorem territory: the budget rewards concentrating spend, saturation
punishes it. The positive result is an **admission price** — send a
fact to an agent only when its relevance-per-token clears that agent's
current marginal degradation rate — and the restriction is *derived* as
a dominance property, not assumed: a fact failing the test both lowers
utility and burns budget, so no optimum contains one. Theory targets
and hardness: `papers/parcel/PROJECT.md` §5; the price derivation: §9.

Two standing cautions recorded in its `VERIFY_CITATIONS.md`: a
"−55.89%" degradation statistic circulating in search results **does
not exist in the cited paper** and must never be used; and Shi & Lai
(TCS 990:114409, 2024) already cover non-monotone non-submodular
maximization under a knapsack, so PARCEL's novelty must live in the
model rather than in an abstract optimization theorem.

The VRP link is a **contrast, not shared machinery**: goods are
conserved, context is copyable, so routing intuitions do not transfer —
only *capacity* does (a context window is rivalrous like vehicle
capacity). Shares NO code, instances, or results with papers 1–3; all
PARCEL code stays inside `papers/parcel/`.

Resolved thread from paper 4: BATON's W-DRO gate in
`svrpspd_wdro/core/wdro_exact.py` adds a **route-independent** constant
`epsilon/(1-alpha)` to a CVaR gate, so it is the SAA-CVaR gate at a
tighter threshold. Revision 1 of BATON states this explicitly (Section
4.1) and presents the gate as a more conservative regime.

### Paper 7 — QUASAR (papers/quasar/, UNDER REVIEW at Discover Quantum Science, technical check resubmitted 2026-12-09)

*Quantum Amplitude estimation for Stochastic vehicle Routing.* Quantum
algorithms for chance-constrained / CVaR SVRPSPD: a coherent reversible
oracle for the route peak-load predicate (Qiskit), amplitude estimation of
gate quantities, coherent common random numbers (base and moved route on
one superposed scenario register; an insertion moves the peak by at most
one demand, so the difference is an indicator of a narrow window), nested
cheapest-feasible move search, and a fault-tolerant crossover analysis.
Shares instances, scenario generators and route conventions with the
engine; quantum code in `svrpspd_wdro/quantum/`, tests in
`svrpspd_wdro/tests/test_quantum_*.py`. Spec: `papers/quasar/PROJECT.md`.
Roles for this project: the master session plans and designs algorithms;
execution is delegated in small specified modules with tests; review is a
separate pass.

### Paper 8 — RARECERT (papers/rarecert/, UNDER REVIEW at Queueing Systems, submitted 2026-11-22)

*Certifying rare overflow risk of regional pickup-and-delivery plans.*
Spin-off of QUASAR direction A (2026-10-14): certify service levels
10⁻³…10⁻⁶ of a given SVRPSPD plan by importance sampling (factor shift +
stage mixture of conditional twists, extending Glasserman–Li 2005 from a
sum to a maximum over stages); mixture IS for unions (Owen et al. 2019)
and the copula two-step are NOT claimable. Uses the region set
(`data/Region`, `results/plans_Region`). Separation from TEMPO: no
e-values. Spec: `papers/rarecert/PROJECT.md`.
Rejected by INFORMS J. Computing on 2026-11-13 (area editor, no review:
model too narrow; suggested *Probability in the Engineering and
Informational Sciences*, which is gold open access with an APC the author
cannot pay). Rewritten as a probability paper with complete proofs and **submitted to
*Methodology and Computing in Applied Probability*** (Springer, no fee
without OA) on 2026-11-13 (commit `68f1c6b`; package
`papers/rarecert/submission_mcap/`); **rejected there after review (editor
comments in `papers/rarecert/reviews/mcap_decision.md`: model too specific for
applied probability; suggests a stochastic-optimization / transportation / OR
journal)** and then **submitted to *Queueing Systems*** (Springer,
hybrid; unchanged package, no APC: do not choose open access) on 2026-11-22.
**Frozen while under review** (see its STATUS.md and
`reviews/ijoc_decision_2026-11-13.md`).

QUASAR (paper 7) outcome so far: four honest tests (search inside the
optimiser, black-box simultaneous estimation, per-route certification,
rare events against mixture IS) found no regime where quantum amplitude
estimation beats the best classical method on this model; see
`papers/quasar/REFRAME_M4.md` and `DESIGN_RARE.md`.

### Paper 9 — SORTIE (papers/sortie/, UNDER REVIEW at EJOR, submitted 2026-11-10)

*Stochastic Ordered Route fairness with Tour-consistency via Integral
Evaluation.* Fair CVRP (ordered measures: max, range, GMD, MAD, variance;
every route a shortest tour of its customers, after Ljubić–Puerto–Torrejón
2026) when travel times are random. Ex-ante vs ex-post fairness, the
Poisson–binomial order-statistic integral (PBOI) for expected ordered
measures, rank prices, the fairness-illusion bound, and risk-consistent
tours (L + κv√W, supported Pareto, parametric Held–Karp). Instances are
slices of CVRPLIB X-n641-k35. Self-contained: shares no code, instances or
results with the papers under review; all code in `papers/sortie/code/`
(102 tests). Submitted to the European Journal of Operational Research on
10 November 2026 (commit `aaaecad`; package in
`papers/sortie/submission_ejor/`). **Frozen while under review** (see its
STATUS.md). Report: `papers/sortie/REPORT.md`.

### Paper 10 — TRANSVRP (papers/transvrp/, UNDER REVIEW at Operations Research Letters as a short theory note, submitted 2026-12-11)

Transformer / LLM methods for stochastic VRP (SVRPSPD), seeded by
OR-Transformer (Liu et al., arXiv 2609.01933v2: permutation-equivariant
Transformer + pathwise gradients through a differentiable simulator, for
stochastic joint replenishment). Candidate directions (amortised
continuation value vs BATON; hybrid pathwise training; LLM heuristic design;
LLM weight-space editing) and go/no-go tests are in `papers/transvrp/PROJECT.md`.
Self-contained code in `papers/transvrp/code/` (copied BATON baseline, parity-tested); submitted to Transportation Research Part C on 2026-12-01 (elsarticle; *Recorded pickups and deliveries improve learned recourse in stochastic vehicle routing*; package in `submission_trc/`, tag `transvrp-trc-submitted`); **rejected at prescreening on 2026-12-03** (not enough theory or emerging-technology angle for Part C; `reviews/trc_decision_2026-12-03.md`); submitted to Computers & Industrial Engineering on 2026-12-03 (Elsevier, double-anonymised; package `submission_caie/`); **desk-rejected there on 2026-12-08** ("not a significant contribution to the literature of industrial engineering"; `reviews/caie_decision_2026-12-08.md`). After five redesigns failed their go/no-go tests (`ALGORITHM_V2`–`V5`), the surviving theory result became a short note, *Minimax-regret stopping before a barrier crossing with stage-dependent stopping costs* (`orl/regret_stopping.tex`), **submitted to Operations Research Letters on 2026-12-11; frozen while under review**. Submission history table in its STATUS.md. The weight-space
programming idea's primary source is an MIT CSAIL blog post (2026-11-02,
not peer reviewed) — see its `VERIFY_CITATIONS.md` before citing numbers.

### Paper 11 — PICKCAST (papers/pickcast/, STOPPED 2026-12-07 — negative result)

Courier tours that deliver and collect parcels with pickup volumes predicted
from recorded operations (LaDe, Cainiao; Hugging Face, pinned commit).
Contextual weighted-SAA (Bertsimas–Kallus) weights feed a CVaR gate on the
peak of the two-way load; chronological replay on several cities. Target:
**OR Spectrum special issue "Data-Driven Optimization", deadline
2026-12-31** (call in `CFP.md`; practical problem required, real data a
plus, prediction methodology out of scope). Spec, go/no-go tests and
separation from TEMPO/TRANSVRP/informative pickup routing:
`papers/pickcast/PROJECT.md`. Code self-contained in `papers/pickcast/code/`.
**Stopped 2026-12-07:** LaDe numbers pickup and delivery couriers, regions and
AOIs independently, so no recorded tour both delivers and collects; G3 failed.
G2 (contextual pickup forecasts beat SAA in sh, hz) stands. The OR Spectrum slot
goes to *informative pickup routing* (`papers/informative_pickup_routing/`).

### Paper 12 — Informative pickup routing (papers/informative_pickup_routing/, DESK-REJECTED at OR Spectrum 2026-12-18 — open)

*Selecting the first pickup in last-mile parcel collection with standby vehicles.*
Two-stage model: the first visit of each route is fixed, revealed volumes update
the expected saving from help, standbys are assigned by maximum-weight matching.
Methods: price-envelope certification bound, branch-and-bound over visit menus
(NP-complete even with one standby), LP proposal with a sample certificate on
large menus. Evidence on 92 days of LaDe pickups in five cities (0.44% [0.23, 0.65]
of route cost; gains are rare large wins from information that triggers a standby
dispatch). Submitted to the OR Spectrum special issue *Data-Driven Optimization*
on 2026-12-13 (package `submission_orsp/`, commit `b67dbc44`); **desk-rejected on
2026-12-18** (first-visit decision too narrow, standby realism, Goodson / dynamic
information-collection literature missing; `reviews/orsp_decision_2026-12-18.md`); **open**.
Code self-contained in the paper directory; see its STATUS.md.

### Paper 13 — PYXIS (papers/pyxis/, UNDER REVIEW at Naval Research Logistics, submitted 2026-12-24)

*The price of a drone: state-dependent resource pricing for stochastic search.* A few drones that may be lost, a limited number of flights, uncertain
charge, imperfect cameras. Index rule for any fleet size, an explicit state price
with a factor rho_{K,T}, separation of risk-level and price rules, and a table
method tested in simulation on 213 Yosemite incidents. Code self-contained in
`papers/pyxis/code/`; protocol and its changes in `papers/pyxis/PROJECT.md`.
Submitted to Naval Research Logistics on 2026-12-24 (package `submission_nrl/`, commit
`15f0401`); **frozen while under review** (see its STATUS.md).

## Layout

- `svrpspd_wdro/` — the shared engine + all experiment scripts (see its
  README for the module map and reproduction commands). `core/` is
  BATON-era machinery reused everywhere; `ev/` is paper 2. Paper 3
  (`papers/csonet2026/`) does NOT use this engine at all — its code is
  self-contained inside its own directory.
- `papers/baton/` — C&OR manuscript (accepted; tables ONLY via its
  `make_tables.py`, never hand-edit `tables/*`).
- `papers/tempo/` — paper 2 (TEMPO), **under review at Transportation Research
  Interdisciplinary Perspectives, frozen** (submitted 2026-12-14; `tempo_trip.tex`,
  `submission_trip/`); rejected earlier at TRSC, C&OR, TR Part B and TR Part E.
- `papers/csonet2026/` — paper 3, under **major revision** at JOCO
  (revised manuscript + response letter prepared 2026-10-05); edits
  only in service of the editor's/reviewers' requests.
- `papers/wrnf/` — paper 4, **ABANDONED (scooped)**; kept as a
  documented negative result. Do not resume — see its PROJECT.md banner.
- `papers/eclair/` — paper 5 (ECLAIR), **under review at Constraints (SI LLM-Solve), frozen**;
  self-contained (no `svrpspd_wdro/` imports — see its README.md).
- `papers/quasar/` — paper 7 (QUASAR), **under review at Discover Quantum Science, frozen** (technical check resubmitted 2026-12-09);
  quantum code in `svrpspd_wdro/quantum/` (Qiskit).
- `papers/rarecert/` — paper 8 (RARECERT), **under review at Queueing Systems,
  frozen** (submitted 2026-11-22; files in `submission_mcap/`; rejected
  earlier at INFORMS J. Computing and rejected at MCAP — `submission_ijoc/` and `manuscript/`
  are that record).
- `papers/parcel/` — paper 6 (PARCEL), **rejected at AAMAS 2027 (2026-12-22), open**;
  journal extension for JAAMAS in `jaamas/` (see its STATUS.md). Self-contained.
- `papers/transvrp/` — paper 10 (TRANSVRP), **under review at Operations Research Letters,
  frozen** (short theory note in `orl/`, submitted 2026-12-11; the original paper was
  desk-rejected at TR Part C and Computers & Industrial Engineering); see its STATUS.md.
- `papers/pyxis/` — paper 13 (PYXIS), **under review at Naval Research Logistics, frozen** (submitted 2026-12-24); self-contained.
- `papers/pickcast/` — paper 11 (PICKCAST), **stopped 2026-12-07** (negative result kept).
- **Parallel papers, independent review clocks** — always check each
  paper's own `STATUS.md` before touching it; "frozen" is a per-paper
  state, not a repo-wide one, and a paper can move from editable to
  frozen mid-session the moment the author submits it. As of now
  papers 1 (BATON, published; closed), 10 (TRANSVRP, ORL), 3, 7 (QUASAR, Discover Quantum Science), 8
  (RARECERT, Queueing Systems), 9 (SORTIE, EJOR) and 13 (PYXIS, Naval Research Logistics) are closed to edits while
  under review, paper 4 is abandoned, paper 11 (PICKCAST) is stopped, paper 5 (ECLAIR) is **under review at Constraints (SI LLM-Solve), frozen**, paper 2 (TEMPO) is **under review at Transportation Research Interdisciplinary Perspectives (submitted 2026-12-14), frozen**, paper 6 (PARCEL) is **open** (JAAMAS extension), and *informative pickup routing* (desk-rejected at OR Spectrum 2026-12-18) is **open** for the sequential extension (`EXTENSION_PLAN.md`, `SEQ_MODEL.md`).
  Manuscript files are named after the paper (`rarecert.tex`, `quasar.tex`,
  `eclair.tex`, `parcel.tex`), never `main.*`.
- **Adding a new paper:** create `papers/<shortname>/` holding the
  manuscript, a `STATUS.md` (venue, review state, freeze policy), a
  `README.md` with the file manifest and how each table/figure
  regenerates, `references.bib`, and the cover letter. New shared
  machinery goes in a new subpackage of `svrpspd_wdro/` (alongside
  `core/` and `ev/`) with tests in `svrpspd_wdro/tests/` — *unless*
  the paper must demonstrably share nothing with a paper under review
  elsewhere, in which case keep its code self-contained in its own
  directory and record that argument in its README, as paper 3 does.
- Citations: real papers with DOIs; anything unverified goes in the
  paper's `VERIFY_CITATIONS.md`.
- `RESULTS_OTR2.md` — BATON results summary.
- `legacy/` — archived ECHO-era code; do not extend, do not import.

## Working rules

- Python 3.11, no conda needed: `pip install -r requirements.txt`.
- Run tests from `svrpspd_wdro/`: `python -m pytest tests/ -q`
  (~220 tests; keep green).
- Git: `git pull origin main` at the start of a session and before
  pushing. Commit author AND committer: Vinh <dqvinh87@gmail.com>.
  Always commit and push to `origin main` after every change. No pull
  requests unless asked. **Never include any AI/Claude identity in
  commits** — no Co-Authored-By trailers, no "Generated with" lines,
  nothing of the sort anywhere in the repo.
- Long evaluations run in background with logs under
  `svrpspd_wdro/results/*.log`; solved plans are cached in
  `results/plans/*.json` (per-instance, gates merged) so eval reruns
  skip ALNS.
- Watch working-directory drift: run pipeline commands from
  `svrpspd_wdro/` (scripts resolve paths relative to their own location,
  but log/output conventions assume that cwd).
- Gurobi: WLS licence at `/root/gurobi.lic`
  (`export GRB_LICENSE_FILE=/root/gurobi.lic`); HiGHS is the default
  solver so nothing breaks without it.
- City instances are generated from OSM via `make_city_instances.py`;
  distances are real road distances symmetrized for the ALNS moves —
  do NOT feed asymmetric matrices to the 2-opt (it cycles).
- Report times to the user in GMT+7.
