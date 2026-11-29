# Internal simulated C&OR review, round 1 (29 Nov 2026)

Panel: journal fit (AE, Transportation), R1 methodology (simulation),
R2 domain (stochastic VRP), R3 statistics (hierarchical/empirical Bayes),
Devil's Advocate. All seats ran on one model family, each without sight
of the others' reports; role separation is not independent error.

**Decision: Major revision (5/5 seats).** Numbers in Section 5
reproduce from the CSVs (R1 spot-checked 11 claims; one minor: City
fixed-to-known gap minimum is 3.3, not 3.4).

## Consensus issues (ordered by how many seats raised them)

1. **Evaluation is circular** (all 5; DA: CRITICAL, validated). Days and
   history come from the estimators' own family; misspecifications are
   mild; history always in-regime. Fix: history regime shift (e.g. history
   at s=0.1, test at 0.3; stale mean), factor structure not on the zone
   partition (spatially smooth Gaussian-process field), non-gamma pickups,
   day-to-day dependence (AR(1)); real or semi-real demand if obtainable.
2. **Lockstep information model drives the gain** (AE, R2, R3). Fix:
   clock-time asynchronous simulation with reporting latency; show how the
   pooling gain decays with lag.
3. **Baselines** (all; DA: CRITICAL, validated). Missing: rollout /
   re-optimisation (Secomandi; Bertazzi-Secomandi 2018), Bayes decision
   E[Q_a | data] (claimed "within noise" but unreported), Thompson variant,
   per-vehicle and full pooling with history-estimated variances,
   history-calibrated fixed policy, Florio et al.'s own policy or an honest
   statement that "route" is a reimplementation inside the library.
4. **Inference** (R1, R3, DA). 96 unadjusted intervals; "not significantly
   worse" read as equivalence; D = 5 underpowered; gap share has no CI and
   is unstable. Fix: Holm-adjusted or simultaneous intervals, a primary
   contrast, non-inferiority with a stated margin, cost differences (and %
   of fixed cost) as primary, bootstrap CIs for shares, instance win rates.
5. **Theory** (all). l and f never computed; bound probably vacuous;
   benchmark differs from the experiments' known rule; grid rounding adds
   an irreducible term; Prop. 2 "smallest error" is tautological under a
   correct Gaussian prior; slope check biased by dropping non-positive
   points. Fix: compute l, f and the bound numerically from the exact Q_a
   tables, or demote the theorem; exact finite-n MSE comparison instead of
   the crossing heuristic; linear regression with all points.
6. **Novelty and positioning** (AE, R2, DA). State the delta over Florio
   et al. 2023 and BATON in a table; add VRPSD core (Dror-Laporte-Trudeau
   1989, Laporte-Louveaux-Van Hamme 2002, Christiansen-Lysgaard 2007,
   Gauvin et al. 2014), dynamic VRP surveys (Pillac et al. 2013,
   Psaraftis et al. 2016, Ritzinger et al. 2016, Berbeglia et al. 2010),
   VRPSPD (Min 1989, Montane-Galvao 2006, Subramanian et al. 2010),
   early-sales learning (Fisher-Raman 1996, Eppen-Iyer 1997),
   James-Stein / Efron-Morris / Lindley-Smith. All to be verified.
7. **Hyperparameters** (R3). MoM fragile at small D and Z = 2 (negative
   variance truncation switches the rule); c assumed known. Fix: marginal
   likelihood or grid hyperprior; estimate c; report truncation rates.

## Single-seat points worth keeping
- Sufficient statistics (n_z, sum p/pbar) per zone: two numbers per zone to
  communicate; privacy and bandwidth implications (R3).
- Standby vehicle stops reporting after handoff, losing information (R3).
- Pickup-only factor in a VRPSPD needs justification (R2).
- Library built once (seed 1): repeat main contrasts with 3 library seeds (R1).
- Practical size: whole gap 8-11% of daily cost; state ceiling next to
  gains; anchor cost units (DA).

Full seat reports are in the session transcript.
