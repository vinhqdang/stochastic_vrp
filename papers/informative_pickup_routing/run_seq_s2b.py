"""Study S2b (SIM_SPEC section 8): the S2 study with a spike volume law calibrated to the LaDe spread.

Everything except the volume law is the S2 runner (run_seq_s2): the same 150 instances (4..7 tasks, 2..4 known areas,
30 per city, numpy default_rng(0), G2 cells), the same costs, area hand-off, policies P2-P5, value quantities, 120 s budget,
checkpoints, day-cluster bootstrap and summary layout.  The volume law is sim_law.spike_* (p = 0.04): every area is a
spike with probability p for every correlation rho, and the spike multiplier K and base multiplier b solve the target
coefficient of variation of X_a / mu_a (4.82 at the LaDe spread, 2.41 at half).  The scenario table is the merged
spike table (2^m rows); the P2 product law is the same table at rho = 0 with its own (non-uniform) probabilities.

Grid (48 settings): CV in {4.82, 2.41} x rho in {0, 0.17, 0.5, 0.9} x driver fee F in {8, 1, 0.25} x capacity quantile
q in {0.5, 0.8}.  The LaDe point (CV 4.82, rho 0.17, F 8, q 0.5) is a grid setting and is marked in the summary.

Column `c` of the checkpoints and of the summary holds the target CV of X_a / mu_a (the spread parameter of this study).

Outputs (manuscript_results/seq/): s2b_instances.csv, s2b_skipped.csv (checkpoints), s2b_summary.md.  The calibration of
the LaDe sample is the one of S2 (s2_calibration.md); the summary repeats its pooled CV and rho as a check.

Usage: python run_seq_s2b.py [--workers 3] [--max-jobs N] [--summary-only]     (from this directory)
"""

from __future__ import annotations

import dataclasses
import itertools
import sys

import run_seq_s2 as S2
import sim_law as L
from run_seq_s2 import mean_training_volumes, solve_job

CVS = (4.82, 2.41)
RHOS = (0.0, 0.17, 0.5, 0.9)
FEES = (8.0, 1.0, 0.25)
QUANTILES = (0.5, 0.8)
SETTINGS = tuple(itertools.product(CVS, RHOS, FEES, QUANTILES))
LADE_POINT = (4.82, 0.17, 8.0, 0.5)
SPIKE_P = L.SPIKE_P


def scenario_spike(inst, cv, rho, q):
    """Spike-law scenario of one instance: (instance with the merged spike table, product-law matrix at rho = 0,
    capacity, product-law weights).  The product law is the independent spike law (same mu, K and b)."""
    mu = mean_training_volumes(inst)
    aois = [None if t.aoi is None else inst.areas.index(t.aoi) for t in inst.tasks]
    weights, X, Q = L.spike_s2b_table_and_capacity(mu, aois, inst.n_area, cv, rho, q, SPIKE_P)
    _, pw, pX = L.spike_merged_table(mu, cv, 0.0, SPIKE_P)
    s2 = dataclasses.replace(inst, prior=X, weights=weights, capacity=float(Q))
    return s2, pX, float(Q), pw


def _solve(job):
    return solve_job(job, scenario_spike)


STUDY = S2.Study(
    prefix="s2b",
    settings=SETTINGS,
    solve=_solve,
    title="# S2b semi-synthetic study: spike volume law at the LaDe spread (SIM_SPEC section 8)",
    intro=(
        "Instances: as S2 (one courier, 4..7 pending tasks, 2..4 known areas; G2 cells, six regions per city, evaluation "
        "days 08-01..10-31, snapshots 08:00 and 10:00); sample {n} (30 per city, seed 0), the same in all 48 settings. "
        "Volume law: spike law of sim_law (p = 0.04; every area is a spike with probability p for every correlation rho; "
        "spread = target coefficient of variation of X_a / mu_a, 4.82 (LaDe) and 2.41), exact scenario table; capacity: "
        "q-quantile of the courier's total route load, rounded up. Costs as G2; driver fee F (km rate unchanged). Each "
        "solve: 120 s budget."),
    table_heading="## Table (all 48 settings)",
    spread_name="CV",
    marked={LADE_POINT: " (LaDe)"},
    calib_line=("LaDe point check (fit on the same sample, see s2_calibration.md): pooled CV of X_a / mu_a = {cv:.4f}, "
                "rho = sqrt(mean pairwise correlation) = {rho:.3f}."),
    per_instance_gap=True,
    calibration_file=False,
)


def main(argv=None):
    return S2.main(argv, study=STUDY)


if __name__ == "__main__":
    # Re-import under the module name so the worker is pickled by its module path, not as __main__.
    import run_seq_s2b as module
    sys.exit(module.main())
