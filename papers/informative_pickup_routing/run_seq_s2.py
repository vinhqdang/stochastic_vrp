"""Semi-synthetic study S2 (SIM_SPEC): when does choosing the visit order for information pay?

Instances: the G2 cell pool (seq_cells.build_cells, six regions per city, evaluation days 08-01..10-31, snapshots 08:00 and
10:00, region-centre depots), restricted to one courier with 4..7 pending tasks and 2..4 known areas
(seq_dp.make_instances with max_areas = 4).  Per city a seeded sample (numpy default_rng(0) over sorted indices) of
`--per-city` instances (50 by default); the same instances in every setting.  Base area mean mu_a: the LaDe training mean of
X_a for the instance (mean of its 92-day prior columns).

Settings (54): spread c in {0.25, 0.6, 0.9} x correlation rho in {0, 0.5, 0.9} x driver fee F in {8, 1, 0.25} x capacity
quantile q in {0.5, 0.8}.  For each (instance, setting): the scenario table of sim_law.merged_table(mu, c, rho) (level
vectors, exact probabilities; the (D, l) rows are merged, see sim_law), capacity Q = ceil of the q-quantile of the total
route load under that table, and the values
    V_PI, V_DP, V_FIX, V_OL, V_FV (seq_dp.solve_instance with area_handoff = True; V_FV is the submitted first-visit model
    and does not use the hand-off),
    P2, P3, P4, P5 (seq_policies.policy_values; P2's base uses the product of the prior marginals, i.e. the uniform law
    over all 3^m level vectors at rho = 0 with the same mu and c).
Each (instance, setting) solve has a 120 s wall-clock budget covering all quantities; a solve over budget, or over the DP
state limit, is skipped and recorded.

Outputs (manuscript_results/seq/):
  s2_instances.csv  one row per solved (setting, instance); checkpoint: present rows are not recomputed
  s2_skipped.csv    skipped (setting, instance) pairs with the reason; checkpoint
  s2_calibration.md LaDe calibration point: c from the pooled coefficient of variation of X_a / mu_a, rho from the mean
                    pairwise Pearson correlation of X_a across areas within each instance (92 training days)
  s2_summary.md     the 54-row table, primary and secondary contrasts, ordering violations, skips
  s2_run.log        progress (written by the shell command that starts this script)

Decisions and interpretations (fixed before the full run; SIM_SPEC was otherwise read literally):
  * Sample size.  The pilot (--pilot 20: the first 4 sampled instances of each city, all 54 settings, 1,080 jobs, 3
    workers) took 3,743 s wall, i.e. 3.5 s per job.  At 50 per city that projects to 13,500 jobs, about 13 h, above the
    8 h limit of SIM_SPEC section 7, so the full run uses 30 per city (8,100 jobs, about 8 h projected).  Pilot rows are
    checkpoint rows of the same model and are reused by key.  The pilot's contrasts were not computed.
  * Instance pool.  seq_dp.make_instances takes max_areas (default 3, the G2 value); S2 uses 4.
  * Scenario table.  The (D, l) rows of sim_law.full_table are merged into level vectors (sim_law.merged_table); D enters no
    volume, cost or belief, so values are unchanged.  Zero-probability rows (rho = 1) are dropped.
  * Capacity.  Q = ceil of the smallest support value x with P(total load <= x) >= q (discrete lower quantile).
  * Calibration.  The model's CV of X_a is c sqrt(2/3); c = CV_pooled sqrt(3/2), CV_pooled = sd/mean of X_a / mu_a pooled
    over instance areas and training days.  The model's Pearson correlation of X_a and X_b is rho^2; rho = sqrt(mean
    pairwise correlation within instances).  The grid's rho values therefore correspond to correlations 0, 0.25, 0.81.
  * V_FV is the submitted first-visit model and is computed without the hand-off; V_PI, V_DP, V_FIX, V_OL use it.
  * Policies: see seq_policies.py for P2 (product-law base, no observation used), P3, P4 and P5.

Modes: default = full run.  --pilot N = timing pilot on a fixed set (the first N//len(cities) sampled instances of each
city, all 54 settings); the pilot writes the same checkpoint files and prints timings only.  --summary-only rebuilds the
summary and calibration from the checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import itertools
import math
import multiprocessing
import time as timer
from collections import defaultdict
from pathlib import Path

import numpy as np

import seq_cells as S
import seq_dp as D
import seq_policies as P
import sim_law as L
from run_seq_g1 import CITIES_ALL, DATA_DIR
from run_seq_g2 import REGIONS_PER_CITY, region_centres, sample
from run_seq_s1 import bootstrap_shares, fmt, share_cell

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "manuscript_results" / "seq"
SPREADS = (0.25, 0.6, 0.9)
RHOS = (0.0, 0.5, 0.9)
FEES = (8.0, 1.0, 0.25)
QUANTILES = (0.5, 0.8)
TASKS = (4, 7)
AREAS = (2, 4)
PER_CITY = 30           # full run; 50 was projected above the 8 h limit by the pilot (see the module docstring)
SAMPLE_SEED = 0
TIME_BUDGET = 120.0
WORKERS = 3
BOOT_SEED = 0
TOL = D.TOL
SOLVED_FIELDS = ("c", "rho", "fee", "q", "city", "region", "day", "hour", "courier", "n_tasks", "n_areas", "R",
                 "capacity", "V_PI", "V_DP", "V_FIX", "V_OL", "V_FV", "P2", "P3", "P4", "P5", "states", "seconds")
SKIP_FIELDS = ("c", "rho", "fee", "q", "city", "region", "day", "hour", "courier", "n_tasks", "n_areas", "reason",
               "seconds")
VALUE_KEYS = ("capacity", "V_PI", "V_DP", "V_FIX", "V_OL", "V_FV", "P2", "P3", "P4", "P5", "seconds")
SETTINGS = tuple(itertools.product(SPREADS, RHOS, FEES, QUANTILES))
CHECKS = (
    ("V_PI <= V_DP", "V_PI", "V_DP"),
    ("V_DP <= V_FIX", "V_DP", "V_FIX"),
    ("V_DP <= V_OL", "V_DP", "V_OL"),
    ("V_FIX <= V_OL", "V_FIX", "V_OL"),
    ("V_DP <= V_FV", "V_DP", "V_FV"),
    ("V_FIX <= V_FV", "V_FIX", "V_FV"),
    ("V_DP <= P2", "V_DP", "P2"),
    ("V_DP <= P3", "V_DP", "P3"),
    ("V_DP <= P4", "V_DP", "P4"),
    ("V_DP <= P5", "V_DP", "P5"),
    ("V_FIX <= P3", "V_FIX", "P3"),
)


def _key(c, rho, fee, q, city, region, day, hour, courier):
    return (float(c), float(rho), float(fee), float(q), city, region, day, str(hour), courier)


def _ikey(inst):
    return (inst.city, inst.region, inst.day_label, str(inst.hour), inst.courier_id)


def _skey(c, rho, fee, q, inst):
    return _key(c, rho, fee, q, inst.city, inst.region, inst.day_label, inst.hour, inst.courier_id)


def read_keys(path):
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as stream:
        return {_key(r["c"], r["rho"], r["fee"], r["q"], r["city"], r["region"], r["day"], r["hour"], r["courier"])
                for r in csv.DictReader(stream)}


def open_writer(path, fields):
    new = not path.exists() or path.stat().st_size == 0
    stream = path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    if new:
        writer.writeheader()
        stream.flush()
    return stream, writer


def mean_training_volumes(inst):
    """mu_a: LaDe training mean of X_a for each known area of the instance (column means of the 92-day prior)."""
    return np.asarray(inst.prior, dtype=float).mean(axis=0)


def scenario(inst, c, rho, q):
    """Instance with the S2 scenario table, its capacity, and the product-law matrix for the policies."""
    mu = mean_training_volumes(inst)
    aois = [None if t.aoi is None else inst.areas.index(t.aoi) for t in inst.tasks]
    weights, X, Q = L.s2_table_and_capacity(mu, aois, inst.n_area, c, rho, q)
    prod = L.merged_table(mu, c, 0.0)[2]
    s2 = dataclasses.replace(inst, prior=X, weights=weights, capacity=float(Q))
    return s2, prod, float(Q)


def _scenario_s2(inst, c, rho, q):
    """Three-level law (S2): scenario plus the product-law matrix; the product law is uniform, so no weights."""
    s2, prod, Q = scenario(inst, c, rho, q)
    return s2, prod, Q, None


def solve_job(job, scenario_fn):
    """Worker: all quantities for one (instance, setting) under the time budget.  scenario_fn(inst, c, rho, q) returns
    (instance with its scenario table, product-law matrix, capacity, product-law weights or None)."""
    inst, c, rho, fee, q = job
    started = timer.perf_counter()
    deadline = started + TIME_BUDGET
    try:
        s2, prod, Q, prod_w = scenario_fn(inst, c, rho, q)
        out = D.solve_instance(s2, deadline=deadline, driver_fee=fee, open_loop=True, area_handoff=True)
        pol = P.policy_values(s2, prod, driver_fee=fee, deadline=deadline, product_weights=prod_w)
    except D.TimeBudgetExceeded:
        return "time", job, timer.perf_counter() - started
    except D.StateLimitExceeded:
        return "states", job, timer.perf_counter() - started
    except Exception as exc:          # recorded as an error skip with its message; never silently dropped
        return "error", job, (timer.perf_counter() - started, f"{type(exc).__name__}: {exc}")
    out.update(pol)
    out["capacity"] = Q
    out["R"] = int(s2.prior.shape[0])
    return "ok", job, out


def _solve(job):
    return solve_job(job, _scenario_s2)


def build_sample(data_dir, cities, per_city):
    chosen, eligible = {}, {}
    for city in cities:
        csv_path = data_dir / f"pickup_{city}.csv"
        cells = S.build_cells(city, csv_path, limit_regions=REGIONS_PER_CITY)
        centres = region_centres(csv_path, city)
        insts = [inst for cell in cells for inst in D.make_instances(cell, centres, max_areas=AREAS[1])
                 if TASKS[0] <= len(inst.tasks) <= TASKS[1] and AREAS[0] <= len(inst.areas) <= AREAS[1]]
        eligible[city] = len(insts)
        chosen[city] = sample(insts, cap=per_city, seed=SAMPLE_SEED)
        print(f"[{city}] cells={len(cells)} eligible_4_7_tasks_2_4_areas={len(insts)} sampled={len(chosen[city])}",
              flush=True)
    return chosen, eligible


def calibration(chosen):
    """LaDe calibration point over the sampled instances (training days, 92 per area)."""
    norm = []                      # X_a / mu_a over all instance areas with mu_a > 0
    corrs = []                     # pairwise Pearson correlations within instances
    n_pairs, n_const = 0, 0
    n_inst = 0
    for city in chosen:
        for inst in chosen[city]:
            X = np.asarray(inst.prior, dtype=float)
            mu = X.mean(axis=0)
            n_inst += 1
            keep = [a for a in range(X.shape[1]) if mu[a] > 0]
            for a in keep:
                norm.append(X[:, a] / mu[a])
            cols = []
            for a in keep:
                if X[:, a].std() > 0:
                    cols.append(a)
                else:
                    n_const += 1
            for i, a in enumerate(cols):
                for b in cols[i + 1:]:
                    corrs.append(float(np.corrcoef(X[:, a], X[:, b])[0, 1]))
    norm = np.concatenate(norm) if norm else np.array([1.0])
    cv = float(norm.std(ddof=0) / norm.mean())
    c_fit = cv * math.sqrt(3.0 / 2.0)     # the model's CV of X_a is c * sqrt(2/3)
    r_bar = float(np.mean(corrs)) if corrs else float("nan")
    rho_fit = math.sqrt(max(r_bar, 0.0)) if corrs else float("nan")   # the model's pairwise correlation is rho^2
    return {"instances": n_inst, "areas_pooled": int(norm.size // 92), "cv": cv, "c": c_fit,
            "pairs": len(corrs), "constant_series": n_const, "r_bar": r_bar, "rho": min(rho_fit, 1.0),
            "rho_fit_negative": bool(corrs and r_bar < 0)}


def write_calibration(path, calib):
    lines = [
        "# LaDe calibration point for S2 (SIM_SPEC section 4)", "",
        "Sample: the S2 instances (4..7 tasks, 2..4 known areas, seed 0, as in s2_instances.csv); training days 05-01..07-31"
        " (92 days) for every area.  Normalised series X_a / mu_a pooled over areas and days.", "",
        "| Quantity | Value |", "|---|---:|",
        f"| Instances | {calib['instances']} |",
        f"| Area series pooled (mu_a > 0) | {calib['areas_pooled']} |",
        f"| Pooled coefficient of variation of X_a / mu_a | {fmt(calib['cv'], 4)} |",
        f"| Spread c = CV * sqrt(3/2) (model CV = c sqrt(2/3)) | **{fmt(calib['c'], 3)}** |",
        f"| Pairwise correlation pairs (within instance, non-constant series) | {calib['pairs']} |",
        f"| Constant series (excluded from correlations) | {calib['constant_series']} |",
        f"| Mean pairwise Pearson correlation of X_a | {fmt(calib['r_bar'], 4)} |",
        f"| Correlation rho = sqrt(mean correlation) (model correlation is rho^2) | **{fmt(calib['rho'], 3)}** |",
        "", "Fee F = 8 and quantile q = 0.5 are the LaDe point of the grid (SIM_SPEC section 4).", "",
    ]
    if calib["rho_fit_negative"]:
        lines.append("The mean pairwise correlation is negative; the model cannot match it (rho = 0 is the closest value).")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def violations_of(rows):
    out = {}
    for name, lo, hi in CHECKS:
        out[name] = sum(r[lo] > r[hi] + TOL for r in rows)
    return out


SUMMARY_SHARE_NOTE = (
    "Shares are of sum(V_DP) over the solved (instance, setting) rows of each setting. Brackets: day-cluster bootstrap "
    "95 % intervals (10,000 resamples of LaDe calendar dates pooled over cities, seed 0). Positive P2-P5 means the "
    "rollout with the posterior base (ours) is better.")


def write_summary(path, solved, skipped, settings, n_instances, calib, runtime, job_count, study=None):
    """Summary of a study.  study None: the S2 layout (SIM_SPEC section 6); a Study overrides the title, the intro, the
    table heading, the spread column name, marked rows and the calibration line, and adds the per-instance gap table."""
    st_ = study if study is not None else S2_STUDY
    cols = ["c", "rho", "F", "q", "solved", "skipped"]
    lines = [
        st_.title, "",
        st_.intro.format(n=n_instances), "",
        SUMMARY_SHARE_NOTE, "",
        st_.table_heading, "",
        f"| {st_.spread_name} | rho | F | q | solved | skipped | V_OL-V_DP | V_FIX-V_DP | V_DP-V_PI | P2-V_DP | P3-V_DP | P4-V_DP | "
        "P5-V_DP | V_FV-V_DP | **P2-P5** | P3-P5 | P4-P5 | V_FV-P5 |",
        "|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    results = {}
    contrast_rows = []
    for (c, rho, fee, q) in settings:
        rows = [r for r in solved if (r["c"], r["rho"], r["fee"], r["q"]) == (c, rho, fee, q)]
        sk = [r for r in skipped if (r["c"], r["rho"], r["fee"], r["q"]) == (c, rho, fee, q)]
        n_time = sum(r["reason"] == "time" for r in sk)
        n_states = sum(r["reason"] == "states" for r in sk)
        n_err = sum(r["reason"] not in ("time", "states") for r in sk)
        den = lambda r: r["V_DP"]
        stats = bootstrap_shares(rows, {
            "ol": (lambda r: r["V_OL"] - r["V_DP"], den),
            "fix": (lambda r: r["V_FIX"] - r["V_DP"], den),
            "pi": (lambda r: r["V_DP"] - r["V_PI"], den),
            "p2": (lambda r: r["P2"] - r["V_DP"], den),
            "p3": (lambda r: r["P3"] - r["V_DP"], den),
            "p4": (lambda r: r["P4"] - r["V_DP"], den),
            "p5": (lambda r: r["P5"] - r["V_DP"], den),
            "fv": (lambda r: r["V_FV"] - r["V_DP"], den),
            "p25": (lambda r: r["P2"] - r["P5"], den),
            "p35": (lambda r: r["P3"] - r["P5"], den),
            "p45": (lambda r: r["P4"] - r["P5"], den),
            "fv5": (lambda r: r["V_FV"] - r["P5"], den),
        })
        results[(c, rho, fee, q)] = {"stats": stats, "solved": len(rows), "skipped": len(sk), "n_time": n_time,
                                     "n_states": n_states, "n_err": n_err}
        st = stats
        mark = st_.marked.get((c, rho, fee, q), "")
        c_cell = f"{c:g}{mark}"
        lines.append(
            f"| {c_cell} | {rho:g} | {fee:g} | {q:g} | {len(rows)} | {len(sk)} | {share_cell(st['ol'])} | "
            f"{share_cell(st['fix'])} | {share_cell(st['pi'])} | {share_cell(st['p2'])} | {share_cell(st['p3'])} | "
            f"{share_cell(st['p4'])} | {share_cell(st['p5'])} | {share_cell(st['fv'])} | **{share_cell(st['p25'])}** | "
            f"{share_cell(st['p35'])} | {share_cell(st['p45'])} | {share_cell(st['fv5'])} |")
        lo, hi = st["p25"][0], st["p25"][1]
        if st["p25"][2] > 0.01 and lo > 0:
            contrast_rows.append((c, rho, fee, q, st["p25"][2], lo, hi))
    if st_.marked:
        lines += ["", "Marked row: " + "; ".join(f"{k[0]:g} / rho {k[1]:g} / F {k[2]:g} / q {k[3]:g}: {v.strip()}"
                                              for k, v in st_.marked.items()) + "."]
    lines += ["", "## Settings where P2 - P5 exceeds 1 % of sum(V_DP) with the bootstrap interval above zero", ""]
    if contrast_rows:
        for c, rho, fee, q, p, lo, hi in contrast_rows:
            lines.append(f"- c={c:g}, rho={rho:g}, F={fee:g}, q={q:g}: {fmt(p, 4)} [{fmt(lo, 4)}, {fmt(hi, 4)}]")
    else:
        lines.append("None.")
    if st_.per_instance_gap:
        lines += ["", "## Share of instances with V_DP - V_PI > 1 % of that instance's V_DP", "",
                  f"| {st_.spread_name} | rho | F | q | solved | share |", "|---:|---:|---:|---:|---:|---:|"]
        for (c, rho, fee, q) in settings:
            rows = [r for r in solved if (r["c"], r["rho"], r["fee"], r["q"]) == (c, rho, fee, q)]
            n = len(rows)
            hits = sum((r["V_DP"] - r["V_PI"]) > 0.01 * r["V_DP"] for r in rows)
            share = hits / n if n else float("nan")
            lines.append(f"| {c:g}{st_.marked.get((c, rho, fee, q), '')} | {rho:g} | {fee:g} | {q:g} | {n} | "
                         f"{fmt(share, 3)} ({hits}) |")
    lines += ["", "## Ordering checks (solved rows violating each check; tolerance 1e-9)", "",
              f"| {st_.spread_name} | rho | F | q | " + " | ".join(n for n, _, _ in CHECKS) + " |",
              "|---:|---:|---:|---:|" + "---:|" * len(CHECKS)]
    for (c, rho, fee, q) in settings:
        rows = [r for r in solved if (r["c"], r["rho"], r["fee"], r["q"]) == (c, rho, fee, q)]
        v = violations_of(rows)
        lines.append(f"| {c:g} | {rho:g} | {fee:g} | {q:g} | " + " | ".join(str(v[n]) for n, _, _ in CHECKS) + " |")
    lines += ["", "## Skips per setting", "",
              f"| {st_.spread_name} | rho | F | q | time (> 120 s) | DP state limit | other errors |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for (c, rho, fee, q) in settings:
        rr = results[(c, rho, fee, q)]
        lines.append(f"| {c:g} | {rho:g} | {fee:g} | {q:g} | {rr['n_time']} | {rr['n_states']} | {rr['n_err']} |")
    if st_.calib_line:
        calib_text = st_.calib_line.format(**calib)
    else:
        calib_text = f"LaDe calibration point: c = {fmt(calib['c'], 3)}, rho = {fmt(calib['rho'], 3)} (see s2_calibration.md)."
    lines += ["", "## Runs and calibration", "",
              "Sampled instances per city: " + ", ".join(f"{k} {v}" for k, v in calib.get("per_city", {}).items()) + ".",
              f"Solved rows in total: {len(solved)}; skipped rows: {len(skipped)}; jobs run in this invocation: {job_count}.",
              f"Wall time of this invocation: {fmt(runtime, 0)} s.",
              calib_text, ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return results


def load_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for k in ("c", "rho", "fee", "q"):
            r[k] = float(r[k])
        for k in VALUE_KEYS:
            if k in r and r[k] != "":
                r[k] = float(r[k])
        if "R" in r:
            r["R"] = int(r["R"])
    return rows


@dataclasses.dataclass(frozen=True)
class Study:
    """Configuration of one grid study on the shared runner.

    prefix: output file prefix (s2 -> s2_instances.csv, s2_skipped.csv, s2_summary.md); settings: the grid; solve: the
    picklable worker (job -> (status, job, payload)); title, intro (format field n = sampled instances per city total),
    table_heading, spread_name (column name of the spread parameter, c = its value); marked: setting -> label for the
    marked row(s); calib_line (format fields of the calibration dict; empty: the S2 line); per_instance_gap: add the
    per-instance gap table; calibration_file: write s2_calibration.md.
    """
    prefix: str
    settings: tuple
    solve: object
    title: str = "# S2 semi-synthetic study: when does choosing the visit order for information pay? (SIM_SPEC)"
    intro: str = (
        "Instances: one courier, 4..7 pending tasks, 2..4 known areas (G2 cells, six regions per city, evaluation days "
        "08-01..10-31, snapshots 08:00 and 10:00); sample {n} (per city cap, seed 0), the same in all 54 "
        "settings. Volume law: sim_law (spread c, correlation rho, exact scenario table), capacity: q-quantile of the "
        "courier's total route load, rounded up. Costs as G2; driver fee F (km rate unchanged). Each solve: 120 s budget.")
    table_heading: str = "## Table (all 54 settings)"
    spread_name: str = "c"
    marked: dict = dataclasses.field(default_factory=dict)
    calib_line: str = ""
    per_instance_gap: bool = False
    calibration_file: bool = True


S2_STUDY = Study(prefix="s2", settings=SETTINGS, solve=_solve)


def main(argv=None, study=None):
    study = study if study is not None else S2_STUDY
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cities", default=",".join(CITIES_ALL))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--per-city", type=int, default=PER_CITY)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--pilot", type=int, default=None,
                        help="timing pilot: first N instances in total (N // number of cities per city), all settings")
    parser.add_argument("--max-jobs", type=int, default=None, help="quick test: at most this many new jobs")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args(argv)
    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    for c in cities:
        if c not in CITIES_ALL:
            parser.error(f"unknown city {c}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    inst_path = args.out_dir / f"{study.prefix}_instances.csv"
    skip_path = args.out_dir / f"{study.prefix}_skipped.csv"
    t_run = timer.perf_counter()

    chosen, eligible = build_sample(args.data_dir, cities, args.per_city)
    if args.pilot is not None:
        per = max(1, args.pilot // len(cities))
        chosen = {c: chosen[c][:per] for c in cities}
        print(f"pilot: {per} instances per city, {sum(len(v) for v in chosen.values())} instances, "
              f"{len(SETTINGS)} settings", flush=True)
    n_instances = sum(len(chosen[c]) for c in cities)
    per_city_counts = {c: len(chosen[c]) for c in cities}
    job_count = 0
    if not args.summary_only:
        done = read_keys(inst_path) | read_keys(skip_path)
        todo = []
        for (c, rho, fee, q) in study.settings:
            for city in cities:
                for inst in chosen[city]:
                    if _skey(c, rho, fee, q, inst) not in done:
                        todo.append(((inst, c, rho, fee, q)))
        if args.max_jobs is not None:
            todo = todo[:args.max_jobs]
        job_count = len(todo)
        print(f"solving {len(todo)} (setting, instance) jobs with {args.workers} workers", flush=True)
        inst_stream, inst_writer = open_writer(inst_path, SOLVED_FIELDS)
        skip_stream, skip_writer = open_writer(skip_path, SKIP_FIELDS)
        counts = defaultdict(int)
        t_jobs = timer.perf_counter()
        try:
            ctx = multiprocessing.get_context("fork")
            with ctx.Pool(processes=max(1, args.workers)) as pool:
                for k, (status, job, payload) in enumerate(pool.imap_unordered(study.solve, todo, chunksize=1), 1):
                    inst, c, rho, fee, q = job
                    base = {"c": repr(float(c)), "rho": repr(float(rho)), "fee": repr(float(fee)),
                            "q": repr(float(q)), "city": inst.city, "region": inst.region, "day": inst.day_label,
                            "hour": inst.hour, "courier": inst.courier_id, "n_tasks": len(inst.tasks),
                            "n_areas": len(inst.areas)}
                    if status == "ok":
                        out = payload
                        inst_writer.writerow({**base, "R": out["R"], "capacity": repr(out["capacity"]),
                                              **{kk: repr(out[kk]) for kk in
                                                 ("V_PI", "V_DP", "V_FIX", "V_OL", "V_FV", "P2", "P3", "P4", "P5")},
                                              "states": out["states"], "seconds": f"{out['seconds']:.3f}"})
                        inst_stream.flush()
                    elif status == "error":
                        secs, msg = payload
                        print(f"ERROR job {_skey(c, rho, fee, q, inst)}: {msg}", flush=True)
                        skip_writer.writerow({**base, "reason": "error", "seconds": f"{secs:.3f}"})
                        skip_stream.flush()
                    else:
                        skip_writer.writerow({**base, "reason": status, "seconds": f"{payload:.3f}"})
                        skip_stream.flush()
                    counts[status] += 1
                    if k % 10 == 0 or k == len(todo):
                        el = timer.perf_counter() - t_jobs
                        rate = el / k
                        print(f"progress {k}/{len(todo)} ok={counts['ok']} time_skip={counts['time']} "
                              f"state_skip={counts['states']} err={counts['error']} elapsed={el:.0f}s "
                              f"mean_per_job={rate:.1f}s eta={rate * (len(todo) - k):.0f}s", flush=True)
        finally:
            inst_stream.close()
            skip_stream.close()

    sampled = {_skey(c, rho, fee, q, inst) for (c, rho, fee, q) in study.settings for city in cities
               for inst in chosen[city]}
    solved = [r for r in load_csv(inst_path) if _key(r["c"], r["rho"], r["fee"], r["q"], r["city"], r["region"],
                                                     r["day"], r["hour"], r["courier"]) in sampled]
    skipped = [r for r in load_csv(skip_path) if _key(r["c"], r["rho"], r["fee"], r["q"], r["city"], r["region"],
                                                      r["day"], r["hour"], r["courier"]) in sampled]
    calib = calibration(chosen)
    calib["per_city"] = per_city_counts
    if args.pilot is None:
        if study.calibration_file:
            write_calibration(args.out_dir / "s2_calibration.md", calib)
        summary_path = args.out_dir / f"{study.prefix}_summary.md"
        write_summary(summary_path, solved, skipped, study.settings, n_instances, calib,
                      timer.perf_counter() - t_run, job_count, study=study)
        print(f"wrote {summary_path}", flush=True)
    else:
        print(f"pilot done: solved={len(solved)} skipped={len(skipped)} (no contrasts computed)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
