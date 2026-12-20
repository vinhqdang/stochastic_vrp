"""Study S3 (SIM_SPEC section 10): cost of ignoring cross-area dependence, with a certified bound.

For every (instance, setting) the scenario law P (the instance's table) and its product of marginals Q are solved exactly
(seq_dependence.dependence_values): V_DP, V_Q, V_IND = sum_x P(x) c(pi^Q, x), the total variation TV(P, Q), chi2(P||Q),
osc_D, the bound TV * osc_D, and the two path checks sum_P = V_DP and sum_Q = V_Q.

Laws (--law):
  lade  the S1 sample (run_seq_s1.build_sample: 3..6 tasks, at most 3 known areas, 60 per city, numpy default_rng(0)),
        P = the day-aligned empirical table of the instance's 92 training days (rows merged by value), F = 8, lam = 1
        (the unstretched law, seq_sens.spread_instance(inst, 1.0)), the S1 action set (no area hand-off), capacity as S1.
        One setting.  Q with more than 4,096 rows is skipped (reason 'product').
  s2    the 150 S2 instances (run_seq_s2.build_sample, 30 per city, 4..7 tasks, 2..4 known areas), the three-level law at
        c in {0.25, 0.6, 0.9}, rho in {0, 0.5, 0.9}, F in {8, 1, 0.25}, q = 0.5 (27 settings), area hand-off on.
        Reference for V_DP: s2_instances.csv (q = 0.5 rows).
  s2b   the same 150 instances; the spike law at CV in {4.82, 2.41}, rho in {0, 0.17, 0.5, 0.9}, F in {8, 1, 0.25}, q = 0.5
        (24 settings), area hand-off on.  Reference: s2b_instances.csv (q = 0.5 rows).
In every law Q is the product of the marginals of P; for s2 and s2b it is also compared with the rho = 0 table of the same
law (which is the same law, because every marginal is the same for every rho): q_rho0_diff must be 0 up to rounding.

Budget: 300 s wall-clock per solve.  A solve over budget, over the DP state limit, over the product limit, or with an error is
skipped and recorded with its reason; nothing is silently dropped.  Checkpoints: present (setting, instance) rows are not
recomputed (resumable).  Numeric columns are converted when reading checkpoints (load_csv).

Outputs (manuscript_results/seq/):
  s3_<law>_instances.csv, s3_<law>_skipped.csv (checkpoints), s3_<law>_summary.md
  pilot (--pilot N, laws lade and s2b): s3_<law>_pilot_instances.csv, s3_<law>_pilot_skipped.csv, s3_<law>_pilot_report.md
    The pilot uses the first N // 5 sampled instances of each city at the law's point (lade: its one setting; s2b: the
    LaDe point CV 4.82, rho 0.17, F 8, q 0.5).  It writes timings, skips, checks and projections; no summary.

Usage (from this directory): python run_seq_s3.py --law lade|s2|s2b [--pilot 20] [--workers 3] [--max-jobs N] [--summary-only]
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing
import sys
import time as timer
from collections import defaultdict
from pathlib import Path

import numpy as np

import run_seq_s1 as S1
import run_seq_s2 as S2
import run_seq_s2b as B
import seq_dp as D
import seq_dependence as SD
import seq_sens as SS
from run_seq_g1 import CITIES_ALL, DATA_DIR
from run_seq_s1 import bootstrap_shares, fmt, share_cell

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "manuscript_results" / "seq"
TIME_BUDGET = 300.0
WORKERS = 3
TOL = D.TOL
PILOT_N = 20
LADE_FEE = 8.0
LADE_LAM = 1.0
S2_PER_CITY = 30
LADE_PER_CITY = S1.PER_CITY
LADE_POINT = (4.82, 0.17, 8.0, 0.5)
SPIKE_P = B.SPIKE_P

FULL_INSTANCES = {"lade": 300, "s2": 150, "s2b": 150}
LAW_SETTINGS = {
    "lade": ((None, None, LADE_FEE, None),),
    "s2": tuple(s for s in S2.SETTINGS if s[3] == 0.5),
    "s2b": tuple(s for s in B.SETTINGS if s[3] == 0.5),
}
LAWS = {
    "lade": {"reference": "s1_instances.csv", "area_handoff": False, "settings": LAW_SETTINGS["lade"],
             "title": "S3 (lade): LaDe empirical law, the S1 sample", "spread": "-"},
    "s2": {"reference": "s2_instances.csv", "area_handoff": True, "settings": LAW_SETTINGS["s2"],
           "title": "S3 (s2): three-level law, the S2 grid at q = 0.5", "spread": "c"},
    "s2b": {"reference": "s2b_instances.csv", "area_handoff": True, "settings": LAW_SETTINGS["s2b"],
            "title": "S3 (s2b): spike law, the S2b grid at q = 0.5", "spread": "CV"},
}
FLOAT_COLS = ("c", "rho", "fee", "q", "capacity", "V_DP", "V_Q", "V_IND", "TV", "chi2", "chi2_closed", "osc_D", "bound",
              "sum_P", "sum_Q", "q_rho0_diff", "seconds")
INT_COLS = ("n_tasks", "n_areas", "R", "rows_P", "rows_Q", "m", "states_P", "states_Q")
SOLVED_FIELDS = ("c", "rho", "fee", "q", "city", "region", "day", "hour", "courier", "n_tasks", "n_areas", "R", "rows_P",
                 "rows_Q", "m", "capacity", "V_DP", "V_Q", "V_IND", "TV", "chi2", "chi2_closed", "osc_D", "bound", "sum_P",
                 "sum_Q", "q_rho0_diff", "states_P", "states_Q", "seconds")
SKIP_FIELDS = ("c", "rho", "fee", "q", "city", "region", "day", "hour", "courier", "n_tasks", "n_areas", "reason",
               "seconds")
CHECK_NAMES = ("V_IND >= V_DP", "V_IND - V_DP <= bound", "sum_P = V_DP", "sum_Q = V_Q", "chi2 = closed form",
               "TV <= sqrt(chi2)/2", "Q = rho-0 table")
SCENARIO = {
    "s2": lambda inst, c, rho, q: S2._scenario_s2(inst, c, rho, q),
    "s2b": lambda inst, c, rho, q: B.scenario_spike(inst, c, rho, q),
}


# ----- keys and file helpers ---------------------------------------------------------------------------------------------
def _num(x):
    if x is None or x == "":
        return None
    return float(x)


def _key(c, rho, fee, q, city, region, day, hour, courier):
    return (_num(c), _num(rho), _num(fee), _num(q), city, region, day, str(hour), courier)


def _skey(c, rho, fee, q, inst):
    return _key(c, rho, fee, q, inst.city, inst.region, inst.day_label, inst.hour, inst.courier_id)


def _rkey(r):
    return _key(r["c"], r["rho"], r["fee"], r["q"], r["city"], r["region"], r["day"], r["hour"], r["courier"])


def _opt(x):
    return "" if x is None else repr(float(x))


def read_keys(path):
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as stream:
        return {_rkey(r) for r in csv.DictReader(stream)}


def open_writer(path, fields):
    new = not path.exists() or path.stat().st_size == 0
    stream = path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    if new:
        writer.writeheader()
        stream.flush()
    return stream, writer


NAN_IF_EMPTY = ("chi2_closed", "q_rho0_diff", "seconds")
PARAM_COLS = ("c", "rho", "fee", "q")


def load_csv(path):
    """Checkpoint reader.  Converts every numeric column of this study (the S2 loader converts only its own value
    columns, so a checkpoint with these columns would keep strings there).  Empty parameter cells (lade: c, rho, q) become
    None, empty closed-form / rho-0 cells become nan."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for k in PARAM_COLS:
            if k in r:
                r[k] = _num(r[k])
        for k in FLOAT_COLS:
            if k in r and k not in PARAM_COLS:
                if r[k] == "":
                    r[k] = float("nan") if k in NAN_IF_EMPTY else None
                else:
                    r[k] = float(r[k])
        for k in INT_COLS:
            if k in r and r[k] not in ("", None):
                r[k] = int(float(r[k]))
        if "hour" in r:
            r["hour"] = str(r["hour"])
    return rows


def load_reference(path, law):
    """V_DP of the reference checkpoint keyed like the S3 rows (law lade: S1 with fee 8 and lam 1; s2 / s2b: q = 0.5)."""
    out = {}
    if not path.exists():
        return out
    with path.open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if law == "lade":
                if float(r["lam"]) != LADE_LAM or float(r["fee"]) != LADE_FEE:
                    continue
                key = _key(None, None, r["fee"], None, r["city"], r["region"], r["day"], r["hour"], r["courier"])
            else:
                if float(r["q"]) != 0.5:
                    continue
                key = _rkey(r)
            out[key] = float(r["V_DP"])
    return out


# ----- worker ------------------------------------------------------------------------------------------------------------
def _table_gap(T1, T2):
    d1, d2 = SD._as_dict(T1), SD._as_dict(T2)
    keys = set(d1) | set(d2)
    return max((abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in keys), default=0.0)


def scenario(law, inst, c, rho, q):
    """(instance whose prior / weights are the law's table P, rho-0 table or None).  lade: the S1 spread at lam = 1."""
    if law == "lade":
        return SS.spread_instance(inst, LADE_LAM), None
    s_inst, pX, _, pw = SCENARIO[law](inst, c, rho, q)
    return s_inst, (pX, pw)


def solve_job(job, law):
    """Worker: one (instance, setting) under the time budget.  Returns (status, job, payload)."""
    inst, c, rho, fee, q = job
    cfg = LAWS[law]
    started = timer.perf_counter()
    deadline = started + TIME_BUDGET
    try:
        s_inst, rho0 = scenario(law, inst, c, rho, q)
        out = SD.dependence_values(s_inst, driver_fee=fee, area_handoff=cfg["area_handoff"], deadline=deadline,
                                   max_product_rows=SD.PRODUCT_ROW_LIMIT)
        out["chi2_closed"] = float("nan")
        out["q_rho0_diff"] = float("nan")
        if rho0 is not None:
            rows_P, w_P = SD.merge_rows(s_inst.prior, s_inst.weights)
            rows_Q, w_Q = SD.product_table(rows_P, w_P)
            out["q_rho0_diff"] = _table_gap((rows_Q, w_Q), SD.merge_rows(rho0[0], rho0[1]))
            if law == "s2":
                out["chi2_closed"] = SD.chi2_three_level(rho, out["m"])
            else:
                out["chi2_closed"] = SD.chi2_spike(rho, out["m"], SPIKE_P)
    except SD.ProductTooLarge as exc:
        return "product", job, (timer.perf_counter() - started, str(exc))
    except D.TimeBudgetExceeded:
        return "time", job, timer.perf_counter() - started
    except D.StateLimitExceeded:
        return "states", job, timer.perf_counter() - started
    except Exception as exc:          # recorded as an error skip with its message; never silently dropped
        return "error", job, (timer.perf_counter() - started, f"{type(exc).__name__}: {exc}")
    out["capacity"] = float(s_inst.capacity)
    out["R"] = int(s_inst.prior.shape[0])
    out["seconds"] = timer.perf_counter() - started
    return "ok", job, out


def _solve_lade(job):
    return solve_job(job, "lade")


def _solve_s2(job):
    return solve_job(job, "s2")


def _solve_s2b(job):
    return solve_job(job, "s2b")


SOLVERS = {"lade": _solve_lade, "s2": _solve_s2, "s2b": _solve_s2b}


# ----- checks, reproduction, statistics ------------------------------------------------------------------------------------
def violations_of(rows):
    """Number of solved rows violating each check (tolerance 1e-9); closed-form and rho-0 checks only where defined."""
    out = {name: 0 for name in CHECK_NAMES}
    for r in rows:
        d = float(r["V_IND"]) - float(r["V_DP"])
        out["V_IND >= V_DP"] += d < -TOL
        out["V_IND - V_DP <= bound"] += d > float(r["bound"]) + TOL
        out["sum_P = V_DP"] += abs(float(r["sum_P"]) - float(r["V_DP"])) > TOL
        out["sum_Q = V_Q"] += abs(float(r["sum_Q"]) - float(r["V_Q"])) > TOL
        cf = float(r["chi2_closed"])
        if math.isfinite(cf):
            out["chi2 = closed form"] += abs(float(r["chi2"]) - cf) > TOL
        out["TV <= sqrt(chi2)/2"] += float(r["TV"]) > 0.5 * math.sqrt(max(float(r["chi2"]), 0.0)) + TOL
        qd = float(r["q_rho0_diff"])
        if math.isfinite(qd):
            out["Q = rho-0 table"] += qd > TOL
    return out


def repro_key(law, r):
    if law == "lade":
        return _key(None, None, r["fee"], None, r["city"], r["region"], r["day"], r["hour"], r["courier"])
    return _rkey(r)


def pct_cell(res):
    """Share in percent of sum V_DP with its bootstrap interval, four decimals (the shares are of order 1e-5)."""
    lo, hi, point, _ = res
    if not (math.isfinite(point) and math.isfinite(lo) and math.isfinite(hi)):
        return "n/a"
    return f"{100 * point:.4f} % [{100 * lo:.4f}, {100 * hi:.4f}]"


def setting_stats(rows):
    den = lambda r: r["V_DP"]
    return bootstrap_shares(rows, {
        "ind": (lambda r: r["V_IND"] - r["V_DP"], den),
        "bound": (lambda r: r["bound"], den),
    })


def _setting_rows(rows, setting):
    c, rho, fee, q = setting
    return [r for r in rows if _num(r["c"]) == _num(c) and _num(r["rho"]) == _num(rho)
            and _num(r["fee"]) == _num(fee) and _num(r["q"]) == _num(q)]


def _label(x):
    return "-" if x is None else f"{x:g}"


def write_summary(path, law, solved, skipped, settings, n_instances, per_city, repro, runtime, job_count):
    cfg = LAWS[law]
    sp = cfg["spread"]
    lines = [
        f"# {cfg['title']}: cost of ignoring cross-area dependence (SIM_SPEC section 10)", "",
        f"Instances: {n_instances} (sampled per city: " + ", ".join(f"{k} {v}" for k, v in per_city.items()) + "); "
        f"settings: {len(settings)}; the same instances in every setting; budget 300 s per solve. P = scenario table of the "
        "law (merged by value); Q = product of its marginals; V_IND = sum_x P(x) c(pi^Q, x) is the expected cost of the "
        "policy optimal under independence, evaluated on the true law; bound = TV(P, Q) * osc_D, with osc_D the oscillation "
        "of D(x) = c(pi^Q, x) - c(pi~^P, x) over supp P u supp Q.", "",
        "Shares are pooled over the solved rows of a setting, relative to sum(V_DP). Brackets: day-cluster bootstrap 95 % "
        "intervals (10,000 resamples of calendar dates pooled over cities, seed 0).", "",
        "## Table", "",
        f"| {sp} | rho | F | q | solved | skipped (time / states / product / error) | (V_IND-V_DP)/sum V_DP | "
        "bound/sum V_DP (% , bootstrap 95 %) | mean TV | mean chi2 | mean rows P / Q | share V_IND > V_DP |",
        "|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    results = {}
    for setting in settings:
        c, rho, fee, q = setting
        rows = _setting_rows(solved, setting)
        sk = _setting_rows(skipped, setting)
        n_time = sum(r["reason"] == "time" for r in sk)
        n_st = sum(r["reason"] == "states" for r in sk)
        n_pr = sum(r["reason"] == "product" for r in sk)
        n_err = sum(r["reason"] not in ("time", "states", "product") for r in sk)
        st = setting_stats(rows)
        n = len(rows)
        mean_tv = float(np.mean([r["TV"] for r in rows])) if n else float("nan")
        mean_chi2 = float(np.mean([r["chi2"] for r in rows])) if n else float("nan")
        mean_rows = (f"{np.mean([r['rows_P'] for r in rows]):.1f} / {np.mean([r['rows_Q'] for r in rows]):.1f}"
                     if n else "n/a")
        share_pos = (sum((r["V_IND"] - r["V_DP"]) > TOL for r in rows) / n) if n else float("nan")
        results[setting] = {"stats": st, "solved": n, "time": n_time, "states": n_st, "product": n_pr, "error": n_err}
        lines.append(
            f"| {_label(_num(c))} | {_label(_num(rho))} | {_label(_num(fee))} | {_label(_num(q))} | {n} | "
            f"{n_time} / {n_st} / {n_pr} / {n_err} | {pct_cell(st['ind'])} | {pct_cell(st['bound'])} | "
            f"{fmt(mean_tv, 4)} | {fmt(mean_chi2, 4)} | {mean_rows} | {fmt(share_pos, 3)} |")
    lines += ["", "## Check tables (solved rows violating each check; tolerance 1e-9; any violation is a bug)", "",
              f"| {sp} | rho | F | q | " + " | ".join(CHECK_NAMES) + " |",
              "|---:|---:|---:|---:|" + "---:|" * len(CHECK_NAMES)]
    for setting in settings:
        c, rho, fee, q = setting
        v = violations_of(_setting_rows(solved, setting))
        lines.append(f"| {_label(_num(c))} | {_label(_num(rho))} | {_label(_num(fee))} | {_label(_num(q))} | "
                     + " | ".join(str(v[name]) for name in CHECK_NAMES) + " |")
    lines += ["", "## Reproduction of V_DP against the reference checkpoint", "",
              f"Reference: {cfg['reference']}" + (" (fee 8, lam 1)" if law == "lade" else " (q = 0.5)") + ". "
              f"Matched rows: {repro['matched']}; rows without a reference: {repro['missing']}. "
              f"Max |V_DP - reference|: {fmt(repro['max_abs'], 12)} (must be <= 1e-9).", ""]
    lines += ["## Skips", "", f"| {sp} | rho | F | q | time (> 300 s) | DP state limit | product (Q > 4096 rows) | other errors |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for setting in settings:
        c, rho, fee, q = setting
        rr = results[setting]
        lines.append(f"| {_label(_num(c))} | {_label(_num(rho))} | {_label(_num(fee))} | {_label(_num(q))} | "
                     f"{rr['time']} | {rr['states']} | {rr['product']} | {rr['error']} |")
    lines += ["", "## Runs", "",
              f"Solved rows in total: {len(solved)}; skipped rows: {len(skipped)}; jobs run in this invocation: {job_count}.",
              f"Wall time of this invocation: {fmt(runtime, 0)} s.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return results


def write_pilot_report(path, law, solved, skipped, repro, runtime, workers, full_instances, n_settings):
    secs = np.asarray([float(r["seconds"]) for r in solved], dtype=float) if solved else np.array([])
    mean = float(secs.mean()) if secs.size else float("nan")
    mx = float(secs.max()) if secs.size else float("nan")
    per_job_wall = mean / workers if secs.size else float("nan")
    v = violations_of(solved)
    st = setting_stats(solved) if solved else None
    reasons = defaultdict(int)
    for r in skipped:
        reasons[r["reason"]] += 1
    lines = [
        f"# S3 pilot, law {law} ({'LaDe point: CV 4.82, rho 0.17, F 8, q 0.5' if law == 's2b' else 'S1 sample: F 8, lam 1'})", "",
        f"Jobs: {len(solved) + len(skipped)} (solved {len(solved)}, skipped {len(skipped)}); workers {workers}; "
        f"pilot wall time {fmt(runtime, 1)} s.", "",
        "| quantity | value |", "|---|---:|",
        f"| mean seconds per solved job | {fmt(mean, 2)} |",
        f"| max seconds per solved job | {fmt(mx, 2)} |",
        f"| skipped jobs by reason | " + (", ".join(f"{k} {n}" for k, n in sorted(reasons.items())) or "none") + " |",
        "", "Checks (violating rows; must be 0):", "", "| check | rows violating |", "|---|---:|",
    ]
    for name in CHECK_NAMES:
        lines.append(f"| {name} | {v[name]} |")
    lines += ["", f"Reproduction of V_DP: matched {repro['matched']}, missing {repro['missing']}, max |diff| "
              f"{fmt(repro['max_abs'], 12)} (must be <= 1e-9).", ""]
    if st is not None:
        lines += [f"Pilot shares (percent of sum V_DP, bootstrap 95 %): (V_IND - V_DP) = {pct_cell(st['ind'])}; "
                  f"bound = {pct_cell(st['bound'])}.", ""]
    lines += ["## Projection (mean seconds per job x jobs / workers)", "",
              "| run | jobs | projected wall time |", "|---|---:|---:|"]
    for label, jobs in ((f"{law} full run ({full_instances} instances x {n_settings} settings)",
                         full_instances * n_settings),):
        hours = jobs * per_job_wall / 3600.0 if math.isfinite(per_job_wall) else float("nan")
        lines.append(f"| {label} | {jobs} | {fmt(hours, 2)} h |")
    lines += ["", "The projection uses the pilot's mean; the pilot covers the point setting only, so settings with other rho, F "
              "or CV can take longer. The 300 s budget bounds each solve; the maximum observed is shown above."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----- main ----------------------------------------------------------------------------------------------------------------
def build_sample(law, data_dir, cities):
    if law == "lade":
        return S1.build_sample(data_dir, cities, LADE_PER_CITY)
    return S2.build_sample(data_dir, cities, S2_PER_CITY)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--law", choices=sorted(LAWS), required=True)
    parser.add_argument("--cities", default=",".join(CITIES_ALL))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--pilot", type=int, nargs="?", const=PILOT_N, default=None,
                        help="timing pilot (laws lade and s2b): first N // 5 sampled instances per city, one setting")
    parser.add_argument("--max-jobs", type=int, default=None, help="quick test: at most this many new jobs")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args(argv)
    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    for c in cities:
        if c not in CITIES_ALL:
            parser.error(f"unknown city {c}")
    if args.pilot is not None and args.law == "s2":
        parser.error("the pilot is defined for the lade and s2b laws only")
    law = args.law
    cfg = LAWS[law]
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = cfg["settings"]
    if args.pilot is not None and law == "s2b":
        settings = (LADE_POINT,)
    prefix = f"s3_{law}_pilot" if args.pilot is not None else f"s3_{law}"
    inst_path = out_dir / f"{prefix}_instances.csv"
    skip_path = out_dir / f"{prefix}_skipped.csv"
    t_run = timer.perf_counter()

    chosen, _ = build_sample(law, args.data_dir, cities)
    if args.pilot is not None:
        per = max(1, args.pilot // len(cities))
        chosen = {c: chosen[c][:per] for c in cities}
        print(f"pilot: {per} instances per city, {sum(len(v) for v in chosen.values())} instances, settings {settings}",
              flush=True)
    n_instances = sum(len(chosen[c]) for c in cities)
    per_city = {c: len(chosen[c]) for c in cities}
    job_count = 0
    if not args.summary_only:
        done = read_keys(inst_path) | read_keys(skip_path)
        todo = []
        for (c, rho, fee, q) in settings:
            for city in cities:
                for inst in chosen[city]:
                    if _skey(c, rho, fee, q, inst) not in done:
                        todo.append((inst, c, rho, fee, q))
        if args.max_jobs is not None:
            todo = todo[:args.max_jobs]
        job_count = len(todo)
        print(f"solving {len(todo)} (setting, instance) jobs with {args.workers} workers", flush=True)
        inst_stream, inst_writer = open_writer(inst_path, SOLVED_FIELDS)
        skip_stream, skip_writer = open_writer(skip_path, SKIP_FIELDS)
        counts = defaultdict(int)
        t_jobs = timer.perf_counter()
        solve = SOLVERS[law]
        try:
            ctx = multiprocessing.get_context("fork")
            with ctx.Pool(processes=max(1, args.workers)) as pool:
                for k, (status, job, payload) in enumerate(pool.imap_unordered(solve, todo, chunksize=1), 1):
                    inst, c, rho, fee, q = job
                    base = {"c": _opt(c), "rho": _opt(rho), "fee": _opt(fee), "q": _opt(q),
                            "city": inst.city, "region": inst.region, "day": inst.day_label, "hour": inst.hour,
                            "courier": inst.courier_id, "n_tasks": len(inst.tasks), "n_areas": len(inst.areas)}
                    if status == "ok":
                        out = payload
                        vals = {kk: repr(float(out[kk])) for kk in (
                            "capacity", "V_DP", "V_Q", "V_IND", "TV", "chi2", "chi2_closed", "osc_D", "bound", "sum_P",
                            "sum_Q", "q_rho0_diff")}
                        inst_writer.writerow({**base, **vals, "R": out["R"], "rows_P": out["rows_P"],
                                              "rows_Q": out["rows_Q"], "m": out["m"], "states_P": out["states_P"],
                                              "states_Q": out["states_Q"], "seconds": f"{out['seconds']:.3f}"})
                        inst_stream.flush()
                    elif status == "error":
                        secs, msg = payload
                        print(f"ERROR job {_skey(c, rho, fee, q, inst)}: {msg}", flush=True)
                        skip_writer.writerow({**base, "reason": "error", "seconds": f"{secs:.3f}"})
                        skip_stream.flush()
                    elif status == "product":
                        secs, _msg = payload
                        skip_writer.writerow({**base, "reason": "product", "seconds": f"{secs:.3f}"})
                        skip_stream.flush()
                    else:
                        skip_writer.writerow({**base, "reason": status, "seconds": f"{payload:.3f}"})
                        skip_stream.flush()
                    counts[status] += 1
                    if k % 10 == 0 or k == len(todo):
                        el = timer.perf_counter() - t_jobs
                        rate = el / k
                        print(f"progress {k}/{len(todo)} ok={counts['ok']} time_skip={counts['time']} "
                              f"state_skip={counts['states']} product_skip={counts['product']} err={counts['error']} "
                              f"elapsed={el:.0f}s mean_per_job={rate:.1f}s eta={rate * (len(todo) - k):.0f}s",
                              flush=True)
        finally:
            inst_stream.close()
            skip_stream.close()

    sampled = {_skey(c, rho, fee, q, inst) for (c, rho, fee, q) in settings for city in cities for inst in chosen[city]}
    solved = [r for r in load_csv(inst_path) if _rkey(r) in sampled]
    skipped = [r for r in load_csv(skip_path) if _rkey(r) in sampled]
    reference = load_reference(out_dir / cfg["reference"], law)
    repro = {"matched": 0, "missing": 0, "max_abs": float("nan")}
    diffs = []
    for r in solved:
        ref = reference.get(repro_key(law, r))
        if ref is None:
            repro["missing"] += 1
            continue
        repro["matched"] += 1
        diffs.append(abs(float(r["V_DP"]) - ref))
    if diffs:
        repro["max_abs"] = max(diffs)
    runtime = timer.perf_counter() - t_run
    if args.pilot is None:
        summary_path = out_dir / f"{prefix}_summary.md"
        write_summary(summary_path, law, solved, skipped, settings, n_instances, per_city, repro, runtime, job_count)
        print(f"wrote {summary_path}", flush=True)
    else:
        report_path = out_dir / f"s3_{law}_pilot_report.md"
        write_pilot_report(report_path, law, solved, skipped, repro, runtime, args.workers,
                           FULL_INSTANCES[law], len(cfg["settings"]))
        print(f"wrote {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    # Re-import under the module name so the workers are pickled by their module path, not as __main__.
    import run_seq_s3 as module
    sys.exit(module.main())
