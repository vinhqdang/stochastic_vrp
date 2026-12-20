"""Study S4 (SIM_SPEC section 11, amended by 11.1): information-relaxation certificates of the order-adaptivity gap.

Each tour is certified by seq_ir.certify: the best fixed order o (local search from the EDD and nearest-neighbour orders,
fixed-order value U_o), the two relaxation bounds LB_R(W_o) (realised cost) and LB_E(W_o) (expected cost), their values
at W = 0 (LB_R(0) = V_PI, LB_E(0)), LB = max(LB_R, LB_E) and cert = U_o - LB.  No exact DP is solved here.

Parts:
  validation  the S1 sample exactly as run_seq_s1.build_sample builds it (5 cities x 60 tours, 3..6 tasks, seed 0),
              spread lam = 1 (as S1's lam = 1 rows), F = 8.  The exact values V_DP, V_FIX, V_PI are joined from
              s1_instances.csv (fee 8, lam 1) at summary time; the join must cover every solved tour.
  long        LaDe couriers with 8..10 pending tasks and at most 3 known areas, cells built as G2 (same cities, regions,
              days, snapshot hours, capacity rule, volumes, training-day prior); 20 per city sampled with seed 0 (all if
              fewer); F = 8; no area hand-off.

Budget: 900 s wall-clock per tour; state limit seq_dp.STATE_LIMIT per inner recursion; a tour over budget, over the
state limit or with an error is skipped and recorded with its reason (time / states / error).  seq_ir.local_search_order
has its own budget (3000 order evaluations or 120 s, shared by both starts).

Outputs (manuscript_results/seq/):
  s4_<part>_instances.csv, s4_<part>_skipped.csv, s4_<part>_summary.md          (full run)
  s4_<part>_pilot_instances.csv, s4_<part>_pilot_skipped.csv, s4_<part>_pilot_summary.md   (--pilot N)
Checkpointing: tours already present in the instances or skipped file are not recomputed (resumable).

Usage (from this directory): python run_seq_s4.py --part validation|long [--pilot N] [--workers 3] [--max-jobs N]
                             [--summary-only]
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing
import statistics
import sys
import time as timer
from collections import defaultdict
from pathlib import Path

import numpy as np

import run_seq_s1 as S1
import seq_cells as S
import seq_dp as D
import seq_ir as I
import seq_sens as SS
from run_seq_g1 import CITIES_ALL, DATA_DIR
from run_seq_g2 import REGIONS_PER_CITY, region_centres, sample
from run_seq_s1 import bootstrap_shares, fmt

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "manuscript_results" / "seq"
PARTS = ("validation", "long")
FEE = 8.0
LAM = 1.0
TIME_BUDGET = 900.0
WORKERS = 3
PER_CITY = {"validation": 60, "long": 20}
TASK_RANGE = {"validation": (3, 6), "long": (8, 10)}
MAX_AREAS = 3
SAMPLE_SEED = 0
TOL = D.TOL
REF_NAME = "s1_instances.csv"
INST_FIELDS = ("fee", "lam", "city", "region", "day", "hour", "courier", "n_tasks", "n_areas", "R", "U_EDD", "U_o",
               "LB_R", "LB_E", "LB_R0", "LB_E0", "LB", "cert", "E_gt_R", "viol_lb_u", "evals", "order", "seconds")
SKIP_FIELDS = ("fee", "lam", "city", "region", "day", "hour", "courier", "n_tasks", "n_areas", "reason", "seconds")
VALUE_KEYS = ("fee", "lam", "U_EDD", "U_o", "LB_R", "LB_E", "LB_R0", "LB_E0", "LB", "cert", "seconds")
INT_KEYS = ("n_tasks", "n_areas", "R", "E_gt_R", "viol_lb_u", "evals")


# ----- instances --------------------------------------------------------------------------------------------------
def make_instances_range(cell, centres, lo, hi, max_areas=MAX_AREAS):
    """seq_dp.make_instances with the task-count bounds as arguments (the module's own constants are not changed)."""
    for courier in cell.couriers:
        n = len(courier.tasks)
        if not (lo <= n <= hi):
            continue
        known = sorted({t.aoi for t in courier.tasks if t.aoi is not None})
        if len(known) > max_areas:
            continue
        col = np.asarray([cell.areas.index(a) for a in known], dtype=int)
        prior = np.ascontiguousarray(cell.prior[:, col]) if len(col) else np.zeros((cell.prior.shape[0], 0))
        yield D.Instance(city=cell.city, region=cell.region, day_label=cell.day_label, hour=cell.hour,
                         courier_id=courier.id, planning=float(cell.planning), position=tuple(courier.position),
                         depot=tuple(centres[cell.region]), capacity=float(courier.capacity), tasks=list(courier.tasks),
                         areas=known, n_area=[int(cell.n_area[a]) for a in known], prior=prior)


def build_long_sample(data_dir, cities, per_city, n_range=None):
    """Long-tour instances per city as G2 builds them (8..10 tasks, at most 3 known areas), sampled with seed 0.

    n_range=(lo, hi) overrides the task range (SIM_SPEC section 11.2)."""
    lo, hi = n_range if n_range is not None else TASK_RANGE["long"]
    chosen, eligible = {}, {}
    for city in cities:
        csv_path = data_dir / f"pickup_{city}.csv"
        cells = S.build_cells(city, csv_path, limit_regions=REGIONS_PER_CITY)
        centres = region_centres(csv_path, city)
        insts = [inst for cell in cells for inst in make_instances_range(cell, centres, lo, hi)]
        eligible[city] = len(insts)
        chosen[city] = sample(insts, cap=per_city, seed=SAMPLE_SEED)
        print(f"[{city}] cells={len(cells)} eligible_{lo}_{hi}={len(insts)} sampled={len(chosen[city])}", flush=True)
    return chosen, eligible


def build_sample(part, data_dir, cities, per_city, n_range=None):
    if part == "validation":
        return S1.build_sample(data_dir, cities, per_city)
    return build_long_sample(data_dir, cities, per_city, n_range)


# ----- keys, checkpoints, rows ------------------------------------------------------------------------------------
def _key(fee, lam, city, region, day, hour, courier):
    return (float(fee), float(lam), city, region, day, str(hour), courier)


def _ikey(inst):
    return _key(FEE, LAM, inst.city, inst.region, inst.day_label, inst.hour, inst.courier_id)


def read_keys(path):
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as stream:
        return {_key(r["fee"], r["lam"], r["city"], r["region"], r["day"], r["hour"], r["courier"])
                for r in csv.DictReader(stream)}


def open_writer(path, fields):
    new = not path.exists() or path.stat().st_size == 0
    stream = path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    if new:
        writer.writeheader()
        stream.flush()
    return stream, writer


def load_rows(path):
    """Read a checkpoint CSV and convert the numeric columns (floats and ints; a missing file gives [])."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for k in VALUE_KEYS:
            if k in r and r[k] != "":
                r[k] = float(r[k])
        for k in INT_KEYS:
            if k in r and r[k] != "":
                r[k] = int(float(r[k]))
        for k in ("n_tasks", "n_areas"):
            if k in r and r[k] != "":
                r[k] = int(r[k])
    return rows


def load_reference(path):
    """s1_instances.csv rows at fee 8, lam 1, keyed by the instance key, with V_DP, V_FIX, V_PI."""
    ref = {}
    for r in load_rows(path):
        if r["fee"] == FEE and r["lam"] == LAM:
            ref[(r["city"], r["region"], r["day"], str(r["hour"]), r["courier"])] = {
                "V_DP": float(r["V_DP"]), "V_FIX": float(r["V_FIX"]), "V_PI": float(r["V_PI"])}
    return ref


def join_reference(rows, ref):
    """Attach V_DP, V_FIX, V_PI (None when the tour has no S1 reference).  Returns (joined rows, unjoined count)."""
    out, missing = [], 0
    for r in rows:
        k = (r["city"], r["region"], r["day"], str(r["hour"]), r["courier"])
        v = ref.get(k)
        if v is None:
            missing += 1
            out.append({**r, "V_DP": None, "V_FIX": None, "V_PI": None})
        else:
            out.append({**r, **v})
    return out, missing


# ----- solve ------------------------------------------------------------------------------------------------------
MEM_LIMIT_BYTES = None


def _init_worker():
    """Cap the worker's address space so that running out of memory raises MemoryError (recorded as a skip)
    instead of the kernel killing the worker and the pool waiting for a lost result."""
    if MEM_LIMIT_BYTES:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT_BYTES, MEM_LIMIT_BYTES))


def _solve(job):
    """Worker: certify one tour under the time budget.  Returns (status, job, payload)."""
    part, inst = job
    started = timer.perf_counter()
    try:
        solved = SS.spread_instance(inst, LAM) if part == "validation" else inst
        out = I.certify(solved, driver_fee=FEE, deadline=started + TIME_BUDGET)
    except D.TimeBudgetExceeded:
        return "time", job, timer.perf_counter() - started
    except D.StateLimitExceeded as exc:
        print(f"STATES tour: {exc}", flush=True)
        return "states", job, timer.perf_counter() - started
    except MemoryError:
        return "error", job, (timer.perf_counter() - started, "MemoryError: worker memory cap reached")
    except Exception as exc:  # recorded as an error skip with its message; never silently dropped
        return "error", job, (timer.perf_counter() - started, f"{type(exc).__name__}: {exc}")
    return "ok", job, out


def _base(inst):
    return {"fee": repr(FEE), "lam": repr(LAM), "city": inst.city, "region": inst.region, "day": inst.day_label,
            "hour": inst.hour, "courier": inst.courier_id, "n_tasks": len(inst.tasks), "n_areas": len(inst.areas)}


def _instance_row(inst, out):
    return {**_base(inst), "R": out["R"], "U_EDD": repr(out["U_EDD"]), "U_o": repr(out["U_o"]),
            "LB_R": repr(out["LB_R"]), "LB_E": repr(out["LB_E"]), "LB_R0": repr(out["LB_R0"]),
            "LB_E0": repr(out["LB_E0"]), "LB": repr(out["LB"]), "cert": repr(out["cert"]),
            "E_gt_R": out["E_gt_R"], "viol_lb_u": out["viol_lb_u"], "evals": out["evals"],
            "order": "-".join(str(j) for j in out["order"]), "seconds": f"{out['seconds']:.3f}"}


# ----- summary ----------------------------------------------------------------------------------------------------
def _days_of(rows):
    return sorted({r["day"] for r in rows})


def _share_stats(rows):
    return bootstrap_shares(rows, {
        "cert": (lambda r: r["cert"], lambda r: r["LB"]),
        "gap0": (lambda r: r["U_o"] - r["LB_R0"], lambda r: r["LB_R0"]),
        "edd": (lambda r: r["U_EDD"] - r["U_o"], lambda r: r["U_o"]),
    })


def _pct(x):
    return "n/a" if x is None or not math.isfinite(x) else f"{100 * x:.2f} %"


def _interval(res, scale=1.0):
    lo, hi, point, _ = res
    return f"{fmt(point * scale, 3)} [{fmt(lo * scale, 3)}, {fmt(hi * scale, 3)}]"


def checks(rows):
    """Counts of violations among solved rows (tolerance 1e-9)."""
    return {
        "LB_R <= U_o": sum(r["LB_R"] > r["U_o"] + TOL for r in rows),
        "LB_E <= U_o": sum(r["LB_E"] > r["U_o"] + TOL for r in rows),
        "LB <= U_o": sum(r["LB"] > r["U_o"] + TOL for r in rows),
        "LB_R0 <= LB_R (count LB_R0 > LB_R)": sum(r["LB_R0"] > r["LB_R"] + TOL for r in rows),
        "LB_E0 <= LB_E (count LB_E0 > LB_E)": sum(r["LB_E0"] > r["LB_E"] + TOL for r in rows),
    }


def write_summary(path, part, prefix, chosen, eligible, cities, solved, skipped, ref, n_jobs, runtime, n_sampled):
    """Summary of one part (full or pilot).  solved/skipped are the rows of the sampled tours of this part; ref is the
    S1 reference dict (validation only)."""
    joined, ref_unjoined = join_reference(solved, ref) if part == "validation" else (solved, 0)
    lines = [
        f"# S4 information-relaxation certificates ({part}{', pilot' if prefix.endswith('pilot') else ''}; "
        "SIM_SPEC section 11 and 11.1)", "",
        "Per tour: U_o = best fixed-order value (local search from EDD and nearest-neighbour orders), LB_R = LB_r(W_o) "
        "(realised cost), LB_E = LB_e(W_o) (expected cost), LB_R0 = LB_r(0) = V_PI, LB_E0 = LB_e(0), LB = max(LB_R, LB_E), "
        f"cert = U_o - LB.  F = 8, no area hand-off, {TIME_BUDGET:.0f} s budget per tour, state limit "
        f"{I.STATE_LIMIT}.", "",
        "Shares are pooled over solved tours (sums), with day-cluster bootstrap 95 % intervals (10,000 resamples of "
        "calendar dates, seed 0).", "",
        "## Counts", "",
        "| City | Eligible | Sampled | Solved | Skipped (time) | Skipped (states) | Skipped (error) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in cities:
        sk = [r for r in skipped if r["city"] == c]
        lines.append(f"| {c} | {eligible.get(c, 0)} | {len(chosen.get(c, []))} | "
                     f"{sum(r['city'] == c for r in solved)} | {sum(r['reason'] == 'time' for r in sk)} | "
                     f"{sum(r['reason'] == 'states' for r in sk)} | {sum(r['reason'] == 'error' for r in sk)} |")
    lines += ["", f"Tours sampled in total: {n_sampled}; solved: {len(solved)}; skipped: {len(skipped)}.", ""]

    if solved:
        pooled = _share_stats(solved)
        lines += ["## Certified share and bounds (pooled)", "",
                  "| Quantity | Pooled value [95 % bootstrap] |", "|---|---|",
                  f"| cert share sum(cert)/sum(LB) | {_interval(pooled['cert'])} |",
                  f"| gap of the fixed order over V_PI: sum(U_o - LB_R0)/sum(LB_R0) | {_interval(pooled['gap0'])} |",
                  f"| EDD excess: sum(U_EDD - U_o)/sum(U_o) | {_interval(pooled['edd'])} |",
                  f"| tours with cert <= 1 % of LB | {sum(r['cert'] <= 0.01 * r['LB'] for r in solved)} of {len(solved)} |",
                  f"| sum(LB_R)/sum(LB) (realised share of the max) | {fmt(sum(r['LB_R'] for r in solved) / sum(r['LB'] for r in solved), 4)} |",
                  f"| sum(LB_E)/sum(LB) | {fmt(sum(r['LB_E'] for r in solved) / sum(r['LB'] for r in solved), 4)} |",
                  f"| LB_E larger than LB_R (tours) | {sum(r['LB_E'] > r['LB_R'] + TOL for r in solved)} |",
                  f"| LB_R larger than LB_E (tours) | {sum(r['LB_R'] > r['LB_E'] + TOL for r in solved)} |",
                  f"| LB_R = LB_E within 1e-9 (tours) | {sum(abs(r['LB_E'] - r['LB_R']) <= TOL for r in solved)} |",
                  "", "### Per city", "", "| City | Tours | cert share [bootstrap] | gap over V_PI | EDD excess |",
                  "|---|---:|---|---|---|"]
        for c in cities:
            rows = [r for r in solved if r["city"] == c]
            if rows:
                st = _share_stats(rows)
                lines.append(f"| {c} | {len(rows)} | {_interval(st['cert'])} | {_interval(st['gap0'])} | "
                             f"{_interval(st['edd'])} |")
        ns = sorted({r["n_tasks"] for r in solved})
        lines += ["", "### By number of pending tasks", "",
                  "| n | Tours | cert share [bootstrap] | gap over V_PI | EDD excess | mean seconds | max seconds |",
                  "|---:|---:|---|---|---|---:|---:|"]
        for n in ns:
            rows = [r for r in solved if r["n_tasks"] == n]
            st = _share_stats(rows)
            secs = [r["seconds"] for r in rows]
            lines.append(f"| {n} | {len(rows)} | {_interval(st['cert'])} | {_interval(st['gap0'])} | "
                         f"{_interval(st['edd'])} | {fmt(statistics.mean(secs), 2)} | {fmt(max(secs), 2)} |")
        lines += ["", "## Checks (solved tours violating each check; tolerance 1e-9)", "",
                  "| Check | Violations |", "|---|---:|"]
        for name, v in checks(solved).items():
            lines.append(f"| {name} | {v} |")
        lines.append(f"| viol_lb_u flag (LB > U_o) | {sum(r['viol_lb_u'] for r in solved)} |")

    if part == "validation":
        lines += ["", "## Validation against the exact S1 values (fee 8, lam 1)", ""]
        vrows = [r for r in joined if r["V_DP"] is not None]
        lines.append(f"Joined with s1_instances.csv: {len(vrows)} solved tours; unjoined: {ref_unjoined}.")
        if vrows:
            tight = bootstrap_shares(vrows, {
                "lbr": (lambda r: r["V_DP"] - r["LB_R"], lambda r: r["V_DP"]),
                "lbe": (lambda r: r["V_DP"] - r["LB_E"], lambda r: r["V_DP"]),
                "lb": (lambda r: r["V_DP"] - r["LB"], lambda r: r["V_DP"]),
                "fix": (lambda r: r["U_o"] - r["V_FIX"], lambda r: r["V_FIX"]),
            })
            per_tour = [(r["V_DP"] - r["LB"]) / r["V_DP"] for r in vrows]
            fixgap = [(r["U_o"] - r["V_FIX"]) / r["V_FIX"] for r in vrows]
            lines += ["", "| Quantity | Value [95 % bootstrap] |", "|---|---|",
                      f"| tightness of LB_R: sum(V_DP-LB_R)/sum(V_DP) | {_interval(tight['lbr'])} |",
                      f"| tightness of LB_E: sum(V_DP-LB_E)/sum(V_DP) | {_interval(tight['lbe'])} |",
                      f"| tightness of LB: sum(V_DP-LB)/sum(V_DP) | {_interval(tight['lb'])} |",
                      f"| per tour (V_DP-LB)/V_DP: median / mean / max | {_pct(statistics.median(per_tour))} / "
                      f"{_pct(statistics.mean(per_tour))} / {_pct(max(per_tour))} |",
                      f"| (U_o-V_FIX)/V_FIX pooled | {_interval(tight['fix'])} |",
                      f"| (U_o-V_FIX)/V_FIX per tour: median / max | {_pct(statistics.median(fixgap))} / "
                      f"{_pct(max(fixgap))} |",
                      f"| U_o equal to V_FIX within 1e-9 | {sum(abs(r['U_o'] - r['V_FIX']) <= TOL for r in vrows)} of {len(vrows)} |",
                      f"| max abs difference LB_R0 - V_PI | {fmt(max(abs(r['LB_R0'] - r['V_PI']) for r in vrows), 12)} |",
                      f"| LB_R <= V_DP violations | {sum(r['LB_R'] > r['V_DP'] + TOL for r in vrows)} |",
                      f"| LB_E <= V_DP violations | {sum(r['LB_E'] > r['V_DP'] + TOL for r in vrows)} |",
                      f"| LB <= V_DP violations | {sum(r['LB'] > r['V_DP'] + TOL for r in vrows)} |",
                      f"| U_o >= V_FIX violations | {sum(r['U_o'] < r['V_FIX'] - TOL for r in vrows)} |"]

    lines += ["", "## Timing", "",
              f"Mean seconds per solved tour: {fmt(statistics.mean([r['seconds'] for r in solved]), 2) if solved else 'n/a'}; "
              f"max: {fmt(max([r['seconds'] for r in solved]), 2) if solved else 'n/a'}.", "",
              "## Runs", "",
              f"Jobs run in this invocation: {n_jobs}; wall time of this invocation: {fmt(runtime, 0)} s.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")



# ----- main -------------------------------------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=PARTS, required=True)
    parser.add_argument("--cities", default=",".join(CITIES_ALL))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--per-city", type=int, default=None, help="default: 60 (validation), 20 (long)")
    parser.add_argument("--pilot", type=int, default=None,
                        help="timing pilot: first N // number-of-cities tours per city (e.g. 20 for validation, "
                             "10 for long)")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--max-jobs", type=int, default=None, help="quick test: at most this many new tours")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--n-range", default=None, help="long part only: task range lo,hi (SIM_SPEC 11.2)")
    parser.add_argument("--budget", type=float, default=None, help="seconds per tour (default 900)")
    parser.add_argument("--mem-gb", type=float, default=None, help="address-space cap per worker in GB")
    parser.add_argument("--state-limit", type=int, default=None, help="inner-recursion state limit")
    args = parser.parse_args(argv)
    global TIME_BUDGET
    if args.budget is not None:
        TIME_BUDGET = float(args.budget)
    global MEM_LIMIT_BYTES
    if args.mem_gb is not None:
        MEM_LIMIT_BYTES = int(args.mem_gb * 2**30)
    if args.state_limit is not None:
        I.STATE_LIMIT = int(args.state_limit)
    n_range = None
    if args.n_range:
        if args.part != "long":
            parser.error("--n-range applies to the long part only")
        lo, hi = (int(v) for v in args.n_range.split(","))
        n_range = (lo, hi)
    part = args.part
    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    for c in cities:
        if c not in CITIES_ALL:
            parser.error(f"unknown city {c}")
    per_city = args.per_city if args.per_city is not None else PER_CITY[part]
    if args.pilot is not None and args.pilot <= 0:
        parser.error("--pilot needs a positive N")
    pilot_n = args.pilot
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"s4_{part}_pilot" if pilot_n is not None else f"s4_{part}"
    if n_range is not None:
        prefix += f"_n{n_range[0]}{n_range[1]}"
    inst_path = out_dir / f"{prefix}_instances.csv"
    skip_path = out_dir / f"{prefix}_skipped.csv"
    summary_path = out_dir / f"{prefix}_summary.md"
    t_run = timer.perf_counter()

    chosen, eligible = build_sample(part, args.data_dir, cities, per_city, n_range)
    if pilot_n is not None:
        per = max(1, pilot_n // len(cities))
        chosen = {c: chosen[c][:per] for c in cities}
        print(f"pilot: {per} tours per city, {sum(len(v) for v in chosen.values())} tours", flush=True)
    n_sampled = sum(len(chosen[c]) for c in cities)
    job_count = 0
    if not args.summary_only:
        done = read_keys(inst_path) | read_keys(skip_path)
        todo = [(part, inst) for city in cities for inst in chosen[city] if _ikey(inst) not in done]
        if args.max_jobs is not None:
            todo = todo[:args.max_jobs]
        job_count = len(todo)
        print(f"solving {len(todo)} tours with {args.workers} workers", flush=True)
        inst_stream, inst_writer = open_writer(inst_path, INST_FIELDS)
        skip_stream, skip_writer = open_writer(skip_path, SKIP_FIELDS)
        counts = defaultdict(int)
        t_jobs = timer.perf_counter()
        try:
            ctx = multiprocessing.get_context("fork")
            with ctx.Pool(processes=max(1, args.workers), initializer=_init_worker) as pool:
                for k, (status, job, payload) in enumerate(pool.imap_unordered(_solve, todo, chunksize=1), 1):
                    _, inst = job
                    if status == "ok":
                        inst_writer.writerow(_instance_row(inst, payload))
                        inst_stream.flush()
                    elif status == "error":
                        secs, msg = payload
                        print(f"ERROR tour {_ikey(inst)}: {msg}", flush=True)
                        skip_writer.writerow({**_base(inst), "reason": "error", "seconds": f"{secs:.3f}"})
                        skip_stream.flush()
                    else:
                        skip_writer.writerow({**_base(inst), "reason": status, "seconds": f"{payload:.3f}"})
                        skip_stream.flush()
                    counts[status] += 1
                    if k % 10 == 0 or k == len(todo):
                        el = timer.perf_counter() - t_jobs
                        print(f"progress {k}/{len(todo)} ok={counts['ok']} time_skip={counts['time']} "
                              f"state_skip={counts['states']} err={counts['error']} elapsed={el:.0f}s "
                              f"mean_per_tour={el / k:.1f}s", flush=True)
        finally:
            inst_stream.close()
            skip_stream.close()

    sampled = {_ikey(inst) for city in cities for inst in chosen[city]}
    solved = [r for r in load_rows(inst_path) if _key(r["fee"], r["lam"], r["city"], r["region"], r["day"], r["hour"],
                                                       r["courier"]) in sampled]
    skipped = [r for r in load_rows(skip_path) if _key(r["fee"], r["lam"], r["city"], r["region"], r["day"], r["hour"],
                                                        r["courier"]) in sampled]
    ref = load_reference(out_dir / REF_NAME) if part == "validation" else {}
    write_summary(summary_path, part, prefix, chosen, eligible, cities, solved, skipped, ref, job_count,
                  timer.perf_counter() - t_run, n_sampled)
    print(f"wrote {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    # Re-import under the module name so the workers are pickled by their module path, not as __main__.
    import run_seq_s4 as module
    sys.exit(module.main())
