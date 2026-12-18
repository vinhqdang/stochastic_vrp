"""Gate G1 (SEQ_MODEL.md section 6): share of evaluation cells in which a helper exists.

A cell has a helper if there are couriers k != h such that
  (a) h has expected-load slack >= 1 under the uniform prior: capacity_h - E_uniform[load_h] >= 1, and
  (b) for some pending task j of k, h can reach j before its window close: planning + minutes(position_h, stop_j) < due_j.
Simplification (stated, per the spec): the reachability check ignores h's own pending tasks, i.e. h is assumed to start
from its snapshot GPS position at the snapshot minute with no queue of its own.  Travel is the audit model (25 km/h).

Denominator: all cells (each has at least one courier with >= 1 pending task).  The share among cells with >= 2
couriers is reported as well.  Verdict: GO if the pooled share is >= 20 %.
"""

import argparse
import csv
import math
import time
from pathlib import Path

import run_lade_appointment_audit as A
import seq_cells as S

HERE = Path(__file__).resolve().parent
DATA_DIR = Path("/home/user/stochastic_vrp/papers/pickcast/code/data_cache")
DEFAULT_OUT = HERE / "manuscript_results" / "seq"
CITIES_ALL = ("jl", "yt", "sh", "hz", "cq")
THRESHOLD = 0.20
CELL_FIELDS = ("city", "region", "day", "hour", "n_couriers", "n_tasks", "has_helper")


def has_helper(cell):
    uniform = S.posterior_weights(cell.prior, {})
    slack = [c.capacity - S.expected_load(c, cell, uniform) for c in cell.couriers]
    for i, k in enumerate(cell.couriers):
        for j, h in enumerate(cell.couriers):
            if j == i or slack[j] < 1:
                continue
            for task in k.tasks:
                # h's own pending tasks are ignored (simplification, see module docstring).
                arrival = cell.planning + A.minutes(h.position, task.stop)
                if arrival < task.due:
                    return True
    return False


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def run_city(city, csv_path, limit_days, rows):
    t0 = time.perf_counter()
    cells = S.build_cells(city, csv_path, limit_regions=6, limit_days=limit_days)
    t_build = time.perf_counter() - t0
    t1 = time.perf_counter()
    for cell in cells:
        n_tasks = sum(len(c.tasks) for c in cell.couriers)
        rows.append({"city": city, "region": cell.region, "day": cell.day_label, "hour": cell.hour,
                     "n_couriers": len(cell.couriers), "n_tasks": n_tasks,
                     "has_helper": int(has_helper(cell))})
    t_check = time.perf_counter() - t1
    print(f"[{city}] cells={len(cells)} build={t_build:.1f}s check={t_check:.1f}s", flush=True)
    return {"seconds_build": t_build, "seconds_check": t_check}


def share_row(label, rs):
    n = len(rs)
    k = sum(r["has_helper"] for r in rs)
    multi = [r for r in rs if r["n_couriers"] >= 2]
    km = sum(r["has_helper"] for r in multi)
    lo, hi = wilson(k, n)
    mlo, mhi = wilson(km, len(multi))
    return {"label": label, "cells": n, "helper": k, "share": k / n if n else float("nan"),
            "ci": (lo, hi), "multi_cells": len(multi), "multi_helper": km,
            "multi_share": km / len(multi) if multi else float("nan"), "multi_ci": (mlo, mhi)}


def fmt(x):
    return f"{100 * x:.2f} %"


def write_summary(path, per_city, pooled, timing, limit_days, cities):
    verdict = ("GO (pooled share >= 20 %): helpers via couriers are a primary case."
               if pooled["share"] >= THRESHOLD else
               "NO-GO for couriers as primary help (pooled share < 20 %): on-demand drivers are the primary help; "
               "couriers a secondary case.")
    lines = ["# G1 helpers (SEQ_MODEL.md section 6)", "",
             f"Cities: {', '.join(cities)}.  Evaluation days: "
             f"{'all 92 (08-01..10-31)' if limit_days is None else f'first {limit_days} (quick test)'}; "
             "snapshots 08:00 and 10:00; six regions per city; H = 20 min; p50 capacity; uniform prior.", "",
             "Denominator: all cells (>= 1 courier with >= 1 pending task).  Second column: among cells with >= 2 couriers.",
             "95 % intervals are Wilson intervals, descriptive only (no day-cluster bootstrap at this stage).", "",
             "| City | Cells | Cells with helper | Share | 95 % CI | Cells >= 2 couriers | Share among >= 2 | 95 % CI |",
             "|---|---:|---:|---:|---|---:|---:|---|"]
    for r in per_city + [pooled]:
        lines.append(f"| {r['label']} | {r['cells']} | {r['helper']} | {fmt(r['share'])} | "
                     f"[{fmt(r['ci'][0])}, {fmt(r['ci'][1])}] | {r['multi_cells']} | {fmt(r['multi_share'])} | "
                     f"[{fmt(r['multi_ci'][0])}, {fmt(r['multi_ci'][1])}] |")
    lines += ["", f"**Verdict:** {verdict}", "", "Runtime (seconds): " + "; ".join(
        f"{c} build {t['seconds_build']:.1f}, check {t['seconds_check']:.1f}" for c, t in timing.items()), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cities", default=",".join(CITIES_ALL), help="comma list of: " + ", ".join(CITIES_ALL))
    parser.add_argument("--limit-days", type=int, default=None, help="quick test: only the first N evaluation days")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT,
                        help="output directory (default manuscript_results/seq; use a scratch dir for quick tests)")
    args = parser.parse_args(argv)
    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    for c in cities:
        if c not in CITIES_ALL:
            parser.error(f"unknown city {c}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows, timing, per_city = [], {}, []
    for city in cities:
        csv_path = args.data_dir / f"pickup_{city}.csv"
        start_rows = len(rows)
        timing[city] = run_city(city, csv_path, args.limit_days, rows)
        per_city.append(share_row(city, rows[start_rows:]))
    with (args.out_dir / "g1_cells.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CELL_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    pooled = share_row("pooled", rows)
    write_summary(args.out_dir / "g1_summary.md", per_city, pooled, timing, args.limit_days, cities)
    print(f"pooled: {pooled['helper']}/{pooled['cells']} = {fmt(pooled['share'])}; "
          f"among >=2 couriers {pooled['multi_helper']}/{pooled['multi_cells']} = {fmt(pooled['multi_share'])}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
