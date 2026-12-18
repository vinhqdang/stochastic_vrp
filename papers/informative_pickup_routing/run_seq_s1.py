"""S1 sensitivity map (SEQ_MODEL.md section 6, exploratory; not a gate): in which regime does information about pickup
volumes pay?

Cells and instances are built exactly as run_seq_g2 builds them (five cities, six regions per city, evaluation
snapshots, eligibility, region-centre depots), restricted to instances with 3..6 pending tasks.  For each city a seeded
sample of at most 60 instances is drawn (numpy default_rng(0) over sorted indices, all instances if fewer).

Settings: driver fee F in {8, 1, 0.25} (km rate unchanged) x spread lam in {1, 4, 16}; the spread transform
X' = max(0, Xbar + lam (X - Xbar)) is applied to each instance's prior (seq_sens.spread_instance).  The same sampled
instances are used in all nine settings.  Each solve: seq_dp.solve_instance with open_loop=True and a 60 s budget.

Outputs (manuscript_results/seq/):
  s1_instances.csv  one row per solved (setting, instance); checkpointed; rows already present are not recomputed
  s1_skipped.csv    (setting, instance) pairs skipped for time or DP state limit; checkpointed
  s1_spread.csv     per (lam, instance): sums of X and X' over the instance prior (for the mean X'/mean X ratio)
  s1_summary.md     per-setting table, violations, skips, day-cluster bootstrap intervals
  s1_run.log        progress (written by the shell command that starts this script)

Shares are pooled over solved rows of a setting, relative to sum(V_DP):
  (V_OL - V_DP), (V_FIX - V_DP), (V_DP - V_PI), (V_FV - V_DP); the first-action share is mean(first_handoff).
Day-cluster bootstrap: evaluation calendar dates (MM-DD) pooled over cities are resampled with replacement, 10,000
times, seed 0, separately for each setting (the date set is the setting's own solved dates).
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing
import time as timer
from collections import defaultdict
from pathlib import Path

import numpy as np

import seq_cells as S
import seq_dp as D
import seq_sens as SS
from run_seq_g1 import CITIES_ALL, DATA_DIR
from run_seq_g2 import REGIONS_PER_CITY, region_centres, sample

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "manuscript_results" / "seq"
FEES = (8.0, 1.0, 0.25)
LAMS = (1.0, 4.0, 16.0)
PER_CITY = 60
SAMPLE_SEED = 0
TIME_BUDGET = 60.0
TASK_RANGE = (3, 6)
BOOT_RESAMPLES = 10_000
BOOT_SEED = 0
TOL = D.TOL
FIELDS = ("fee", "lam", "city", "region", "day", "hour", "courier", "n_tasks", "n_areas",
          "V_PI", "V_DP", "V_FIX", "V_FV", "V_EDD", "V_OL", "first_handoff", "seconds")
SKIP_FIELDS = ("fee", "lam", "city", "region", "day", "hour", "courier", "n_tasks", "n_areas", "reason", "seconds")
SPREAD_FIELDS = ("lam", "city", "region", "day", "hour", "courier", "sum_X", "sum_Xp", "entries")
VALUE_KEYS = ("V_PI", "V_DP", "V_FIX", "V_FV", "V_EDD", "V_OL", "seconds")
CHECKS = (
    ("V_PI <= V_DP", "V_PI", "V_DP"),
    ("V_DP <= V_OL", "V_DP", "V_OL"),
    ("V_PI <= V_OL", "V_PI", "V_OL"),
    ("V_OL <= V_EDD", "V_OL", "V_EDD"),
    ("V_DP <= V_FIX", "V_DP", "V_FIX"),
    ("V_FIX <= V_OL", "V_FIX", "V_OL"),
    ("V_FIX <= V_FV", "V_FIX", "V_FV"),
    ("V_DP <= V_FV", "V_DP", "V_FV"),
)


def fmt_setting_fee(x):
    return f"{x:g}"


def _key(fee, lam, city, region, day, hour, courier):
    return (float(fee), float(lam), city, region, day, str(hour), courier)


def _fk(fee, lam, inst):
    return _key(fee, lam, inst.city, inst.region, inst.day_label, inst.hour, inst.courier_id)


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


def _solve(job):
    """Worker: solve one (instance, fee, lam) under the time budget.  Returns (status, job, payload)."""
    inst, fee, lam = job
    started = timer.perf_counter()
    try:
        spread = SS.spread_instance(inst, lam)
        out = D.solve_instance(spread, deadline=started + TIME_BUDGET, driver_fee=fee, open_loop=True)
    except D.TimeBudgetExceeded:
        return "time", job, timer.perf_counter() - started
    except D.StateLimitExceeded:
        return "states", job, timer.perf_counter() - started
    return "ok", job, out


def build_sample(data_dir, cities, per_city):
    """Instances per city (3..6 tasks), sampled as in run_seq_g2.  Returns (dict city -> list, dict city -> eligible)."""
    chosen, eligible = {}, {}
    for city in cities:
        csv_path = data_dir / f"pickup_{city}.csv"
        cells = S.build_cells(city, csv_path, limit_regions=REGIONS_PER_CITY)
        centres = region_centres(csv_path, city)
        insts = [inst for cell in cells for inst in D.make_instances(cell, centres)
                 if TASK_RANGE[0] <= len(inst.tasks) <= TASK_RANGE[1]]
        eligible[city] = len(insts)
        chosen[city] = sample(insts, cap=per_city, seed=SAMPLE_SEED)
        print(f"[{city}] cells={len(cells)} eligible_3_6={len(insts)} sampled={len(chosen[city])}", flush=True)
    return chosen, eligible


def write_spread(path, chosen, lams):
    """Per (lam, instance) sums of the prior before and after the spread transform."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SPREAD_FIELDS, lineterminator="\n")
        writer.writeheader()
        for lam in lams:
            for city in chosen:
                for inst in chosen[city]:
                    sx, n = SS.sums_of_prior(inst.prior)
                    sxp, _ = SS.sums_of_prior(SS.spread_prior(inst.prior, lam))
                    writer.writerow({"lam": repr(float(lam)), "city": inst.city, "region": inst.region,
                                     "day": inst.day_label, "hour": inst.hour, "courier": inst.courier_id,
                                     "sum_X": repr(sx), "sum_Xp": repr(sxp), "entries": n})


def load_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for k in VALUE_KEYS + ("fee", "lam", "sum_X", "sum_Xp"):
            if k in r:
                r[k] = float(r[k])
        if "first_handoff" in r:
            r["first_handoff"] = int(r["first_handoff"])
    return rows


def bootstrap_shares(rows, stat_fns):
    """Day-cluster bootstrap for ratio statistics.  stat_fns: name -> (num_fn, den_fn) per row.  Returns name ->
    (lo, hi, point, ndays) with the point estimate from all rows."""
    days = sorted({r["day"] for r in rows})
    index = {d: i for i, d in enumerate(days)}
    out = {}
    if not rows:
        return {name: (float("nan"), float("nan"), float("nan"), 0) for name in stat_fns}
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(days), size=(BOOT_RESAMPLES, len(days)))
    for name, (num_fn, den_fn) in stat_fns.items():
        num = np.zeros(len(days))
        den = np.zeros(len(days))
        for r in rows:
            i = index[r["day"]]
            num[i] += num_fn(r)
            den[i] += den_fn(r)
        point = num.sum() / den.sum() if den.sum() != 0 else float("nan")
        with np.errstate(divide="ignore", invalid="ignore"):
            star = num[draws].sum(axis=1) / den[draws].sum(axis=1)
        star = star[np.isfinite(star)]
        lo = float(np.percentile(star, 2.5)) if star.size else float("nan")
        hi = float(np.percentile(star, 97.5)) if star.size else float("nan")
        out[name] = (lo, hi, float(point), len(days))
    return out


def fmt(x, digits=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{digits}f}"


def share_cell(res):
    lo, hi, point, _ = res
    return f"{fmt(point, 3)} [{fmt(lo, 3)}, {fmt(hi, 3)}]"


def write_summary(path, chosen, settings, solved_rows, skipped_rows, spread_rows, n_jobs, runtime, per_city):
    spread_index = {(r["lam"], r["city"], r["region"], r["day"], str(r["hour"]), r["courier"]):
                    (r["sum_X"], r["sum_Xp"]) for r in spread_rows}
    lines = [
        "# S1 sensitivity map: when does information about pickup volumes pay? (SEQ_MODEL.md section 6)", "",
        "Exploratory; not a gate. Instances: one courier, 3..6 pending tasks, at most 3 known areas (as G2), exact DP "
        f"over the 92 training rows (equal weights). Sample: up to {per_city} per city, numpy default_rng(0) over sorted "
        "indices (all if fewer). Same instances in all nine settings. Each setting: driver fee F (km rate unchanged) and "
        "spread lam, X' = max(0, Xbar + lam (X - Xbar)) column-wise; courier capacity as in G2 (p50). "
        "V_OL: best open-loop plan (fixed order, fixed return points, fixed hand-off point), overflow forced.", "",
        "Shares are pooled over solved instances of a setting, relative to sum(V_DP). "
        "Brackets: day-cluster bootstrap 95 % interval (10,000 resamples of calendar dates pooled over cities, seed 0).",
        "",
        "## Per setting", "",
        "| F | lam | Solved | Skipped (time) | Skipped (states) | Mean X'/mean X | (V_OL-V_DP)/sum V_DP | "
        "(V_FIX-V_DP)/sum V_DP | (V_DP-V_PI)/sum V_DP | (V_FV-V_DP)/sum V_DP | First action is hand-off |",
        "|---:|---:|---:|---:|---:|---:|---|---|---|---|---|",
    ]
    per_setting = {}
    for fee, lam in settings:
        rows = [r for r in solved_rows if r["fee"] == fee and r["lam"] == lam]
        skips = [r for r in skipped_rows if r["fee"] == fee and r["lam"] == lam]
        n_time = sum(r["reason"] == "time" for r in skips)
        n_states = sum(r["reason"] == "states" for r in skips)
        sx = sxp = 0.0
        for r in rows:
            a, b = spread_index[(lam, r["city"], r["region"], r["day"], str(r["hour"]), r["courier"])]
            sx += a
            sxp += b
        ratio = sxp / sx if sx else float("nan")
        stats = bootstrap_shares(rows, {
            "ol": (lambda r: r["V_OL"] - r["V_DP"], lambda r: r["V_DP"]),
            "fix": (lambda r: r["V_FIX"] - r["V_DP"], lambda r: r["V_DP"]),
            "pi": (lambda r: r["V_DP"] - r["V_PI"], lambda r: r["V_DP"]),
            "fv": (lambda r: r["V_FV"] - r["V_DP"], lambda r: r["V_DP"]),
            "fh": (lambda r: r["first_handoff"], lambda r: 1.0),
        })
        per_setting[(fee, lam)] = {"rows": rows, "stats": stats, "n_time": n_time, "n_states": n_states,
                                   "ratio": ratio}
        lines.append(f"| {fmt_setting_fee(fee)} | {fmt_setting_fee(lam)} | {len(rows)} | {n_time} | {n_states} | "
                     f"{fmt(ratio, 3)} | {share_cell(stats['ol'])} | {share_cell(stats['fix'])} | "
                     f"{share_cell(stats['pi'])} | {share_cell(stats['fv'])} | {share_cell(stats['fh'])} |")
    lines += ["", "## Ordering checks (tolerance 1e-9; number of solved instances violating each check)", "",
              "| F | lam | " + " | ".join(name for name, _, _ in CHECKS) + " |",
              "|---:|---:|" + "---:|" * len(CHECKS)]
    for fee, lam in settings:
        rows = per_setting[(fee, lam)]["rows"]
        counts = []
        for _, lo_key, hi_key in CHECKS:
            counts.append(str(sum(r[lo_key] > r[hi_key] + TOL for r in rows)))
        lines.append(f"| {fmt_setting_fee(fee)} | {fmt_setting_fee(lam)} | " + " | ".join(counts) + " |")
    lines += ["", "## Pooled means per setting (over solved instances)", "",
              "| F | lam | Mean V_PI | Mean V_DP | Mean V_FIX | Mean V_FV | Mean V_OL | Mean V_EDD | Mean seconds |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for fee, lam in settings:
        rows = per_setting[(fee, lam)]["rows"]
        n = max(len(rows), 1)
        means = {k: sum(r[k] for r in rows) / n for k in ("V_PI", "V_DP", "V_FIX", "V_FV", "V_OL", "V_EDD", "seconds")}
        lines.append(f"| {fmt_setting_fee(fee)} | {fmt_setting_fee(lam)} | {fmt(means['V_PI'], 3)} | "
                     f"{fmt(means['V_DP'], 3)} | {fmt(means['V_FIX'], 3)} | {fmt(means['V_FV'], 3)} | "
                     f"{fmt(means['V_OL'], 3)} | {fmt(means['V_EDD'], 3)} | {fmt(means['seconds'], 2)} |")
    lines += ["", "## Runs", "",
              f"Instances sampled per (city): " + ", ".join(f"{c} {len(chosen[c])}" for c in chosen) + ".",
              f"Jobs solved in this invocation: {n_jobs}; solved rows in total: {len(solved_rows)}; "
              f"skipped rows in total: {len(skipped_rows)}.",
              f"Wall time of this run (this invocation): {fmt(runtime, 0)} s.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cities", default=",".join(CITIES_ALL))
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--per-city", type=int, default=PER_CITY)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-jobs", type=int, default=None,
                        help="quick test: solve at most this many new (setting, instance) jobs in total")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args(argv)
    cities = [c.strip() for c in args.cities.split(",") if c.strip()]
    for c in cities:
        if c not in CITIES_ALL:
            parser.error(f"unknown city {c}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    inst_path = args.out_dir / "s1_instances.csv"
    skip_path = args.out_dir / "s1_skipped.csv"
    spread_path = args.out_dir / "s1_spread.csv"
    summary_path = args.out_dir / "s1_summary.md"
    settings = [(f, l) for f in FEES for l in LAMS]
    t_run = timer.perf_counter()

    chosen, eligible = build_sample(args.data_dir, cities, args.per_city)
    write_spread(spread_path, chosen, LAMS)
    if not args.summary_only:
        done = read_keys(inst_path) | read_keys(skip_path)
        todo = []
        for fee, lam in settings:
            for city in cities:
                for inst in chosen[city]:
                    if _fk(fee, lam, inst) not in done:
                        todo.append((inst, fee, lam))
        if args.max_jobs is not None:
            todo = todo[:args.max_jobs]
        print(f"solving {len(todo)} (setting, instance) jobs with {args.workers} workers", flush=True)
        inst_stream, inst_writer = open_writer(inst_path, FIELDS)
        skip_stream, skip_writer = open_writer(skip_path, SKIP_FIELDS)
        counts = defaultdict(int)
        try:
            ctx = multiprocessing.get_context("fork")
            with ctx.Pool(processes=max(1, args.workers)) as pool:
                for k, (status, job, payload) in enumerate(pool.imap_unordered(_solve, todo, chunksize=1), 1):
                    inst, fee, lam = job
                    base = {"fee": repr(float(fee)), "lam": repr(float(lam)), "city": inst.city,
                            "region": inst.region, "day": inst.day_label, "hour": inst.hour,
                            "courier": inst.courier_id, "n_tasks": len(inst.tasks), "n_areas": len(inst.areas)}
                    if status == "ok":
                        out = payload
                        inst_writer.writerow({**base, "V_PI": repr(out["V_PI"]), "V_DP": repr(out["V_DP"]),
                                              "V_FIX": repr(out["V_FIX"]), "V_FV": repr(out["V_FV"]),
                                              "V_EDD": repr(out["V_EDD"]), "V_OL": repr(out["V_OL"]),
                                              "first_handoff": out["first_handoff"],
                                              "seconds": f"{out['seconds']:.3f}"})
                        inst_stream.flush()
                    else:
                        skip_writer.writerow({**base, "reason": status, "seconds": f"{payload:.3f}"})
                        skip_stream.flush()
                    counts[status] += 1
                    if k % 25 == 0 or k == len(todo):
                        print(f"progress {k}/{len(todo)} ok={counts['ok']} time_skip={counts['time']} "
                              f"state_skip={counts['states']} elapsed={timer.perf_counter() - t_run:.0f}s",
                              flush=True)
        finally:
            inst_stream.close()
            skip_stream.close()
        n_jobs = len(todo)
    else:
        n_jobs = 0

    # Summary: restrict to the sampled instances of this run; all keys are float-based tuples.
    sampled = {_fk(fee, lam, inst) for fee, lam in settings for city in cities for inst in chosen[city]}
    solved_rows = [r for r in load_csv(inst_path) if _key(r["fee"], r["lam"], r["city"], r["region"], r["day"],
                                                          r["hour"], r["courier"]) in sampled]
    skipped_rows = [r for r in load_csv(skip_path) if _key(r["fee"], r["lam"], r["city"], r["region"], r["day"],
                                                           r["hour"], r["courier"]) in sampled]
    spread_rows = load_csv(spread_path)
    write_summary(summary_path, chosen, settings, solved_rows, skipped_rows, spread_rows, n_jobs,
                  timer.perf_counter() - t_run, args.per_city)
    print(f"wrote {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
