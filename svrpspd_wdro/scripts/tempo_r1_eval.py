"""TEMPO revision experiments: extended policies, new scenarios, real-data
replay and asynchronous information.

Usage (from svrpspd_wdro/):
    python scripts/tempo_r1_eval.py fam=Dethloff scen=mixed,zone [days=150]
        [pols=...] [timing=lockstep|async] [lat=0.1] [rah=1] [orient=0..7] [workers=4]
        [n_inst=all] [tag=]
    python scripts/tempo_r1_eval.py fam=City scen=divvy ...      # replay

scen: names from ev.pooling.SCENARIOS, ev.pooling_ext.EXT_SCENARIOS, or
"divvy" (replay of Divvy daily pickups, 120 history days, 94 test days).
timing=async uses clock times from route geometry (ev.pooling_ext.route_times)
and reporting latency lat x the median route duration. rah=1 keeps
reporting pickups after a handoff or breach.

Seeds follow scripts/tempo_pool_eval.py (crc32 of instance|scenario; stream
1 history, stream 2 days), so lockstep runs of the base scenarios
reproduce the costs of results/tempo_pool/<family>.csv for the policies
that exist there. Output: results/tempo_pool/r1_<fam><tag>.csv.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

_W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_W))
from ev.fleet import FleetPlan, PolicyLibrary, parse_instance  # noqa: E402
from ev.pooling import H_HISTORY, SCENARIOS, build_structure  # noqa: E402
from ev.pooling_ext import (EXT_POL, EXT_SCENARIOS, ExtContext, ExtScenario,  # noqa: E402
                            Timing, draw_day_ext, estimate_cv, gp_cholesky,
                            hist_log_mean, hist_scenario, history_pickups,
                            ml_from_pickups, mom_from_pickups, route_times,
                            simulate_day_ext)

OUT = _W / "results" / "tempo_pool"
GMT7 = timezone(timedelta(hours=7))


def log(msg):
    print(f"[{datetime.now(GMT7):%Y-%m-%d %H:%M:%S} GMT+7] {msg}", flush=True)


def ext_scenario(name):
    if name in EXT_SCENARIOS:
        return EXT_SCENARIOS[name]
    return ExtScenario(SCENARIOS[name])


def _flat_pickups(day):
    return np.concatenate([np.asarray(p, float) for p in day.p])


def _estimates(st, P):
    sc_hat, sz_hat = mom_from_pickups(st.zc, st.pb, st.Z, P)
    cv_ml = estimate_cv(st.zc, st.pb, P)
    sc_ml, sz_ml = ml_from_pickups(st.zc, st.pb, st.Z, P, cv_ml)
    return dict(sc_hat=sc_hat, sz_hat=sz_hat, sc_ml=sc_ml, sz_ml=sz_ml,
                cv_ml=cv_ml, m_hist=hist_log_mean(st.pb, P))


def _timing(fl, D, mode, lat):
    if mode == "lockstep":
        return None
    times = route_times(fl, D)
    dur = float(np.median([t[-1] for t in times]))
    return Timing(times, lat * dur)


def run_job(path, scen, days, pols, mode, lat, rah, orient=0):
    t0 = time.time()
    path = Path(path)
    fl = FleetPlan.from_instance(path)
    D = parse_instance(path)[0]
    seed = zlib.crc32(f"{path.stem}|{scen}".encode())
    rng_h = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    rng_d = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    lib = PolicyLibrary(fl, seed=1)
    timing = _timing(fl, D, mode, lat)
    rows = []
    if scen == "divvy":
        from ev.replay import ReplayInstance, load_divvy
        st = build_structure(fl, D)
        rp = ReplayInstance(fl, D, st, load_divvy(), orient=orient)
        est = _estimates(st, rp.history())
        s_c, s_z = rp.oracle_variances()
        day_iter = ((i, rp.day(t, rng_d)) for i, t in enumerate(rp.test_days()))
    else:
        xs = ext_scenario(scen)
        st = build_structure(fl, D, alt=xs.base.zones_true == "alt")
        chol = gp_cholesky(D, fl, xs) if xs.gp else None
        if xs.gp:
            hx = ExtScenario(hist_scenario(xs), gp=True, gp_sd=xs.gp_sd,
                             gp_len=xs.gp_len)
            P = np.array([_flat_pickups(draw_day_ext(fl, st, hx, rng_h, chol))
                          for _ in range(H_HISTORY)])
            s_c, s_z = xs.base.s_c, xs.gp_sd
        else:
            P = history_pickups(st.zc, st.sk, st.pb, st.Z, hist_scenario(xs),
                                H_HISTORY, rng_h, zct=st.zct, Zt=st.Zt)
            s_c, s_z = xs.base.s_c, xs.base.s_z
        est = _estimates(st, P)
        day_iter = ((d, draw_day_ext(fl, st, xs, rng_d, chol)) for d in range(days))
    for d, day in day_iter:
        ctx = ExtContext(s_c=s_c, s_z=s_z, rng_policy=(seed, 3, d),
                         report_after_handoff=rah, **est)
        res = simulate_day_ext(fl, lib, st, day, ctx, pols=pols, timing=timing)
        row = {"instance": path.stem, "K": st.K, "Z": st.Z, "scenario": scen,
               "day": d, "timing": mode, "lat": lat, "rah": int(rah),
               "s_c": s_c, "s_z": s_z, **est}
        for pol, r in res.items():
            row[f"cost_{pol}"] = r["cost"]
            row[f"se_{pol}"] = r["se"]
            row[f"nd_{pol}"] = r["nd"]
        rows.append(row)
    return rows, time.time() - t0


def columns():
    cols = ["instance", "K", "Z", "scenario", "day", "timing", "lat", "rah",
            "s_c", "s_z", "sc_hat", "sz_hat", "sc_ml", "sz_ml", "cv_ml", "m_hist"]
    for pol in EXT_POL:
        cols += [f"cost_{pol}", f"se_{pol}", f"nd_{pol}"]
    return cols


def main(kw):
    fam = kw.get("fam", "Dethloff")
    days = int(kw.get("days", 150))
    workers = int(kw.get("workers", 4))
    tag = kw.get("tag", "")
    scens = kw.get("scen", "mixed").split(",")
    pols = kw["pols"].split(",") if "pols" in kw else list(EXT_POL)
    for p in pols:
        if p not in EXT_POL:
            raise SystemExit(f"unknown policy {p}")
    mode = kw.get("timing", "lockstep")
    lat = float(kw.get("lat", 0.0))
    rah = kw.get("rah", "0") == "1"
    orient = int(kw.get("orient", 0))
    paths = [p for p in sorted((_W / "data" / fam).glob("*.vrpspd"))
             if (_W / "results" / "plans" / f"{p.stem}.json").exists()]
    if "n_inst" in kw:
        paths = paths[:int(kw["n_inst"])]
    jobs = [(str(p), s) for s in scens for p in paths]
    out = OUT / f"r1_{fam}{tag}.csv"
    log(f"start fam={fam} scen={scens} days={days} pols={len(pols)} timing={mode} "
        f"lat={lat} rah={rah} jobs={len(jobs)} -> {out.name}")
    all_rows = []
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(run_job, p, s, days, pols, mode, lat, rah, orient): (p, s)
                for p, s in jobs}
        for f in as_completed(futs):
            rows, secs = f.result()
            all_rows += rows
            p, s = futs[f]
            log(f"done {Path(p).stem} {s}: {secs:.1f}s, {len(rows)} days")
    all_rows.sort(key=lambda r: (r["scenario"], r["instance"], r["day"]))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns(), restval="")
        w.writeheader()
        w.writerows(all_rows)
    log(f"wrote {out} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main(dict(a.split("=", 1) for a in sys.argv[1:]))
