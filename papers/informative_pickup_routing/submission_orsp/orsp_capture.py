"""Cell reconstruction for the maps of the ORSP paper (imported by make_orsp_maps.py).

The snapshot loop of run_r2_snapshots._run is run unchanged; we only wrap the functions it calls so that the objects it builds
internally (menus, staging sites, charges, holdout arrays, region origin) can be read out.  Nothing of the model is reimplemented.

  capture(city, labels=None, real=False)  ->  list of cell dicts for the snapshot days `labels` (MM-DD)
     real=False : "stub" mode.  The expensive parts (route option fitting, screening, exact search, replay) are replaced by
                  placeholders; only geometry, menus, staging sites and charges (the standby reachability E_ia) are exact.
                  Fast; used for the reachability covariate on every cell.
     mode="mid" : real route-option fitting (primary cost and signal law of every option kept in cell["opts"]) but no screening, exact
                  search or replay; fast enough for all cells.
     real=True  : the full code path (same arguments as the headline run: H = 20, p50, 2 s exact budget, response 8 min); the
                  holdout arrays and the model are captured, so costs can be re-evaluated and checked against the archived CSV.
"""
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENGINE = ROOT.parents[1] / "svrpspd_wdro"
for p in (str(ROOT), str(ENGINE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_r2_snapshots as R  # noqa: E402
import run_lade_appointment_audit as A  # noqa: E402
from core.costs import LastMileCosts  # noqa: E402

PICKUP_DIR = ROOT.parent / "pickcast" / "code" / "data_cache"


class _StubModel:
    standbys = True

    def __init__(self, models, charges):
        self.models, self.charges = models, charges

    def prior_plan(self):
        return tuple(0 for _ in self.models)


def label_of(day):
    return (date(2000, 1, 1) + timedelta(days=int(day))).strftime("%m-%d")


def capture(city, labels=None, real=None, mode="stub", regions=6, horizon=20, capacity="p50"):
    if real is not None:
        mode = "real" if real else mode
    real = mode == "real"
    labels = [("00-00", "99-99")] if labels is None else [(l, l) for l in sorted(labels)]
    cells = []
    state = {"origin": None, "fresh": False, "k": 0, "entries": [], "geo": None, "last": None, "sites": []}
    saved = {k: getattr(R, k) for k in ("reorder_menu_idx", "project", "DispatchMenus", "replay", "region_geometry",
                                          "build_route_options", "reference_certificates", "graph_audit")}
    saved_read, saved_staging = A.read_logs, A.staging
    cache = {}

    def read_logs(path, c="jl"):               # the log is read once per call of capture
        if (path, c) not in cache:
            cache[path, c] = saved_read(path, c)
        return cache[path, c]

    def reorder(jobs, start, planning, epoch, strict):
        if state["fresh"]:
            state["entries"], state["fresh"], state["k"] = [], False, 0
        order, menu = saved["reorder_menu_idx"](jobs, start, planning, epoch, strict)
        if menu:
            state["entries"].append({"order": order, "menu": menu, "start": tuple(start)})
        state["planning"], state["strict"] = planning, strict
        return order, menu

    def project(points, origin):
        state["origin"] = tuple(np.asarray(origin, float))
        return saved["project"](points, origin)

    def staging(menus, fleet):
        state["sites"] = saved_staging(menus, fleet)
        return state["sites"]

    def geometry(jobs, regs, start):
        state["geo"] = saved["region_geometry"](jobs, regs, start)
        return state["geo"]

    def make_model(models, charges):
        state["fresh"] = True
        fleet = (2, 4)[state["k"]]
        state["k"] += 1
        planning = state["planning"]
        day = int(planning // A.MINUTES_PER_DAY)
        region = None
        for r, g in state["geo"].items():
            if np.allclose(g["centre"], state["origin"]):
                region = str(r)
        cell = {"date": label_of(day), "region": region, "hour": int(round((planning - day * 1440) / 60)),
                "strict": int(state["strict"]), "fleet": fleet, "entries": list(state["entries"]),
                "charges": [np.asarray(c, float) for c in charges], "origin": state["origin"],
                "n_options": [len(m) for m in models], "holdouts": None, "sites": list(state["sites"]),
                "opts": ([[(float(o.primary_cost), tuple((float(a), float(b)) for a, b in o.signal.outcomes)) for o in m]
                          for m in models] if mode != "stub" else None)}
        model = (saved["DispatchMenus"](models, charges) if mode != "stub" else _StubModel(models, charges))
        cell["model"] = model if mode != "stub" else None
        cells.append(cell)
        state["last"] = cell
        return model

    def replay(holdouts, charges, plan):
        if real and state["last"] is not None and state["last"]["holdouts"] is None:
            state["last"]["holdouts"] = holdouts
        return saved["replay"](holdouts, charges, plan) if real else 0.0

    def stub_options(route, candidates, pickups, dist, capacity_, costs, samples, **kw):
        n = len(candidates)
        return [None] * n, [None] * n, [None] * n

    A.read_logs, A.staging = read_logs, staging
    R.reorder_menu_idx, R.project, R.region_geometry, R.DispatchMenus, R.replay = reorder, project, geometry, make_model, replay
    if mode == "stub":
        R.build_route_options = stub_options
    if not real:
        R.reference_certificates = lambda model, prior: (0.0, 0.0, 0.0)
        R.graph_audit = lambda model: (0, 0, 0, 0, 0)
    try:
        path = PICKUP_DIR / f"pickup_{city}.csv"
        with tempfile.TemporaryDirectory() as tmp:
            for lo, hi in labels:
                R._run(path, city, Path(tmp) / "o.csv", regions, LastMileCosts(F_standby=0), "cap", "fixed", capacity,
                       "fixed", 2.0, lo, hi, 1, horizon=horizon, no_joint=True)
    finally:
        A.read_logs, A.staging = saved_read, saved_staging
        for k, v in saved.items():
            setattr(R, k, v)
    return cells
