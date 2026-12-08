"""R1-d (ii), E1 workload menus: independent-law screen versus the exact regret under the aligned joint law.

Replicates the E1 `wide` screen (run_phase2_operational.run_setting, base variant, the three response deadlines) and adds, for
every setting, the regret of the prior-mean plan under the day-aligned empirical joint law of the fitted scores
(r1_lib.joint_regret; the aligned law is the one the replay uses to choose its plan).  Columns beyond the E1 file:
joint_regret (exact unless joint_exact=0), route_load_corr (median pairwise correlation of training route loads).
Output: manuscript_results/r1/r1d_e1_<city>.csv
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import run_road_dispatch
from dispatch_bounds import DispatchMenus
from r1_lib import joint_regret
from run_lade_replay import CITIES
from run_operational_replay import evaluate, historical_instances
from run_phase2_operational import DEADLINES, PROFILES, TOL
from run_vrptw_policy_panel import reference_certificates

HERE = Path(__file__).resolve().parent
OUT = HERE / "manuscript_results" / "r1"
FIELDS = ("city", "region", "split", "load", "deadline", "routes", "multioption_routes", "combined_bound", "row_bound",
          "box_bound", "exact_regret", "exact_gap", "indep_certified", "joint_regret", "joint_exact",
          "route_load_corr", "prior_changed_by_aligned")


def main(path, city, regions, profile="wide"):
    engine = HERE.parents[1] / "svrpspd_wdro"
    sys.path.insert(0, str(engine))
    from core.costs import LastMileCosts
    costs = LastMileCosts(F_standby=0)
    width, buffer = PROFILES[profile]
    with (OUT / f"r1d_e1_{city}.csv").open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(FIELDS)
        for inst in historical_instances(path, regions, city, with_points=True):
            totals = np.stack([sum(inst.pickups[j][:inst.samples] for j in route) for route in inst.routes])
            corr = float(np.median(np.corrcoef(totals)[np.triu_indices(len(totals), 1)])) if len(totals) > 1 else float("nan")
            for deadline in DEADLINES:
                run_road_dispatch.STANDBY_PACE = 60 / 25
                extras = {}
                evaluate(inst, costs, deadline, aligned=True, width=width, buffer=buffer, dwell=0, extras=extras)
                model, prior = extras["model"], extras["prior"]
                old, box, combined = reference_certificates(model, prior)
                fitted = model.solve(quantile=True, scenario_limit=4096, time_limit=2)
                regret = model.cost(prior) - fitted.cost
                scores = [np.vstack([t.predicted_saving for t in tr]) for tr in extras["training"]]
                jr, jex, best = joint_regret(model.menus, scores, model.charges, prior, cap=20000)
                w.writerow((city, inst.name, inst.split, inst.load, deadline, len(model.menus),
                            sum(len(m) > 1 for m in model.menus), combined, old, box, regret,
                            fitted.cost - fitted.lower_bound, int(combined <= TOL), jr, int(jex), corr,
                            int(tuple(best) != tuple(prior))))
            stream.flush()
            print(city, inst.name, inst.split, inst.load, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--city", choices=sorted(CITIES), default="jl")
    p.add_argument("--regions", type=int, default=10)
    a = p.parse_args()
    main(HERE.parent / "pickcast" / "code" / "data_cache" / f"pickup_{a.city}.csv", a.city, a.regions)
