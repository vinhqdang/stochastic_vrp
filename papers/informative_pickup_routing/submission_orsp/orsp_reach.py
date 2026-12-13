"""Reachability and signal covariates (E_ia under the prior-mean and the searched plan) for every cell of the headline run.
Stub-mode capture of orsp_capture.py: geometry, menus, staging and charges are the real ones, so E_ia is exactly the finite
entries of the charge matrix of run_r2_snapshots (charge finite  <=>  b in E_ia)."""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import orsp_capture as C

OUT = C.ROOT / "manuscript_results" / "r10" / "reach_by_cell.csv"
E3 = C.ROOT / "manuscript_results" / "r3" / "e4"


def plan(s):
    return None if not isinstance(s, str) or not s else tuple(int(x) for x in s.split("-"))


def dispatch_value(opts, charges):
    """Stand-alone value of option a: E[(score - cheapest reachable charge)^+] over the signal law (0 if no standby is reachable)."""
    out = np.zeros(len(opts))
    for a, (_, outcomes) in enumerate(opts):
        fee = np.min(charges[a])
        if np.isfinite(fee):
            out[a] = sum(p * max(z - fee, 0.0) for z, p in outcomes)
    return out


def reach_metrics(cell, prior, exact):
    R = [np.isfinite(c) for c in cell["charges"]]          # route -> (option, standby) boolean: b in E_ia
    nb = R[0].shape[1]
    def cover(p):
        u = np.zeros(nb, bool)
        for r, a in zip(R, p):
            u |= r[a]
        return u
    out = {"edges_prior": int(sum(r[a].sum() for r, a in zip(R, prior))),
           "cover_prior": int(cover(prior).sum()),
           "opts_per_route": float(np.mean(cell["n_options"])),
           "any_edge_in_menu": int(any(r.any() for r in R)),
           "edges_all_menu": int(sum(r.any(axis=0).sum() for r in R))}
    dv = [dispatch_value(o, c) for o, c in zip(cell["opts"], cell["charges"])]
    pc = [np.array([o[0] for o in opt]) for opt in cell["opts"]]
    sp = [np.array([max(z for z, _ in o[1]) - min(z for z, _ in o[1]) for o in opt]) for opt in cell["opts"]]
    out.update(dv_prior=float(sum(d[a] for d, a in zip(dv, prior))), pc_prior=float(sum(d[a] for d, a in zip(pc, prior))),
               spread_prior=float(sum(d[a] for d, a in zip(sp, prior))))
    if exact is None:
        out.update(dv_exact=np.nan, pc_exact=np.nan, spread_exact=np.nan,edges_exact=np.nan, cover_exact=np.nan, added=np.nan, lost=np.nan, n_changed=np.nan)
        return out
    ch = [i for i, (p, e) in enumerate(zip(prior, exact)) if p != e]
    out.update(dv_exact=float(sum(d[a] for d, a in zip(dv, exact))), pc_exact=float(sum(d[a] for d, a in zip(pc, exact))),
               spread_exact=float(sum(d[a] for d, a in zip(sp, exact))),
               edges_exact=int(sum(r[a].sum() for r, a in zip(R, exact))), cover_exact=int(cover(exact).sum()),
               added=int(sum((R[i][exact[i]] & ~R[i][prior[i]]).sum() for i in ch)),
               lost=int(sum((R[i][prior[i]] & ~R[i][exact[i]]).sum() for i in ch)), n_changed=len(ch))
    return out


def one_city(code):
    cells = C.capture(code, None, mode="mid")
    d = pd.concat([pd.read_csv(f) for f in sorted(E3.glob(f"h20_{code}_*.csv")) if f.stat().st_size > 0])
    d["region"] = d.region.astype(str)
    d = d.drop_duplicates(["strict_open", "standbys", "date", "region", "plan_hour"]).set_index(
        ["strict_open", "standbys", "date", "region", "plan_hour"])
    rows = []
    for c in cells:
        key = (c["strict"], c["fleet"], c["date"], c["region"], c["hour"])
        if key not in d.index:
            continue
        r = d.loc[key]
        prior, exact = plan(r.prior_plan), plan(r.exact_plan)
        assert len(prior) == len(c["charges"])
        m = reach_metrics(c, prior, exact)
        rows.append({"city_code": code, "strict_open": key[0], "standbys": key[1], "date": key[2], "region": key[3],
                     "plan_hour": key[4], **m})
    return pd.DataFrame(rows)


def build(force=False):
    if OUT.exists() and not force:
        return pd.read_csv(OUT, dtype={"region": str})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with Pool(4) as p:
        df = pd.concat(p.map(one_city, ["jl", "yt", "sh", "hz", "cq"]), ignore_index=True)
    df.to_csv(OUT, index=False)
    return df


if __name__ == "__main__":
    print(build(force="--force" in sys.argv).describe().T)
