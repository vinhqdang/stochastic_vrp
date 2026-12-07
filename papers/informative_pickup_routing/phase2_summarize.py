"""Phase 2: aggregate E1-E3 outputs into manuscript_results/phase2/tables/*.csv and markdown for PHASE2_RESULTS.md."""

import glob
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "manuscript_results"
P2 = RES / "phase2"
OUT = P2 / "tables"
CITIES = ("jl", "yt", "sh", "hz", "cq")
NAMES = {"jl": "Jilin", "yt": "Yantai", "sh": "Shanghai", "hz": "Hangzhou", "cq": "Chongqing"}
TOL = 1e-9
PROFILES = {"tight": "Tight", "wide": "Earlier opening", "buffered": "Shifted"}


def md(frame, floatfmt=".3f"):
    cols = list(frame.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in frame.iterrows():
        cells = [(f"{v:{floatfmt}}" if isinstance(v, (float, np.floating)) else str(v)) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def audit_file(city):
    return RES / "appointment_lade.csv" if city == "jl" else P2 / "e1" / f"appointment_{city}.csv"


def operational_file(city, profile):
    return RES / f"operational_lade_{profile}.csv" if city == "jl" else P2 / "e1" / f"operational_{city}_{profile}.csv"


def dispatch_file(city):
    return RES / "lade_dispatch.txt" if city == "jl" else P2 / "e1" / f"lade_dispatch_{city}.txt"


def screen_file(city, profile):
    name = f"oper_sens_{city}_{profile}.csv" if profile != "wide" else None
    path = P2 / "e2" / name if name else P2 / "e1" / f"screen_{city}_wide.csv"
    return path


def e1_audit():
    rows, conc = [], []
    for city in CITIES:
        f = audit_file(city)
        if not f.exists():
            continue
        d = pd.read_csv(f)
        d["new"] = d.adds_edge > 0
        d["flex"] = d.nominal_flexible > 0
        d["joint"] = d.new & (d.distinct_original_neighborhoods >= 2) & (d.union_deficiency > 0)
        one = d[(d.strict_open == 0) & (d.response == 8) & (d.standbys == 2)]
        snap = len(one)
        regiondays = one[["date", "region"]].drop_duplicates().shape[0]
        # occurrences are repeated across response/fleet rows; take one design/config
        occ = d[(d.response == 8) & (d.standbys == 2)]
        both = occ[occ.strict_open == 1]
        base = {"city": NAMES[city], "region_days": regiondays, "snapshots": snap,
                "couriers_ge2_pending": int(occ[occ.strict_open == 0].couriers_with_pending.sum()),
                "missing_position": int(occ[occ.strict_open == 0].missing_recent_position.sum()),
                "pending_tasks": int(occ[occ.strict_open == 0].pending_tasks.sum()),
                "picked_before_opening": int(occ[occ.strict_open == 0].early_observed.sum())}
        for strict, label in ((0, "CO"), (1, "BE")):
            sub = d[d.strict_open == strict]
            base[f"flex_{label}"] = int(sub[(sub.response == 8) & (sub.standbys == 2)].flex.sum())
            for resp, fleet in ((8, 2), (8, 4), (15, 2), (15, 4)):
                s = sub[(sub.response == resp) & (sub.standbys == fleet)]
                base[f"new_{label}_{resp}_{fleet}"] = int(s.new.sum())
                base[f"joint_{label}_{resp}_{fleet}"] = int(s.joint.sum())
        rows.append(base)
        s = d[(d.strict_open == 1) & d.joint & (d.response == 8) & (d.standbys == 4)]
        total_joint = len(s)
        conc.append({"city": NAMES[city], "joint_BE_8_4": total_joint,
                     "region_days_with_joint": s[["date", "region"]].drop_duplicates().shape[0],
                     "top_region_share": (s.region.value_counts().iloc[0] / total_joint) if total_joint else np.nan,
                     "regions_with_joint": s.region.nunique()})
    return pd.DataFrame(rows), pd.DataFrame(conc)


def operational_gains():
    rows = []
    for city in CITIES:
        for profile in PROFILES:
            f = operational_file(city, profile)
            if not f.exists():
                continue
            d = pd.read_csv(f)
            g = d.geographic_gain_cost
            rows.append({"city": NAMES[city], "profile": PROFILES[profile], "settings": len(d),
                         "cost": g.mean(), "returns_per100": d.geographic_gain_emergency_returns.mean() * 100,
                         "late_per100": d.geographic_gain_late_stops.mean() * 100,
                         "wins": int((g > TOL).sum()), "losses": int((g < -TOL).sum()),
                         "info_pos": int((d.prior_gain_cost > TOL).sum()), "info_neg": int((d.prior_gain_cost < -TOL).sum()),
                         "has_new_edge": int(d.has_new_edge.sum()), "new_edge_used_settings": int((d.new_edge_days > 0).sum()),
                         "access_pos": int((d.fixed_visits_blocked_gain_cost > TOL).sum())})
    return pd.DataFrame(rows)


def screen_table(frame):
    """Per (axis,value): certified shares, improvable counts, holdout signs."""
    out = []
    for (axis, value), d in frame.groupby(["axis", "value"], sort=False):
        out.append({"axis": axis, "value": value, "settings": len(d),
                    "multioption": int((d.multioption_routes > 0).sum()),
                    "row": int((d.row_bound <= TOL).sum()), "box": int((d.box_bound <= TOL).sum()),
                    "combined": int((d.combined_bound <= TOL).sum()),
                    "exact_zero": int((d.exact_regret <= TOL).sum()),
                    "improvable": int((d.exact_regret > TOL).sum()),
                    "unfinished": int((d.exact_gap > 1e-6).sum()),
                    "has_new_edge": int(d.has_new_edge.sum()), "pos_new_edge": int(d.has_positive_new_edge.sum()),
                    "edge_used": int((d.new_edge_days > 0).sum()),
                    "prior_pos": int((d.prior_gain > TOL).sum()), "prior_neg": int((d.prior_gain < -TOL).sum()),
                    "sound": bool((d.exact_regret <= d.combined_bound + 1e-6).all())})
    r = pd.DataFrame(out)
    r["cert_share"] = r.combined / r.settings
    return r


def e1_screen():
    rows = []
    for city in CITIES:
        for profile in PROFILES:
            f = screen_file(city, profile)
            if not f.exists():
                continue
            d = pd.read_csv(f)
            d = d[d.axis == "base"]
            t = screen_table(d)
            t.insert(0, "profile", PROFILES[profile])
            t.insert(0, "city", NAMES[city])
            rows.append(t.drop(columns=["axis", "value"]))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def e1_dispatch():
    rows = []
    for city in CITIES:
        f = dispatch_file(city)
        if not f.exists():
            continue
        lines = f.read_text().splitlines()
        region = lines[0].split()[1].rstrip(":")
        data = []
        for line in lines[2:]:
            p = line.split()
            if len(p) == 9 and p[0][:2].isdigit() and not line.startswith("Split"):
                data.append([float(x) for x in p[3:]])
        a = np.asarray(data)
        # columns: minutes? Header: Holdout Capacity Fee Minutes IndependentGain AlignedGain AccessGain Pos Weeks
        ind, ali, acc = a[:, 1], a[:, 2], a[:, 3]
        rows.append({"city": NAMES[city], "top_region": region, "settings": len(a),
                     "aligned_pos": int((ali > TOL).sum()), "aligned_neg": int((ali < -TOL).sum()),
                     "aligned_zero": int((abs(ali) <= TOL).sum()), "access_pos": int((acc > TOL).sum()),
                     "indep_equals_aligned": bool(np.allclose(ind, ali))})
    return pd.DataFrame(rows)


def e2_audit():
    frames = []
    for city in CITIES:
        f = P2 / "e2" / f"audit_sens_{city}.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames)
    d["value"] = d.value.astype(str)
    rows = []
    for (city, axis, value), g in d.groupby(["city", "axis", "value"], sort=False):
        rows.append({"city": NAMES[city], "axis": axis, "value": value, "cells": len(g),
                     "new_edge": int(g.new_edge.sum()), "joint": int(g.joint.sum()),
                     "any_reach_snapshots": int(g.any_reach.sum())})
    return pd.DataFrame(rows)


def e2_operational(profile):
    rows = []
    for city in CITIES:
        f = P2 / "e2" / f"oper_sens_{city}_{profile}.csv"
        if f.exists():
            t = screen_table(pd.read_csv(f))
            t.insert(0, "city", NAMES[city])
            rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def e2_panel():
    frames = [pd.read_csv(f) for f in sorted(glob.glob(str(P2 / "e2" / "panel_sens_*.csv")))]
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames)
    d["value"] = d.value.astype(str)
    rows = []
    for (axis, value), g in d.groupby(["axis", "value"], sort=False):
        rows.append({"axis": axis, "value": value, "settings": len(g),
                     "access": int((g.positive_new_edge > 0).sum()),
                     "row": int((g.row_bound <= TOL).sum()), "box": int((g.box_bound <= TOL).sum()),
                     "combined": int((g.combined_bound <= TOL).sum()),
                     "exact_zero": int((g.exact_regret <= TOL).sum()),
                     "improvable": int((g.exact_regret > TOL).sum()),
                     "unfinished": int((g.exact_status == "unfinished").sum()),
                     "skipped": int((g.exact_status == "skipped").sum()),
                     "sound": bool((g.exact_regret.dropna() <= g.combined_bound[g.exact_regret.notna()] + 1e-6).all())})
    r = pd.DataFrame(rows)
    r["cert_share"] = r.combined / r.settings
    return r


def e3():
    frames = []
    for city in CITIES:
        f = P2 / "e3" / f"calibration_{city}.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
    if not frames:
        return pd.DataFrame(), pd.DataFrame()
    d = pd.concat(frames)
    d["name"] = d.city.map(NAMES)
    rows = []
    for (city, unit), g in d.groupby(["name", "unit"], sort=False):
        w = g.n_units * g.test_days  # weight by holdout observations
        pit = g[[f"pit{i}" for i in range(10)]].sum().to_numpy().astype(float)
        share = pit / pit.sum()
        rows.append({"city": city, "unit": unit, "series": int(g.n_units.sum()),
                     "coverage80": np.average(g.coverage80, weights=w), "insample80": np.average(g.insample80, weights=w),
                     "coverage90": np.average(g.coverage90, weights=w), "insample90": np.average(g.insample90, weights=w),
                     "level_ratio": np.average(g.level_ratio, weights=g.n_units),
                     "pit_low_decile": share[0], "pit_high_decile": share[-1], "pit_outer_20pct": share[0] + share[-1]})
    return pd.DataFrame(rows), d


def e4():
    rows = []
    for city in CITIES:
        files = sorted((P2 / "e4").glob(f"snapshots_{city}*.csv"))
        parts = [pd.read_csv(f, on_bad_lines="skip") for f in files if f.stat().st_size > 0]
        if not parts:
            continue
        d = pd.concat(parts).drop_duplicates(["strict_open", "standbys", "date", "region", "plan_hour"])
        for (strict, fleet), g in d.groupby(["strict_open", "standbys"]):
            multi = g[g.multioption > 0]
            unc = multi[multi.combined_bound > TOL]
            ex = unc[unc.exact_status.isin(["exact_complete", "exact_unfinished"])]
            imp = ex[ex.exact_regret > TOL]
            hold = imp[imp.plan_changed == 1].holdout_gain.dropna()
            rows.append({"city": NAMES[city], "design": "Both ends" if strict else "Closing only", "standbys": fleet,
                         "snapshots_with_routes": len(g), "with_multioption": len(multi),
                         "row_cert": int((multi.row_bound <= TOL).sum()), "box_cert": int((multi.box_bound <= TOL).sum()),
                         "combined_cert": len(multi) - len(unc),
                         "cert_share": (len(multi) - len(unc)) / len(multi) if len(multi) else np.nan,
                         "uncertified": len(unc), "exact_skipped": int((unc.exact_status == "skipped").sum()),
                         "exact_unfinished": int((unc.exact_status == "exact_unfinished").sum()),
                         "improvable": len(imp), "mean_fitted_regret": imp.exact_regret.mean() if len(imp) else np.nan,
                         "max_fitted_regret": imp.exact_regret.max() if len(imp) else np.nan,
                         "holdout_changed": len(hold), "holdout_pos": int((hold > TOL).sum()),
                         "holdout_neg": int((hold < -TOL).sum()),
                         "holdout_mean_gain": hold.mean() if len(hold) else np.nan,
                         "sound": bool((ex.exact_regret <= ex.combined_bound + 1e-6).all())})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {}
    a, conc = e1_audit()
    tables["e1_audit"], tables["e1_audit_concentration"] = a, conc
    tables["e1_operational_gains"] = operational_gains()
    tables["e1_screen"] = e1_screen()
    tables["e1_dispatch"] = e1_dispatch()
    tables["e2_audit"] = e2_audit()
    for p in ("tight", "buffered"):
        tables[f"e2_operational_{p}"] = e2_operational(p)
    tables["e2_panel"] = e2_panel()
    tables["e3_calibration"], _ = e3()
    tables["e4_snapshots"] = e4()
    text = []
    for name, frame in tables.items():
        if frame is not None and len(frame):
            frame.to_csv(OUT / f"{name}.csv", index=False)
            text.append(f"### {name}\n\n{md(frame)}\n")
    (OUT / "tables.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
