"""M4: go/no-go test G1 (data sufficiency).  ``python -m pickcast.g1``

G1 passes iff >= 3 cities each have >= 10 regions with >= 120 days that have both
deliveries and pickups (region-day level).  Counts are reported as found.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data

MIN_DAYS, MIN_REGIONS, MIN_CITIES = 120, 10, 3
OUT_DIR = data.CODE_DIR / "results" / "g1"


def region_table(pk: pd.DataFrame, dl: pd.DataFrame, city: str) -> pd.DataFrame:
    p_cnt = pk.groupby(["region_id", "ds"]).size().rename("n_pickups")
    d_cnt = dl.groupby(["region_id", "ds"]).size().rename("n_deliveries")
    both = pd.concat([d_cnt, p_cnt], axis=1, join="inner").reset_index()
    both = both[(both.n_deliveries > 0) & (both.n_pickups > 0)]
    keys = both[["region_id", "ds"]]
    pa = pk.merge(keys, on=["region_id", "ds"])[["region_id", "aoi_id"]]
    da = dl.merge(keys, on=["region_id", "ds"])[["region_id", "aoi_id"]]
    n_aoi = pd.concat([pa, da]).dropna().groupby("region_id")["aoi_id"].nunique()
    g = both.groupby("region_id")
    out = pd.DataFrame({
        "both_days": g.size(),
        "n_aois": n_aoi,
        "median_deliveries": g["n_deliveries"].median(),
        "median_pickups": g["n_pickups"].median(),
    }).reset_index()
    out.insert(0, "city", city)
    return out.sort_values("both_days", ascending=False).reset_index(drop=True)


def courier_day_overlap(pk: pd.DataFrame, dl: pd.DataFrame) -> dict:
    a = pk[["courier_id", "ds"]].dropna().drop_duplicates()
    b = dl[["courier_id", "ds"]].dropna().drop_duplicates()
    m = a.merge(b, on=["courier_id", "ds"])
    return {"courier_days_overlap": int(len(m)), "couriers_overlap": int(m["courier_id"].nunique()),
            "region_id_shared": int(len(set(pk.region_id.dropna()) & set(dl.region_id.dropna())))}


def run(cities=None, out_dir=OUT_DIR, cache_dir=data.CACHE_DIR, pins_path=data.PINS_PATH):
    cities = cities or data.CITIES
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tabs, city_rows, anomalies = [], [], {}
    for c in cities:
        pk = data.load(c, "pickup", cache_dir, pins_path)
        dl = data.load(c, "delivery", cache_dir, pins_path)
        anomalies[c] = {"pickup": data.audit(pk, "pickup"), "delivery": data.audit(dl, "delivery")}
        rt = region_table(pk, dl, c)
        tabs.append(rt)
        ok = rt[rt.both_days >= MIN_DAYS]
        ov = courier_day_overlap(pk, dl)
        city_rows.append({
            "city": c, "regions_pickup": int(pk.region_id.nunique()),
            "regions_delivery": int(dl.region_id.nunique()),
            "regions_with_both_days": int(len(rt)),
            f"regions_ge_{MIN_DAYS}": int(len(ok)),
            "city_passes": bool(len(ok) >= MIN_REGIONS),
            "both_days_median": float(rt.both_days.median()) if len(rt) else 0.0,
            "both_days_p25": float(rt.both_days.quantile(.25)) if len(rt) else 0.0,
            "both_days_p75": float(rt.both_days.quantile(.75)) if len(rt) else 0.0,
            "both_days_max": int(rt.both_days.max()) if len(rt) else 0,
            **ov,
        })
        print(c, city_rows[-1], flush=True)
        del pk, dl
    regions = pd.concat(tabs, ignore_index=True)
    summ = pd.DataFrame(city_rows)
    n_pass = int(summ.city_passes.sum())
    verdict = n_pass >= MIN_CITIES
    regions.to_csv(out_dir / "g1_regions.csv", index=False)
    summ.to_csv(out_dir / "g1_cities.csv", index=False)
    (out_dir / "g1_anomalies.json").write_text(json.dumps(anomalies, indent=2) + "\n")
    (out_dir / "g1_summary.md").write_text(render(summ, regions, anomalies, verdict, n_pass))
    return summ, regions, verdict


def render(summ, regions, anomalies, verdict, n_pass) -> str:
    L = ["# G1 summary (data sufficiency)", "",
         f"Pass condition: >= {MIN_CITIES} cities with >= {MIN_REGIONS} regions having >= {MIN_DAYS} "
         "days with both deliveries and pickups (region-day level).", "",
         f"**Verdict: {'PASS' if verdict else 'FAIL'}** ({n_pass} of {len(summ)} cities pass).", "",
         "## Per city", "",
         "| city | regions (pickup file) | regions (delivery file) | regions in both files | regions with any both-day | "
         f"regions >= {MIN_DAYS} both-days | city passes | both-days per region: p25 / median / p75 / max | "
         "courier-days in both files | couriers |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summ.itertuples():
        L.append(f"| {r.city} | {r.regions_pickup} | {r.regions_delivery} | {r.region_id_shared} | {r.regions_with_both_days} | "
                 f"{getattr(r, f'regions_ge_{MIN_DAYS}')} | {'yes' if r.city_passes else 'no'} | "
                 f"{r.both_days_p25:.0f} / {r.both_days_median:.0f} / {r.both_days_p75:.0f} / {r.both_days_max} | "
                 f"{r.courier_days_overlap} | {r.couriers_overlap} |")
    L += ["", "## Per region (both-days >= 120 first; full list in g1_regions.csv)", "",
          "| city | region | both-days | AOIs | median deliveries | median pickups |", "|---|---|---|---|---|---|"]
    for r in regions[regions.both_days >= MIN_DAYS].itertuples():
        L.append(f"| {r.city} | {r.region_id} | {r.both_days} | {r.n_aois} | "
                 f"{r.median_deliveries:.0f} | {r.median_pickups:.0f} |")
    L += ["", "## Data anomalies (counts, handled explicitly)", "",
          "Missing times give NaN minutes (and are dropped by the leakage guard and the booked-count rule). "
          "Cross-day = the time's date differs from `ds`; kept with a day offset, never silently shifted.", ""]
    for c, a in anomalies.items():
        for k, v in a.items():
            L.append(f"- {c} {k}: rows {v['rows']}, ds {v['n_ds']}, cross-day accept {v['cross_day_accept']} "
                     f"(before ds {v['accept_before_ds']}, after ds {v['accept_after_ds']}), "
                     f"event cross-day {v['event_cross_day']}, duplicate order_id {v['duplicate_order_id']}, "
                     f"missing key fields {v['missing_key_fields'] or 'none'}, missing times {v['missing_times'] or 'none'}")
    L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cities", nargs="*", default=None)
    a = ap.parse_args()
    summ, _, verdict = run(a.cities)
    print(summ.to_string(index=False))
    print("G1:", "PASS" if verdict else "FAIL")


if __name__ == "__main__":
    main()
