"""Five vector PDF figures for the TEMPO revision (papers/tempo/).

Writes, to papers/tempo/figures/:
  fig_map.pdf     zones cut across routes (City HANOI-100-1 on lat/lon;
                  Dethloff CON3-0 on an MDS embedding)
  fig_divvy.pdf   the recorded Divvy data: station map and daily log factors
  fig_main.pdf    forest plot of EB minus route/zone/full by scenario
  fig_async.pdf   EB minus route under reporting delay
  fig_theory.pdf  Theorem 1 bound against simulated regret

Each figure is also saved as a 110-dpi PNG preview in PREVIEW_DIR.
Costs are paired differences in % of the fixed-plan mean cost, with
instance-clustered 95% bootstrap intervals (tempo_pool_tables.boot_ci).

Usage (from svrpspd_wdro/):  python3 scripts/tempo_r1_figs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

_W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_W))
sys.path.insert(0, str(_W / "scripts"))
from tempo_pool_tables import SEED, _matrix, boot_ci  # noqa: E402
from tempo_pool_figs import FAM_PLAIN, FAMS, GRID, INK, STYLE, _style, read  # noqa: E402
from ev.fleet import FleetPlan, parse_instance  # noqa: E402
from ev.pooling import customer_zones  # noqa: E402
from ev.replay import N_HIST_DEFAULT, _weekday_means, load_divvy, mds_coords  # noqa: E402

RES = _W / "results" / "tempo_pool"
import os  # noqa: E402
FIG_DIR = Path(os.environ.get("TEMPO_FIG_DIR", _W.parent / "papers" / "tempo" / "figures"))
PREVIEW_DIR = Path("/tmp/claude-0/-home-user-stochastic-vrp/"
                   "07b66f07-f5cc-595a-be60-c6dd380ef45d/scratchpad/figprev")

plt.rcParams.update({
    "font.size": float(os.environ.get("TEMPO_FONT", 8)),
    "axes.labelsize": float(os.environ.get("TEMPO_FONT", 8)),
    "axes.titlesize": 9,
    "legend.fontsize": 7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

# validated categorical slots (also used for zones in figs 1-2)
ZCOL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
ZMK = ["o", "s", "^", "D"]
FAM_STYLE = {"Dethloff": ("#257de0", "o"), "SalhiNagy": ("#f47230", "s"),
             "City": ("#00b894", "^")}
GREY_ROUTE = "#9a9a9a"

# Dethloff/City/Salhi-Nagy scenario keys in the CSVs and their figure labels.
# 'cvmis' is the 'noise' scenario and 'delfactor' the 'delivery' scenario
# (see scripts/tempo_pool_latex.py).
SCN = [("city", "city"), ("mixed", "mixed"), ("zone", "zone"), ("drift", "drift"),
       ("delfactor", "delivery"), ("heavytail", "heavy tail"), ("cvmis", "noise"),
       ("wrongzone", "wrong zones")]


def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    fig.savefig(PREVIEW_DIR / (Path(name).stem + ".png"), dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG_DIR / name)


def _panel_label(ax, text):
    ax.text(0.02, 0.97, text, transform=ax.transAxes, ha="left", va="top",
            fontsize=9, color=INK)


def _zone_legend(ax_or_fig, handles, **kw):
    return ax_or_fig.legend(handles=handles, frameon=False, **kw)


# ============================================================
# Figure 1: zones cut across routes
# ============================================================


def _route_panel(ax, routes, xy, zone_of, Z, depot):
    for r in routes:
        pts = np.asarray([xy[depot]] + [xy[c] for c in r] + [xy[depot]])
        ax.plot(pts[:, 0], pts[:, 1], color=GREY_ROUTE, lw=0.7, zorder=1)
    for z in range(Z):
        idx = [c for c in zone_of if zone_of[c] == z]
        P = np.asarray([xy[c] for c in idx])
        ax.scatter(P[:, 0], P[:, 1], s=14, color=ZCOL[z], marker=ZMK[z],
                   edgecolors="white", linewidths=0.4, zorder=3)
    ax.scatter([xy[depot][0]], [xy[depot][1]], marker="*", s=90, color="black",
               zorder=4)
    _style(ax)
    ax.grid(False)


def _zones_for(path, label):
    fp = FleetPlan.from_instance(path)
    routes = [r.customers for r in fp.routes]
    D = parse_instance(path)[0]
    cust = sorted(c for r in routes for c in r)
    K = len(routes)
    z = customer_zones(D, cust, K)
    zone_of = {c: int(zz) for c, zz in zip(cust, z)}
    Z = int(z.max()) + 1
    multi = sum(1 for r in routes if len({zone_of[c] for c in r}) > 1)
    print(f"{label}: routes={K} zones={Z} routes_visiting_>1_zone={multi} "
          f"customers={len(cust)}")
    return routes, D, zone_of, Z


def fig_map():
    # (a) City, real lat/lon
    city_path = _W / "data" / "City" / "HANOI-100-1.vrpspd"
    coords = json.loads((_W / "data" / "City" / "HANOI-100-1.coords.json").read_text())
    nodes = coords["nodes"]
    routes, D, zone_of, Z = _zones_for(city_path, "City HANOI-100-1")
    if len(nodes) != D.shape[0]:
        raise ValueError("coords.json node count differs from instance dimension")
    lat = np.array([n[1] for n in nodes])
    lon = np.array([n[2] for n in nodes])
    xy_city = np.column_stack([lon, lat])

    # (b) Dethloff, MDS embedding of all nodes
    dth_path = _W / "data" / "Dethloff" / "CON3-0.vrpspd"
    droutes, Dd, dzone, dZ = _zones_for(dth_path, "Dethloff CON3-0")
    xy_dth = mds_coords(Dd, range(Dd.shape[0]))

    # Web Mercator for the OpenStreetMap basemap; ticks are labelled in degrees.
    R = 6378137.0
    merc = np.column_stack([np.radians(lon) * R, np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * R])

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.2))
    _route_panel(a, routes, merc, zone_of, Z, depot=0)
    a.set_aspect("equal")
    pad = 0.06 * max(np.ptp(merc[:, 0]), np.ptp(merc[:, 1]))
    a.set_xlim(merc[:, 0].min() - pad, merc[:, 0].max() + pad)
    a.set_ylim(merc[:, 1].min() - pad, merc[:, 1].max() + pad)
    import contextily as cx
    import contextily.tile as ct
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    ct.USER_AGENT = "ResearchFigureScript/1.0 (academic figure, one run, low volume)"
    cx.add_basemap(a, source=cx.providers.OpenStreetMap.Mapnik, crs="EPSG:3857",
                   attribution="© OpenStreetMap contributors", attribution_size=5,
                   alpha=0.55, zorder=0)
    a.xaxis.set_major_locator(MaxNLocator(4))
    a.yaxis.set_major_locator(MaxNLocator(4))
    a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{np.degrees(x / R):.2f}"))
    a.yaxis.set_major_formatter(FuncFormatter(
        lambda y, _: f"{np.degrees(2 * np.arctan(np.exp(y / R)) - np.pi / 2):.2f}"))
    a.set_xlabel("longitude")
    a.set_ylabel("latitude")
    _panel_label(a, "(a)")

    _route_panel(b, droutes, xy_dth, dzone, dZ, depot=0)
    b.set_aspect("equal")
    b.set_xticks([])
    b.set_yticks([])
    b.set_xlabel("planar embedding of road/Euclidean distances")
    _panel_label(b, "(b)")

    handles = [Line2D([], [], color=ZCOL[z], marker=ZMK[z], ls="", ms=4,
                      mec="white", mew=0.4, label=f"Zone {z + 1}")
               for z in range(max(Z, dZ))]
    handles += [Line2D([], [], color="black", marker="*", ls="", ms=7, label="Depot"),
                Line2D([], [], color=GREY_ROUTE, lw=0.8, label="Route")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, "fig_map.pdf")


# ============================================================
# Figure 2: recorded data
# ============================================================


def fig_divvy():
    dd = load_divvy()
    lab = KMeans(n_clusters=4, n_init=10, random_state=0).fit(dd.xy).labels_
    PB = _weekday_means(dd, N_HIST_DEFAULT)
    PBd = PB[:, dd.dow]
    C = dd.counts
    city = np.log(C.sum(axis=0) / PBd.sum(axis=0))
    zl = []
    for z in range(4):
        m = lab == z
        zl.append(np.log(C[m].sum(axis=0) / PBd[m].sum(axis=0)))
    dates = pd.to_datetime(dd.dates)
    T = len(dates)
    t_hist_end = dates[N_HIST_DEFAULT - 1] + pd.Timedelta(days=1)

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.8), gridspec_kw={"width_ratios": [1, 1.6]})
    _style(a)
    a.grid(False)
    for z in range(4):
        m = lab == z
        a.scatter(dd.xy[m, 0], dd.xy[m, 1], s=5, color=ZCOL[z], marker=ZMK[z],
                  linewidths=0, label=f"Zone {z + 1}")
    a.set_aspect("equal")
    a.set_xlabel("east (km)")
    a.set_ylabel("north (km)")
    _panel_label(a, "(a)")
    a.legend(loc="lower left", frameon=False, markerscale=1.6, handletextpad=0.2,
             borderaxespad=0.2, ncol=2)

    _style(b)
    b.axvspan(dates[0], t_hist_end, color="#eeeeee", zorder=0, lw=0)
    b.axhline(0, color="#999999", lw=0.6, zorder=1)
    for z in range(4):
        b.plot(dates, zl[z], color=ZCOL[z], lw=0.6, alpha=0.6, zorder=2,
               label=f"Zone {z + 1}")
    b.plot(dates, city, color="black", lw=1.4, zorder=3, label="City")
    yl = b.get_ylim()
    ytop = yl[1] + 0.12 * (yl[1] - yl[0])
    ybot = yl[0] - 0.22 * (ytop - yl[0])
    b.set_ylim(ybot, ytop)
    b.text(dates[N_HIST_DEFAULT // 2], ytop - 0.03 * (ytop - yl[0]), "history",
           ha="center", va="top", fontsize=7, color=INK)
    b.text(dates[N_HIST_DEFAULT + (T - N_HIST_DEFAULT) // 2],
           ytop - 0.03 * (ytop - yl[0]), "replayed days", ha="center", va="top",
           fontsize=7, color=INK)
    b.xaxis.set_major_locator(mdates.MonthLocator())
    b.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    b.set_xlim(dates[0], dates[-1])
    b.set_xlabel(f"date ({dates[0].year})")
    b.set_ylabel("log daily factor")
    _panel_label(b, "(b)")
    b.legend(loc="lower left", frameon=False, ncol=5, handlelength=1.5,
             columnspacing=0.8, bbox_to_anchor=(0.0, 0.0))
    fig.tight_layout()
    _save(fig, "fig_divvy.pdf")


# ============================================================
# Figure 3: forest plot by family and scenario
# ============================================================


def _diff(sub, base, rng):
    M = _matrix(sub, "cost_hier_eb") - _matrix(sub, f"cost_{base}")
    pt, lo, hi = boot_ci(M, rng)
    s = 100.0 / float(sub.cost_fixed.mean())
    return pt * s, lo * s, hi * s


def fig_main():
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 3.4), sharey=True)
    series = [("route", -0.22, "EB − route"), ("zone", 0.0, "EB − zone"),
              ("full", 0.22, "EB − full")]
    handles = []
    for k, (ax, (fam, _)) in enumerate(zip(axes, FAMS)):
        _style(ax)
        d = read(RES / f"{fam}.csv")
        for pol, off, lab in series:
            col, mk = STYLE[pol][1], STYLE[pol][2]
            xs, lo_, hi_, ys = [], [], [], []
            for i, (scn, _) in enumerate(SCN):
                sub = d[d.scenario == scn]
                if sub.empty:
                    raise ValueError(f"{fam}: scenario {scn} missing")
                pt, lo, hi = _diff(sub, pol, rng)
                xs.append(pt)
                lo_.append(lo)
                hi_.append(hi)
                ys.append(i + off)
            xs, lo_, hi_, ys = map(np.asarray, (xs, lo_, hi_, ys))
            h = ax.errorbar(xs, ys, xerr=[xs - lo_, hi_ - xs], fmt=mk, color=col,
                            ms=3.5, elinewidth=1.0, capsize=0, label=lab)
            if k == 0:
                handles.append(h)
        ax.axvline(0, color="#999999", lw=0.6, zorder=0)
        ax.set_yticks(range(len(SCN)))
        ax.set_yticklabels([lab for _, lab in SCN])
        ax.tick_params(axis="y", labelleft=(k == 0))
        ax.set_ylim(len(SCN) - 0.5, -0.5)
        ax.set_title(FAM_PLAIN[fam], fontsize=9, color=INK)
        ax.set_xlabel("EB minus other rule\n(% of fixed cost)")
        ax.grid(True, axis="x", color=GRID, linewidth=0.6)
        ax.grid(False, axis="y")
        _panel_label(ax, f"({'abc'[k]})")
    labels = [h.get_label() for h in handles]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, "fig_main.pdf")


# ============================================================
# Figure 4: reporting delay
# ============================================================


def fig_async():
    rng = np.random.default_rng(SEED)
    tags = [("async0", 0.0), ("async0.1", 0.1), ("async0.25", 0.25)]
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    _style(ax)
    offsets = {"Dethloff": -0.006, "SalhiNagy": 0.0, "City": 0.006}
    for fam, lab in FAMS:
        col, mk = FAM_STYLE[fam]
        xs, pts, los, his = [], [], [], []
        for tag, lat in tags:
            d = read(RES / f"r1_{fam}_{tag}.csv")
            d = d[d.scenario == "mixed"]
            M = _matrix(d, "cost_hier_eb") - _matrix(d, "cost_route")
            pt, lo, hi = boot_ci(M, rng)
            s = 100.0 / float(d.cost_fixed.mean())
            xs.append(lat + offsets[fam])
            pts.append(pt * s)
            los.append(lo * s)
            his.append(hi * s)
        xs, pts, los, his = map(np.asarray, (xs, pts, los, his))
        ax.errorbar(xs, pts, yerr=[pts - los, his - pts], fmt=mk + "-", color=col,
                    ms=4, lw=1.4, elinewidth=1.0, capsize=2, label=FAM_PLAIN[fam])
    ax.axhline(0, color="#999999", lw=0.6, zorder=0)
    ax.set_xticks([t for _, t in tags])
    ax.set_xticklabels(["0", "0.1", "0.25"])
    ax.set_xlim(-0.03, 0.28)
    ax.set_xlabel("reporting delay (fraction of median route duration)")
    ax.set_ylabel("EB minus route (% of fixed cost)")
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    _save(fig, "fig_async.pdf")


# ============================================================
# Figure 5: bound versus simulated regret
# ============================================================


def fig_theory():
    t = read(RES / "theory_check.csv")
    for c in ("regret", "regret_lo", "bound"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t = t[(t.regret_lo > 0) & np.isfinite(t.bound)]
    print(f"theory: {len(t)} rows with regret_lo > 0 and finite bound")
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    _style(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for fam, lab in FAMS:
        s = t[t.family == fam]
        if s.empty:
            continue
        col, mk = FAM_STYLE[fam]
        ax.scatter(s.regret, s.bound, s=12, color=col, marker=mk, linewidths=0,
                   label=FAM_PLAIN[fam], zorder=3)
    x0, x1 = t.regret.min() * 0.6, t.regret.max() * 1.6
    y0 = min(t.bound.min(), x0) * 0.6
    y1 = t.bound.max() * 1.6
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    xs = np.geomspace(x0, x1, 300)
    ax.plot(xs, xs, ls="--", color="#777777", lw=0.8, zorder=1)
    ax.plot(xs, 100 * xs, ls=":", color="#777777", lw=0.8, zorder=1)
    ax.plot(xs, 1000 * xs, ls=":", color="#777777", lw=0.8, zorder=1)
    xr = x1 / 1.6 * 0.95
    for mult, txt, dy in [(1, "bound = regret", 0.6), (100, "100x", 1.0), (1000, "1000x", 1.0)]:
        yv = mult * xr
        if y0 < yv < y1:
            ax.text(xr, yv * dy, " " + txt, fontsize=7, color="#555555", va="center",
                    ha="left", rotation=0)
    ax.set_xlabel("simulated regret")
    ax.set_ylabel("bound of Theorem 1")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    _save(fig, "fig_theory.pdf")


def main():
    fig_map()
    fig_divvy()
    fig_main()
    fig_async()
    fig_theory()


if __name__ == "__main__":
    main()
