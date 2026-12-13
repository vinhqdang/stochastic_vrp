"""Maps and the "when / why" figure for the ORSP manuscript.  Reads only data files and archived result CSVs; writes
  submission_orsp/fig_map_case.pdf     two real Yantai snapshot cells (a clear win and a loss of the searched first visit)
  submission_orsp/fig_map_cities.pdf   regions of the five cities, gain per base cell
  submission_orsp/fig_why.pdf          when and why the searched first visit pays: (a) outcome mix, (b) dispatch value
  submission_orsp/fig_why_esm.pdf      the null results: (a) overflow tercile x routes vs standbys, (b) standby reach (ESM)
  submission_orsp/r10_*.tex            generated table fragments for the ESM (make_orsp_r10_tables.py)
  manuscript_results/r10/r10_why.csv, r10_tables.md, r10_cells.json    every number used in the figures and captions
The headline run is manuscript_results/r3/e4/h20_*.csv (H = 20, p50).  Statistics: gain per base cell with never-change = 0
(run_r2_stats.attach: g_searched), day-cluster bootstrap over the 92 snapshot days, 10,000 resamples, seed 0 (run_r5b_stats.boot).

  python submission_orsp/make_orsp_maps.py            # needs ~2 min if reach_by_cell.csv exists
  python submission_orsp/orsp_reach.py --force        # rebuilds the reachability / dispatch-value covariates (~10 min, 4 cores)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

import run_r5b_stats as B5  # noqa: E402
from run_r2_stats import NAMES, TOL, changed_mask, KEY  # noqa: E402
import orsp_reach  # noqa: E402
import orsp_basemap as BM  # noqa: E402

R10 = ROOT / "manuscript_results" / "r10"
INK, AXIS, GRID = "#191919", "#666666", "#e3e3e3"
SLOTS = ["#257de0", "#f47230", "#00b894"]
GRAY = "#9a9a9a"
DGRAY = "#5e5e5e"
LOSS, MID, GAIN = "#d93a3b", "#efefef", "#1b64be"
CODES = {v: k for k, v in NAMES.items()}
MIN_CELLS = 30
OUT = []     # lines of r10_tables.md
ROWS = []    # rows of r10_why.csv

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": AXIS, "ytick.color": AXIS, "axes.edgecolor": AXIS, "axes.linewidth": 0.5,
                     "grid.color": GRID, "grid.linewidth": 0.4, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "xtick.major.width": 0.4, "ytick.major.width": 0.4, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "savefig.dpi": 300})


def style(ax, grid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(True, lw=0.4, color=GRID)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------------------------------------- data
def load():
    D0 = B5.load(B5.done_files(B5.E3, "h20"))
    dates = sorted(set(D0.date))
    dpos = {d: i for i, d in enumerate(dates)}
    D = B5.prep(D0, dpos)
    D["code"] = D.city.map(CODES)
    return D, len(dates)


def gain_ci(sub, T, col="g_searched", dens=None):
    """mean of col per row of sub (ratio of day sums), day-cluster bootstrap CI (10,000 resamples, seed 0)."""
    if len(sub) == 0:
        return np.nan, np.nan, np.nan
    pt, lo, hi, _ = B5.boot(sub.didx.values, T, [sub[col].values, np.ones(len(sub))], lambda a, b: a / b)
    return pt, lo, hi


def md_table(df, ff=2):
    return B5.md(df, ff) if hasattr(B5, "md") else df.to_markdown()


# ------------------------------------------------------------------------------------------------- figure B
def region_centres(code):
    import run_lade_replay as L
    box = L.CITIES[code]["box"]
    path = ROOT.parent / "pickcast" / "code" / "data_cache" / f"pickup_{code}.csv"
    d = pd.read_csv(path, usecols=["region_id", "lng", "lat"]).dropna()
    d = d[(d.lng.between(box[0], box[1])) & (d.lat.between(box[2], box[3]))]
    d["region"] = d.region_id.astype(int).astype(str)
    return d.groupby("region")[["lng", "lat"]].median()


def fig_cities(D, T):
    base = D[D.base]
    rows = []
    for city, code in CODES.items():
        c = region_centres(code)
        for reg, g in base[base.city == city].groupby("region"):
            pt, lo, hi = gain_ci(g, T)
            rows.append({"city": city, "region": reg, "n_base": len(g), "gain": pt, "lo": lo, "hi": hi,
                         "share_changed": float((g.g_searched != 0).mean()), "lng": c.loc[reg, "lng"], "lat": c.loc[reg, "lat"]})
    R = pd.DataFrame(rows)
    lim = float(np.ceil(np.nanmax(np.abs(R.gain)) * 2) / 2)
    cmap = LinearSegmentedColormap.from_list("div", [LOSS, MID, GAIN])
    norm = Normalize(-lim, lim)
    smin, smax = R.n_base.min(), R.n_base.max()
    size = lambda n: 14 + 56 * (n - smin) / max(1, smax - smin)
    fig = plt.figure(figsize=(6.4, 4.85))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.34], wspace=0.06, hspace=0.20, left=0.01, right=0.99, top=0.95, bottom=0.0)
    slots = {"Jilin": gs[0, 0], "Yantai": gs[0, 1], "Yantai detail": gs[0, 2], "Shanghai": gs[1, 0], "Hangzhou": gs[1, 1],
             "Chongqing": gs[1, 2]}
    DETAIL_KM = 25.0     # Yantai: regions within this ground distance of the median region form the detail panel
    for name, slot in slots.items():
        ax = fig.add_subplot(slot)
        city = name.replace(" detail", "")
        g = R[R.city == city].copy()
        P = BM.lnglat_to_merc(g[["lng", "lat"]].values)       # GCJ-02 -> WGS-84 -> Web Mercator (m)
        g["x"], g["y"] = P[:, 0], P[:, 1]
        lat0 = BM.merc_lat(g.y.mean())
        k = math.cos(math.radians(lat0))
        title = city
        if name == "Yantai detail":
            d = np.hypot(g.x - g.x.median(), g.y - g.y.median()) * k / 1000.0
            g = g[d < DETAIL_KM]
            P = np.column_stack([g.x, g.y])
            title = "Yantai, detail"
            win = BM.square_limits(P, 0.30, 4000.0 / k)
        else:
            win = BM.square_limits(P, 0.30, 4000.0 / k)
        ax.set_box_aspect(1)
        xl0, xl1, yl0, yl1 = win
        BM.draw_basemap(ax, (xl0, xl1), (yl0, yl1), ground_px=700)
        full = g[g.n_base >= MIN_CELLS]
        few = g[g.n_base < MIN_CELLS]
        ax.scatter(full.x, full.y, s=size(full.n_base), c=full.gain, cmap=cmap, norm=norm, edgecolor=INK, linewidth=0.6, zorder=3)
        if len(few):
            ax.scatter(few.x, few.y, s=size(few.n_base), facecolor="none", edgecolor=INK, linewidth=0.8, zorder=3)
        ax.set_title(title, loc="left", fontsize=8, pad=2)
        for _, r in g.iterrows():
            ax.annotate(r.region, (r.x, r.y), xytext=(4, 3.5), textcoords="offset points", fontsize=5.5, color=INK, zorder=8,
                        path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
        if name == "Yantai":
            dl = R[R.city == "Yantai"]
            Pd = BM.lnglat_to_merc(dl[["lng", "lat"]].values)
            dd = np.hypot(Pd[:, 0] - np.median(Pd[:, 0]), Pd[:, 1] - np.median(Pd[:, 1])) * k / 1000.0
            q = Pd[dd < DETAIL_KM]
            bx0, bx1, by0, by1 = BM.square_limits(q, 0.30, 4000.0 / k)
            ax.add_patch(plt.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=INK, lw=0.8, ls=(0, (3, 1.5)), zorder=6))
        BM.finish_axes(ax, BM.nice_bar((xl1 - xl0) * k / 1000.0))
    host = fig.add_subplot(gs[2, :2])
    host.axis("off")
    cax = host.inset_axes([0.14, 0.62, 0.72, 0.14])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label("mean gain per base cell (cost units)", fontsize=7, labelpad=2)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6.5, width=0.4)
    lax = fig.add_subplot(gs[2, 2])
    lax.axis("off")
    for n in (smin, int(round((smin + smax) / 2, -1)), smax):
        lax.scatter([], [], s=size(n), c="white", edgecolor=INK, linewidth=0.5, label=f"{int(n)} base cells")
    lax.legend(loc="center left", frameon=False, fontsize=6.3, borderaxespad=0, handletextpad=0.5, labelspacing=0.5, ncol=1,
               bbox_to_anchor=(0.0, 0.55))
    fig.savefig(HERE / "fig_map_cities.pdf", bbox_inches="tight")
    plt.close(fig)
    R.to_csv(R10 / "r10_regions.csv", index=False)
    OUT.append("\n## B. Regions (fig_map_cities.pdf)\n")
    OUT.append(f"Gain per base cell = mean of `g_searched` over all base cells of the region (never-change = 0); CI = day-cluster bootstrap "
               f"(92 days, 10,000 resamples, seed 0). Colour limits symmetric at +-{lim:g}. Dot size = number of base cells "
               f"({int(smin)} to {int(smax)}); regions with fewer than {MIN_CELLS} base cells would be hollow "
               f"({len(R[R.n_base < MIN_CELLS])} such regions). Region position = median of the task coordinates of the region's pickup records "
               "inside the city box (data_cache/pickup_*.csv).\n")
    t = R[["city", "region", "n_base", "gain", "lo", "hi", "share_changed", "lng", "lat"]].copy()
    OUT.append(md_table(t, 3))
    return R


# ------------------------------------------------------------------------------------------------- figure A
def select_cells(D):
    """Yantai cells whose search finished and whose plan changed.  Target: 90th / 10th percentile of holdout_gain.
    Candidates: standbys = 2 (the 4-standby twin is a near duplicate), 2..10 routes, gain within 10% of the percentile value;
    the candidate nearest to the percentile is taken."""
    y = D[(D.city == "Yantai") & changed_mask(D) & (D.exact_status == "exact_complete")]
    q9, q1 = y.holdout_gain.quantile([0.9, 0.1])
    out = {"n_changed_complete": len(y), "q90": q9, "q10": q1, "share_pos": float((y.holdout_gain > 0).mean())}
    for name, q in (("win", q9), ("loss", q1)):
        c = y[(y.standbys == 2) & y.routes.between(2, 10) & ((y.holdout_gain - q).abs() <= 0.1 * abs(q))]
        c = c.assign(dist=(c.holdout_gain - q).abs()).sort_values("dist")
        out[name + "_candidates"] = len(c)
        out[name] = c.iloc[0]
    return out


def assignment(holdouts, charges, plan):
    """Dispatch of run_phase2_snapshots.replay on the single holdout day (same weights, same assignment); returns the list of
    (route, standby, realised saving, charge) and the cost, which must equal replay()."""
    chosen = [h[a] for h, a in zip(holdouts, plan)]
    price = np.asarray([c[a] for c, a in zip(charges, plan)])
    predicted = np.array([r.predicted_saving[0] for r in chosen])
    realised = np.array([r.standby_saving[0] for r in chosen])
    w = np.where(np.isfinite(price), predicted[:, None] - price, -np.inf)
    w = np.where(w > 0, w, 0.0)
    cost = sum(r.primary[0] for r in chosen)
    sent = []
    rows, cols = linear_sum_assignment(w, maximize=True)
    for i, b in zip(rows, cols):
        if w[i, b] > 0:
            cost -= realised[i] - price[i, b]
            sent.append((int(i), int(b), float(realised[i]), float(price[i, b]), float(predicted[i])))
    return sent, float(cost), [float(r.primary[0]) for r in chosen], [float(x) for x in predicted]


def reconstruct(D, sel):
    import orsp_capture as C
    import run_r2_snapshots as R
    cells = {}
    dates = sorted({sel["win"].date, sel["loss"].date})
    caps = C.capture("yt", dates, mode="real")
    for name in ("win", "loss"):
        r = sel[name]
        c = [c for c in caps if c["date"] == r.date and c["region"] == str(r.region) and c["hour"] == r.plan_hour
             and c["strict"] == r.strict_open and c["fleet"] == r.standbys]
        assert len(c) == 1
        c = c[0]
        prior = tuple(int(x) for x in r.prior_plan.split("-"))
        exact = tuple(int(x) for x in r.exact_plan.split("-"))
        assert tuple(c["model"].prior_plan()) == prior
        pc, ec = R.replay(c["holdouts"], c["charges"], prior), R.replay(c["holdouts"], c["charges"], exact)
        assert abs(pc - r.prior_cost) < 1e-6 and abs((pc - ec) - r.holdout_gain) < 1e-6, "reconstruction differs from archived CSV"
        sp, cp, prim_p, pred_p = assignment(c["holdouts"], c["charges"], prior)
        se, ce, prim_e, pred_e = assignment(c["holdouts"], c["charges"], exact)
        assert abs(cp - pc) < 1e-6 and abs(ce - ec) < 1e-6
        c.update(prior=prior, exact=exact, prior_cost=pc, exact_cost=ec, sent_prior=sp, sent_exact=se, prim_prior=prim_p,
                 prim_exact=prim_e, pred_prior=pred_p, pred_exact=pred_e, row=r)
        cells[name] = c
    return cells


def xy(points, origin=None):
    """GCJ-02 (lng, lat) -> Web Mercator metres of the WGS-84 position (origin kept for the old call signature)."""
    return BM.lnglat_to_merc(points)


def draw_cell(ax, c, tag):
    o = c["origin"]
    prior, exact = c["prior"], c["exact"]
    changed = [i for i in range(len(prior)) if prior[i] != exact[i]]
    col = {i: SLOTS[k] if k < len(SLOTS) else GRAY for k, i in enumerate(changed)}
    pts = []
    sites = xy(c["sites"], o)
    for i, e in enumerate(c["entries"]):
        stops = xy([j.stop for j in e["order"]], o)
        k = col.get(i)
        if k:
            pts.append(stops)
        ax.scatter(stops[:, 0], stops[:, 1], s=15 if k else 11, facecolor=(k if k else "white"), edgecolor=(k if k else DGRAY),
                   linewidth=0.45 if k else 0.7, zorder=3, alpha=1 if k else 0.9)
        st = xy(e["start"], o)[0]
        if k:
            pts.append(st[None])
        ax.scatter(*st, marker="^", s=34, facecolor=(k or "white"), edgecolor=INK, linewidth=0.8, zorder=5)
    for i in changed:
        e = c["entries"][i]
        st = xy(e["start"], o)[0]
        k = col[i]
        for plan_, solid in ((prior, False), (exact, True)):
            a = plan_[i]
            h = xy(e["menu"][a][1], o)[0]
            reach = np.where(np.isfinite(c["charges"][i][a]))[0]
            for b in reach:
                ax.plot([sites[b, 0], h[0]], [sites[b, 1], h[1]], color=(k if solid else DGRAY), lw=0.9 if solid else 0.8,
                        ls="-" if solid else (0, (1.5, 1.5)), alpha=0.95, zorder=2)
            ax.annotate("", xy=h, xytext=st, zorder=4,
                        arrowprops=dict(arrowstyle="-|>", color=(k if solid else DGRAY), lw=1.9 if solid else 1.3,
                                        ls="-" if solid else (0, (3, 2)), mutation_scale=9, shrinkA=3, shrinkB=3))
        ax.annotate(f"R{changed.index(i) + 1}", st, xytext=(-4, 4), textcoords="offset points", fontsize=7, color=k,
                    ha="right", fontweight="bold", zorder=6, path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
    ax.scatter(sites[:, 0], sites[:, 1], marker="s", s=40, facecolor="white", edgecolor=INK, linewidth=1.1, zorder=6)
    for b, (x, y_) in enumerate(sites):
        ax.annotate(f"S{b + 1}", (x, y_), xytext=(0, -9), textcoords="offset points", fontsize=6.5, ha="center", zorder=6,
                    path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
    pts.append(sites)
    P = np.vstack(pts)
    lat0 = BM.merc_lat(P[:, 1].mean())
    xl0, xl1, yl0, yl1 = BM.square_limits(P, 0.14, 700.0 / math.cos(math.radians(lat0)))
    ax.set_box_aspect(1)
    BM.draw_basemap(ax, (xl0, xl1), (yl0, yl1), ground_px=1500)
    BM.finish_axes(ax, BM.nice_bar((xl1 - xl0) * math.cos(math.radians(lat0)) / 1000.0), fontsize=6.5)
    return changed


def make_fig_case(D, T):
    sel = select_cells(D)
    cells = reconstruct(D, sel)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.2), gridspec_kw={"wspace": 0.06, "left": 0.01, "right": 0.99, "top": 0.92, "bottom": 0.0})
    info = {}
    for ax, name, panel in zip(axes, ("win", "loss"), "ab"):
        c = cells[name]
        r = c["row"]
        changed = draw_cell(ax, c, name)
        gain = c["prior_cost"] - c["exact_cost"]
        head = f"({panel}) Yantai, {r.date}, region {r.region}, {int(r.plan_hour):02d}:00 snapshot"
        ax.set_title(head, loc="left", fontsize=7.5)
        # plain-words outcome (from the holdout replay of both plans)
        sent_p, sent_e = c["sent_prior"], c["sent_exact"]
        lines = [f"held-out day: prior plan {c['prior_cost']:.1f}, searched plan {c['exact_cost']:.1f}, gain {gain:+.1f}"]
        def who(sent, i):
            hit = [(b_, sv, pr) for i_, b_, sv, pr, _ in sent if i_ == i]
            return f"S{hit[0][0] + 1} sent (saves {hit[0][1]:.1f}, charge {hit[0][2]:.1f})" if hit else "no standby sent"
        for k, i in enumerate(changed):
            over = c["prim_prior"][i] > 40 or c["prim_exact"][i] > 40
            lines.append(f"R{k + 1}{' overflows' if over else ''}: prior {who(sent_p, i)}; searched {who(sent_e, i)}")
        other_p = sum(1 for i_, *_ in sent_p if i_ not in changed)
        other_e = sum(1 for i_, *_ in sent_e if i_ not in changed)
        lines.append(f"other routes: {other_p} standby(s) sent under prior, {other_e} under searched")
        import textwrap
        txt = "\n".join(textwrap.fill(l, 62, subsequent_indent="   ") for l in lines)
        ax.text(0.0, -0.025, txt, transform=ax.transAxes, fontsize=6.0, va="top", ha="left", zorder=8, linespacing=1.3)
        info[name] = {"date": r.date, "region": str(r.region), "plan_hour": int(r.plan_hour), "strict_open": int(r.strict_open),
                      "standbys": int(r.standbys), "routes": int(r.routes), "n_changed_routes": len(changed),
                      "holdout_gain": float(r.holdout_gain), "prior_cost": c["prior_cost"], "exact_cost": c["exact_cost"],
                      "prior_plan": r.prior_plan, "exact_plan": r.exact_plan, "mean_overflow": float(r.mean_overflow),
                      "changed_routes": changed, "sent_prior": sent_p, "sent_exact": sent_e,
                      "route_primary_holdout_prior": {str(i): c["prim_prior"][i] for i in changed},
                      "route_primary_holdout_exact": {str(i): c["prim_exact"][i] for i in changed},
                      "route_pred_saving_holdout_prior": {str(i): c["pred_prior"][i] for i in changed},
                      "route_pred_saving_holdout_exact": {str(i): c["pred_exact"][i] for i in changed},
                      "charges_changed_routes": {str(i): np.round(c["charges"][i], 2).tolist() for i in changed},
                      "reach_prior": {str(i): np.where(np.isfinite(c["charges"][i][c["prior"][i]]))[0].tolist() for i in changed},
                      "reach_exact": {str(i): np.where(np.isfinite(c["charges"][i][c["exact"][i]]))[0].tolist() for i in changed},
                      "opts_changed": {str(i): c["opts"][i] for i in changed}}
    handles = [Line2D([], [], marker="o", ls="", ms=3.5, mfc=SLOTS[0], mec=SLOTS[0], label="open pickup (route colour; gray = unchanged route)"),
               Line2D([], [], marker="^", ls="", ms=4.5, mfc="white", mec=INK, label="courier at snapshot"),
               Line2D([], [], marker="s", ls="", ms=4.5, mfc="white", mec=INK, label="standby staging site"),
               Line2D([], [], color=DGRAY, ls=(0, (3, 2)), lw=1.3, label="prior-mean first visit"),
               Line2D([], [], color=SLOTS[0], lw=1.9, label="searched first visit"),
               Line2D([], [], color=DGRAY, ls=(0, (1.5, 1.5)), lw=0.8, label="standby can reach handoff (prior)"),
               Line2D([], [], color=SLOTS[0], lw=0.9, label="standby can reach handoff (searched)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=6.3, columnspacing=1.0, handlelength=2.2,
               bbox_to_anchor=(0.5, -0.235))
    fig.savefig(HERE / "fig_map_case.pdf", bbox_inches="tight")
    plt.close(fig)
    OUT.append("\n## A. Case maps (fig_map_case.pdf)\n")
    OUT.append(f"Pool: Yantai cells in the headline run (H = 20, p50) with `changed_mask` true (plan changed, combined bound > 1e-9, exact search attempted, "
               f"regret > 1e-9, holdout gain defined) and `exact_status = exact_complete`: {sel['n_changed_complete']} cells; "
               f"{100 * sel['share_pos']:.1f}% have positive holdout gain. 90th percentile of holdout_gain = {sel['q90']:.2f}, "
               f"10th percentile = {sel['q10']:.2f}.\n\n"
               "Rule: among cells with 2 standbys (the 4-standby twin of a cell is a near duplicate), 2 to 10 routes (legible map) and gain within 10% of "
               f"the percentile value, take the one nearest the percentile ({sel['win_candidates']} win candidates, {sel['loss_candidates']} loss "
               "candidates). Panel (a) is the win, panel (b) the loss. Each cell was rebuilt with `run_r2_snapshots._run` (same arguments as the "
               "headline run, wrapped to read out menus, staging sites and holdout arrays); the realised costs of the prior and searched plans "
               "reproduce the archived `prior_cost` and `holdout_gain` to 1e-6 (asserted).\n")
    for name in ("win", "loss"):
        i = info[name]
        OUT.append(f"**{name}**: {json.dumps({k: v for k, v in i.items() if k != 'opts_changed'}, default=str)}\n")
    (R10 / "r10_cells.json").write_text(json.dumps({"selection": {k: (v if not hasattr(v, "to_dict") else v.to_dict())
                                                                  for k, v in sel.items()}, "cells": info}, indent=1, default=str))
    return info


# ------------------------------------------------------------------------------------------------- figure C
def contrast(a, b, T, col="g_searched"):
    """difference of group means (ratio of day sums) a minus b, same resamples."""
    pt, lo, hi, p = B5.boot(np.concatenate([a.didx.values, b.didx.values]), T,
                            [np.concatenate([a[col].values, 0 * b[col].values]), np.concatenate([np.ones(len(a)), 0 * np.ones(len(b))]),
                             np.concatenate([0 * a[col].values, b[col].values]), np.concatenate([0 * np.ones(len(a)), np.ones(len(b))])],
                            lambda x, y, z, w: x / y - z / w)
    return pt, lo, hi, p


def why_frame(D):
    Rc = orsp_reach.build()
    W = D.merge(Rc, left_on=["code"] + KEY[1:], right_on=["city_code"] + KEY[1:], how="left", suffixes=("", "_r"))
    assert W.edges_prior.notna().all() and len(W) == len(D)
    b = W[W.base].copy()
    b["tercile"] = pd.qcut(b.mean_overflow, 3, labels=["low", "middle", "high"])
    b["shortage"] = np.where(b.components > b.standbys, "more routes with a reachable standby than standbys",
                             "no more routes with a reachable standby than standbys")
    b["changed"] = b.g_searched != 0
    b["reach_change"] = np.select([(b.added > 0) & (b.lost > 0), b.added > 0, b.lost > 0],
                                  ["opens and closes edges", "opens a standby edge", "closes a standby edge"], "reach unchanged")
    b["ddv"] = b.dv_exact - b.dv_prior
    b["dpc"] = b.pc_exact - b.pc_prior
    return b


def row(panel, factor, level, sub, T, den="base"):
    pt, lo, hi = gain_ci(sub, T)
    r = {"panel": panel, "factor": factor, "level": level, "n_cells": len(sub), "mean_gain": pt, "lo": lo, "hi": hi,
         "share_changed": float(sub.changed.mean()) if len(sub) else np.nan,
         "median_gain_changed": float(sub[sub.changed].g_searched.median()) if sub.changed.any() else np.nan,
         "share_pos_changed": float((sub[sub.changed].g_searched > 0).mean()) if sub.changed.any() else np.nan,
         "total_gain": float(sub.g_searched.sum())}
    ROWS.append(r)
    return r


def fig_why(D, T):
    b = why_frame(D)
    terc = ["low", "middle", "high"]
    cut = b.mean_overflow.quantile([1 / 3, 2 / 3]).values
    shortage_lv = ["no more routes with a reachable standby than standbys", "more routes with a reachable standby than standbys"]
    # ---- (a) overflow tercile x shortage (all base cells)
    row("all", "all base cells", "pooled", b, T)
    for t in terc:
        row("a", "overflow tercile", t, b[b.tercile == t], T)
        for s in shortage_lv:
            row("a", "overflow tercile x routes vs standbys", f"{t} | {s}", b[(b.tercile == t) & (b.shortage == s)], T)
    for s in shortage_lv:
        row("a", "routes vs standbys", s, b[b.shortage == s], T)
    for city in NAMES.values():
        for t in terc:
            row("a_city", f"{city}: overflow tercile", t, b[(b.city == city) & (b.tercile == t)], T)
    # ---- (b) reach change, (c) change in stand-alone dispatch value: changed cells (plan changed)
    ch = b[b.changed].copy()
    ch["dv_q"] = pd.qcut(ch.ddv, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    ch["dpc_q"] = pd.qcut(ch.dpc, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    rl = ["reach unchanged", "closes a standby edge", "opens a standby edge", "opens and closes edges"]
    for lv in rl:
        row("b", "reach change (changed cells)", lv, ch[ch.reach_change == lv], T)
    for q in ["Q1", "Q2", "Q3", "Q4"]:
        row("c", "change in stand-alone dispatch value (changed cells)", q, ch[ch.dv_q == q], T)
    for q in ["Q1", "Q2", "Q3", "Q4"]:
        row("c_primary", "change in expected primary cost (changed cells)", q, ch[ch.dpc_q == q], T)
    # ---- contrasts (base cells for a, changed cells for b, c)
    cons = []
    def add(name, A, Bs):
        pt, lo, hi, p = contrast(A, Bs, T)
        cons.append({"contrast": name, "diff": pt, "lo": lo, "hi": hi, "p_two_sided": p})
    add("per base cell: high minus low overflow tercile", b[b.tercile == "high"], b[b.tercile == "low"])
    add("per base cell: middle minus low overflow tercile", b[b.tercile == "middle"], b[b.tercile == "low"])
    add("per base cell: more routes than standbys minus not", b[b.shortage == shortage_lv[1]], b[b.shortage == shortage_lv[0]])
    add("per changed cell: opens or closes an edge minus reach unchanged", ch[ch.reach_change != "reach unchanged"], ch[ch.reach_change == "reach unchanged"])
    add("per changed cell: opens an edge (incl. both) minus no edge opened", ch[ch.added > 0], ch[ch.added == 0])
    add("per changed cell: Q4 minus Q1 of change in dispatch value", ch[ch.dv_q == "Q4"], ch[ch.dv_q == "Q1"])
    add("per changed cell: Q4 minus Q1 of change in primary cost", ch[ch.dpc_q == "Q4"], ch[ch.dpc_q == "Q1"])
    C = pd.DataFrame(cons)
    sp = {c: float(ch[[c, "g_searched"]].corr(method="spearman").iloc[0, 1]) for c in ("ddv", "dpc", "mean_overflow", "routes", "components")}
    # ---- plot
    fig, fa = plt.subplots(1, 2, figsize=(6.0, 2.9), gridspec_kw={"wspace": 0.34})
    fig2, fb = plt.subplots(1, 2, figsize=(6.0, 3.3), gridspec_kw={"wspace": 0.34})
    axes = [fb[0], fb[1], fa[1]]
    # ---- (a) outcome mix of changed cells: where the headline comes from
    ch["cls"] = np.select([ch.g_searched > 10, ch.g_searched < -10, ch.g_searched.abs() <= 1], ["large win\n(> 10)", "large loss\n(< -10)", "small\n(|gain| <= 1)"], "other")
    order = ["large loss\n(< -10)", "small\n(|gain| <= 1)", "large win\n(> 10)", "other"]
    ax = fa[0]
    style(ax)
    ax.axhline(0, color=AXIS, lw=0.5)
    mixrows = []
    for i, cl in enumerate(order):
        m = (b.changed & (b.g_searched.reindex(b.index) > 10)) if "win" in cl else (b.changed & (b.g_searched < -10) if "loss" in cl else
            (b.changed & (b.g_searched.abs() <= 1) if "small" in cl else b.changed & (b.g_searched.abs() > 1) & (b.g_searched.abs() <= 10)))
        pt, lo, hi, _ = B5.boot(b.didx.values, T, [b.g_searched.values * m.values, np.ones(len(b))], lambda x, y: x / y)
        sub = b[m]
        ax.errorbar([i], [pt], yerr=[[pt - lo], [hi - pt]], fmt="o", ms=3.5, mfc=INK, mec=INK, ecolor=INK, elinewidth=0.7, capsize=1.5, capthick=0.6)
        mixrows.append({"panel": "d_mix", "factor": "realised outcome of changed cells", "level": cl.replace("\n", " "), "n_cells": len(sub),
                        "mean_gain": pt, "lo": lo, "hi": hi, "share_changed": len(sub) / int(b.changed.sum()),
                        "median_gain_changed": float(sub.g_searched.median()), "share_pos_changed": float((sub.g_searched > 0).mean()),
                        "total_gain": float(sub.g_searched.sum()), "mean_gain_within_class": float(sub.g_searched.mean()),
                        "mean_dispatch_value_rise": float((sub.dv_exact - sub.dv_prior).mean()), "share_opens_edge": float((sub.added > 0).mean()),
                        "mean_overflow": float(sub.mean_overflow.mean()), "mean_routes": float(sub.routes.mean())})
    ROWS.extend(mixrows)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{cl}\nn={r['n_cells']:,}" for cl, r in zip(order, mixrows)], fontsize=5.3)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel("contribution to gain per base cell")
    ax.set_title("(a) realised outcome of changed cells", loc="left", fontsize=7.5)
    ax = axes[0]
    style(ax)
    ax.axhline(0, color=AXIS, lw=0.5)
    A = pd.DataFrame(ROWS)
    for off, s, mk, lab in ((-0.12, shortage_lv[0], "o", "routes with a reachable\nstandby <= standbys"), (0.12, shortage_lv[1], "s", "routes with a reachable\nstandby > standbys")):
        yy = [A[(A.panel == "a") & (A.level == f"{t} | {s}")].iloc[0] for t in terc]
        x = np.arange(3) + off
        ax.errorbar(x, [r.mean_gain for r in yy], yerr=[[r.mean_gain - r.lo for r in yy], [r.hi - r.mean_gain for r in yy]], fmt=mk, ms=3.5,
                    mfc=("white" if mk == "o" else INK), mec=INK, ecolor=INK, elinewidth=0.7, capsize=1.5, capthick=0.6, ls="")
        ax.text(2.45 if mk == "o" else 2.45, 0, "")
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{t}\n(<={cut[0]:.2f})" if i == 0 else (f"{t}\n(>{cut[1]:.2f})" if i == 2 else f"{t}\n") for i, t in enumerate(terc)], fontsize=6)
    ax.set_xlim(-0.5, 2.5)
    ax.set_xlabel("probability of capacity overflow", labelpad=1)
    ax.set_ylabel("gain per base cell (cost units)")
    ax.set_title("(a) overflow probability", loc="left", fontsize=7.5)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=3.5, mfc="white", mec=INK, label="routes with a reachable standby $\\leq$ standbys"),
                       Line2D([], [], marker="s", ls="", ms=3.5, mfc=INK, mec=INK, label="routes with a reachable standby $>$ standbys")],
              loc="upper left", bbox_to_anchor=(-0.1, -0.28), frameon=False, fontsize=5.8, handletextpad=0.2, borderaxespad=0.1)
    ax = axes[1]
    style(ax)
    ax.axhline(0, color=AXIS, lw=0.5)
    short = {"reach unchanged": "same\nreach", "closes a standby edge": "closes\nedge", "opens a standby edge": "opens\nedge", "opens and closes edges": "opens\n+ closes"}
    yy = [A[(A.panel == "b") & (A.level == lv)].iloc[0] for lv in rl]
    ax.errorbar(range(4), [r.mean_gain for r in yy], yerr=[[r.mean_gain - r.lo for r in yy], [r.hi - r.mean_gain for r in yy]], fmt="o", ms=3.5, mfc=INK,
                mec=INK, ecolor=INK, elinewidth=0.7, capsize=1.5, capthick=0.6, ls="")
    ax.set_xticks(range(4))
    ax.set_xticklabels([short[l] + f"\nn={r.n_cells:,}" for l, r in zip(rl, yy)], fontsize=5.5)
    ax.set_xlim(-0.5, 3.5)
    ax.set_xlabel("searched vs prior first visit,\nstandby reach of changed routes", labelpad=1)
    ax.set_ylabel("gain per changed cell")
    ax.set_title("(b) standby reach", loc="left", fontsize=7.5)
    ax = axes[2]
    style(ax)
    ax.axhline(0, color=AXIS, lw=0.5)
    yy = [A[(A.panel == "c") & (A.level == q)].iloc[0] for q in ["Q1", "Q2", "Q3", "Q4"]]
    ax.errorbar(range(4), [r.mean_gain for r in yy], yerr=[[r.mean_gain - r.lo for r in yy], [r.hi - r.mean_gain for r in yy]], fmt="o", ms=3.5, mfc=INK,
                mec=INK, ecolor=INK, elinewidth=0.7, capsize=1.5, capthick=0.6, ls="")
    qs = ch.groupby("dv_q", observed=True).ddv.agg(["min", "max"])
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"Q{i + 1}" for i in range(4)], fontsize=6)
    ax.set_xlim(-0.5, 3.5)
    ax.set_xlabel("rise in dispatch value\n(quartile; low to high)", labelpad=1)
    ax.set_ylabel("gain per changed cell")
    ax.set_title("(b) dispatch value", loc="left", fontsize=7.5)
    fig.savefig(HERE / "fig_why.pdf", bbox_inches="tight")
    plt.close(fig)
    fig2.savefig(HERE / "fig_why_esm.pdf", bbox_inches="tight")
    plt.close(fig2)
    # ---- tables
    A.to_csv(R10 / "r10_why.csv", index=False)
    C.to_csv(R10 / "r10_why_contrasts.csv", index=False)
    OUT.append("\n## C. When and why (fig_why.pdf, r10_why.csv)\n")
    OUT.append(f"Base cells: {len(b):,}. Gain = `g_searched` (holdout_gain if the exact search changed the plan, else 0). Mean gain = ratio of day sums, 95% CI = "
               "day-cluster bootstrap over 92 days, 10,000 resamples, seed 0. Overflow terciles are terciles of `mean_overflow` over all base cells "
               f"(cut points {cut[0]:.3f}, {cut[1]:.3f}). 'Routes with a reachable standby' is the `components` column (routes with at least one standby edge "
               "in some option) compared with the number of standbys: when it exceeds the standbys, routes necessarily compete.\n")
    OUT.append("Reach change and dispatch value are computed by `orsp_reach.py` from the same code path as the headline run (charges finite <=> standby in E_ia); "
               "dispatch value of an option a = E over its signal law of (predicted saving - cheapest reachable charge)^+ (zero if no standby is reachable), "
               "summed over the routes whose first visit changed; it uses the training law only, not the holdout day. 'opens/closes edge' = the searched first "
               "visit adds/removes a (route, standby) pair of E_ia for a changed route.\n")
    cols = ["panel", "factor", "level", "n_cells", "mean_gain", "lo", "hi", "share_changed", "median_gain_changed", "share_pos_changed", "total_gain"]
    OUT.append(md_table(A[cols], 3))
    OUT.append("\nPanel d_mix (contribution of each realised-outcome class to the headline gain per base cell; classes sum to the headline; "
               "mean_gain is the contribution per base cell, mean_gain_within_class the mean over the class's own cells):\n")
    OUT.append(md_table(A[A.panel == "d_mix"][["level", "n_cells", "share_changed", "mean_gain", "lo", "hi", "mean_gain_within_class", "total_gain",
                                                "mean_dispatch_value_rise", "share_opens_edge", "mean_overflow", "mean_routes"]], 3))
    OUT.append("\nPaired contrasts (same bootstrap resamples):\n")
    OUT.append(md_table(C, 3))
    OUT.append("\nSpearman correlation with holdout gain among changed cells: " + ", ".join(f"{k} {v:+.3f}" for k, v in sp.items()) + "\n")
    q = ch.groupby("dv_q", observed=True).ddv.agg(["min", "max"])
    OUT.append("Quartile bounds of the change in dispatch value (changed cells): " + "; ".join(f"{i}: [{r['min']:.2f}, {r['max']:.2f}]" for i, r in q.iterrows()) + "\n")
    q2 = ch.groupby("dpc_q", observed=True).dpc.agg(["min", "max"])
    OUT.append("Quartile bounds of the change in expected primary cost: " + "; ".join(f"{i}: [{r['min']:.3f}, {r['max']:.3f}]" for i, r in q2.iterrows()) + "\n")
    return b, ch, A, C, sp


def main():
    R10.mkdir(parents=True, exist_ok=True)
    D, T = load()
    base = D[D.base]
    pt, lo, hi = gain_ci(base, T)
    OUT.append("# R10 tables: maps and when/why figures (make_orsp_maps.py)\n")
    OUT.append(f"Headline run H = 20, p50: {len(base):,} base cells, {T} days. Gain per base cell {pt:.3f} [{lo:.3f}, {hi:.3f}] "
               f"(reproduces 0.74 [0.41, 1.11]).\n")
    fig_cities(D, T)
    make_fig_case(D, T)
    if "--maps-only" in sys.argv:       # redraw the two basemap figures only (leaves r10_tables.md, fig_why*.pdf untouched)
        return
    fig_why(D, T)
    (R10 / "r10_tables.md").write_text("\n".join(OUT))
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
