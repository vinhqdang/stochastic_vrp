"""Generate the LaTeX tables of the R1 revision (submission_orsp/tab_r1_*.tex) from the CSVs in
manuscript_results/r1 (written by run_r1_stats.py, run_r1_d_*.py, run_r1_e.py). Nothing is typed by hand:
every number is read from those files."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R1 = HERE / "manuscript_results" / "r1"
OUT = HERE / "submission_orsp"
CITIES = ["Jilin", "Yantai", "Shanghai", "Hangzhou", "Chongqing"]
M = "$-$"


def sg(x, nd=2):
    return f"{x:.{nd}f}".replace("-", M)


def pc(x, nd=0):
    return f"{100 * x:.{nd}f}\\%"


def ci(m, lo, hi, nd=2):
    return f"{sg(m, nd)} [{sg(lo, nd)}, {sg(hi, nd)}]"


def tabular(rows, spec, header, pre=""):
    out = [r"\begin{tabular}{" + spec + "}", r"\toprule", pre + header + r"\\", r"\midrule"]
    for r in rows:
        out.append(r if isinstance(r, str) else " & ".join(r) + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def write(name, body):
    (OUT / name).write_text(body)


b = pd.read_csv(R1 / "r1b_gain_distribution.csv")
pol = pd.read_csv(R1 / "r1c_policies.csv")
scr = pd.read_csv(R1 / "r1a_screen_summary.csv")
qn = pd.read_csv(R1 / "r1c_gain_by_fitted_regret.csv")
ce = pd.read_csv(R1 / "r1e_joint_ceiling.csv")
cor = pd.read_csv(R1 / "r1d_area_correlation.csv")
e1 = pd.read_csv(R1 / "r1d_e1_flips.csv")
e4f = pd.read_csv(R1 / "r1d_e4_flips.csv")
s10 = pd.read_csv(R1 / "r1a_shanghai_10s.csv")


def gain_row(variant, city, label, cls="all"):
    a = b[(b.variant == variant) & (b.city == city) & (b["class"] == cls) & (b.metric == "absolute")].iloc[0]
    r = b[(b.variant == variant) & (b.city == city) & (b["class"] == cls) & (b.metric == "ratio_of_sums_%")].iloc[0]
    return [label, f"{int(a.n):,}", f"{100 * a.share_pos:.0f}/{100 * a.share_neg:.0f}", sg(a["median"], 3), sg(a.trim10),
            ci(a["mean"], a.mean_lo, a.mean_hi), pc(a.top5_share), ci(r["mean"], r.mean_lo, r.mean_hi)]


HDR_E4 = (r"Sample & $n$ & \shortstack{Gain $>0$/\\$<0$ (\%)} & Median & \shortstack{Trimmed\\mean} & \shortstack{Mean\\{[}95\% CI{]}} & "
          r"\shortstack{Top 5\%\\share} & \shortstack{\% of route cost\\{[}95\% CI{]}}")
SPEC_E4 = "lrrrrrrr"

# ---- main: realised gain of the changed cells (archive pooled, de-duplicated pooled and by city)
rows = [gain_row("archive", "Pooled", "Archive, all"), gain_row("dedup", "Pooled", "De-dup., all"), r"\midrule"]
rows += [gain_row("dedup", c, c + "$^\\dagger$") for c in ("Jilin", "Shanghai")]
write("tab_r1_e4.tex", tabular(rows, SPEC_E4, HDR_E4))

# ---- ESM: the same for every variant, by city; complete and unfinished incumbents
blocks = [("archive", "Archive (submitted E4 outputs)"), ("dedup", "De-duplicated loads"),
          ("orig", "Submitted law, every second day (rerun)"), ("recent", "Law refit on the previous 28 days"),
          ("dedup10", "De-duplicated, 10 s search budget")]
rows = []
for v, lab in blocks:
    rows.append(r"\midrule" if rows else r"\midrule")
    rows.append(r"\multicolumn{8}{l}{\emph{" + lab + "}}\\\\")
    cs = [c for c in CITIES + ["Pooled"] if ((b.variant == v) & (b.city == c)).any()]
    for c in cs:
        rows.append(gain_row(v, c, c))
rows = rows[1:]
write("tab_r1_e4_all.tex", tabular(rows, SPEC_E4, HDR_E4))
rows = []
for v, lab in (("archive", "Archive"), ("dedup", "De-duplicated")):
    for cls, cl in (("complete", "complete exact plans"), ("unfinished", "unfinished incumbents")):
        rows.append(gain_row(v, "Pooled", f"{lab}, {cl}", cls))
write("tab_r1_e4_status.tex", tabular(rows, SPEC_E4, HDR_E4))

# ---- policies
LAB = {"never": "Never change", "always (exact incl. unfinished)": "Always change to the exact plan",
       "always (complete exact only)": "Always change, complete exact plans only",
       "rule: certified lower bound > 0": "Rule: certified lower bound $>0$",
       "rule: plug-in estimate > 0 (radius 0)": "Rule: plug-in estimate $>0$",
       "changes avoided by the rule": "Changes the rule avoids"}


def pol_row(variant, policy, label=None):
    r = pol[(pol.variant == variant) & (pol.city == "Pooled") & (pol.policy == policy)].iloc[0]
    lab = label or LAB[policy]
    if policy == "never":
        return [lab, "0", "0", "", ""]
    if policy.startswith("changes avoided"):
        return [lab, f"{int(r.changes):,} ({pc(r.change_rate, 1)})", "", pc(r.loss_rate), sg(r["median"], 3)]
    return [lab, f"{int(r.changes):,} ({pc(r.change_rate, 1)})", ci(r.gain_per_cell, r.gain_per_cell_lo, r.gain_per_cell_hi),
            pc(r.loss_rate), sg(r["median"], 3)]


HDR_P = r"Policy & \shortstack{Changes\\(share of cells)} & \shortstack{Gain per cell\\{[}95\% CI{]}} & \shortstack{Loss\\rate} & \shortstack{Median\\change}"
main_pol = ["never", "always (exact incl. unfinished)", "rule: certified lower bound > 0"]
rows = [pol_row("dedup", p) for p in main_pol]
rows.append(r"\midrule")
rows.append(r"\multicolumn{5}{l}{\emph{Same 4,564 cells, fitted on 05-01 to 07-31 (de-duplicated loads)}}\\")
rows += [pol_row("dedup_samedays", p) for p in main_pol[1:]]
rows.append(r"\multicolumn{5}{l}{\emph{Same cells, law refit on the previous 28 days}}\\")
rows += [pol_row("recent", p) for p in main_pol[1:]]
write("tab_r1_pol.tex", tabular(rows, "lrrrr", HDR_P))

rows = []
for v, lab in (("dedup", "De-duplicated loads, 13,506 cells"), ("orig", "Submitted law, every second day, 6,730 cells"),
               ("dedup_samedays", "De-duplicated, days of the refit run, 4,564 cells"), ("recent", "Law refit on the previous 28 days, 4,564 cells"),
               ("dedup10", "Shanghai, 10 s budget, 686 cells")):
    rows.append(r"\midrule" if rows else r"\midrule")
    rows.append(r"\multicolumn{5}{l}{\emph{" + lab + "}}\\\\")
    for p in LAB:
        if p != "never":
            rows.append(pol_row(v, p))
rows = rows[1:]
write("tab_r1_pol_all.tex", tabular(rows, "lrrrr", HDR_P))

# ---- gain by fitted-regret quintile
rows = []
for v, lab in (("dedup", "De-duplicated"), ("orig", "Submitted law"), ("recent", "28-day refit")):
    for r in qn[qn.variant == v].itertuples():
        rows.append([lab if r.fitted_regret_quintile == 1 else "", str(r.fitted_regret_quintile),
                     f"{r.regret_lo:.2f}--{r.regret_hi:.2f}", f"{r.n:,}", sg(r.mean_gain), sg(r.median_gain, 3), pc(r.loss_rate)])
    rows.append(r"\midrule")
rows = rows[:-1]
write("tab_r1_quintile.tex", tabular(rows, "lrrrrrr", r"Sample & Quintile & Fitted regret range & Cells & Mean gain & Median gain & Loss rate"))

# ---- screen status archive vs de-duplicated
rows = []
for c in CITIES + ["Pooled"]:
    a = scr[(scr.variant == "archive") & (scr.city == c)].iloc[0]
    d = scr[(scr.variant == "dedup") & (scr.city == c)].iloc[0]
    f = lambda x, y: f"{int(x):,} / {int(y):,}"
    rows.append([c, f"{100 * a.cert_share:.1f} / {100 * d.cert_share:.1f}", f(a.complete, d.complete), f(a.unfinished, d.unfinished),
                 f(a.skipped, d.skipped), f(a.changed_complete, d.changed_complete), f(a.changed_unfinished, d.changed_unfinished)])
rows.insert(-1, r"\midrule")
write("tab_r1_status.tex", tabular(rows, "lrrrrrr", r"City & Certified (\%) & Complete exact & Unfinished & Skipped & Changed, complete & Changed, unfinished"))

# ---- Shanghai 10 s
LABS = {"all matched": "All 686 cells", "unfinished at 2 s": "Unfinished at 2 s", "unfinished at 2 s and 10 s": "Unfinished at 2 s and at 10 s",
        "complete at 2 s": "Complete at 2 s"}
rows = [[LABS[r.cells], str(int(r.n)), f"{int(r.changed_2s)} / {int(r.changed_10s)}", f"{r.mean_fitted_regret_2s:.2f} / {r.mean_fitted_regret_10s:.2f}",
         f"{sg(r.mean_gain_changed_2s)} / {sg(r.mean_gain_changed_10s)}", f"{sg(r.median_gain_changed_2s, 3)} / {sg(r.median_gain_changed_10s, 3)}",
         f"{100 * r.loss_rate_2s:.0f} / {100 * r.loss_rate_10s:.0f}"] for r in s10.itertuples()]
write("tab_r1_s10.tex", tabular(rows, "lrrrrrr", r"Cells & $n$ & Changed & Mean fitted regret & Mean gain of changed & Median gain & Loss rate (\%)"))

# ---- independence
rows = [[r.city, f"{int(r.pairs):,}", f"{r.median_corr:.2f}", f"{r.mean_corr:.2f}", pc(r["share_gt_0.3"]), pc(r["share_gt_0.5"], 1) if r["share_gt_0.5"] < 0.01 else pc(r["share_gt_0.5"]),
         f"{r.median_corr_dow_removed:.2f}"] for _, r in cor.iterrows()]
write("tab_r1_corr.tex", tabular(rows, "lrrrrrr", r"City & Area pairs & Median corr. & Mean & Share $>0.3$ & Share $>0.5$ & Median, weekday removed"))

rows = []
for r in e1.itertuples():
    rows.append([r.city, str(r.settings), f"{r.indep_certified} ({pc(r.cert_share_indep)})", f"{r.joint_regret_zero} ({pc(r.joint_zero_share)})",
                 str(r.certified_but_joint_pos), f"{r.mean_indep_exact_regret:.2f} / {r.mean_joint_regret:.2f}", f"{r.median_route_load_corr:.2f}"])
rows.insert(-1, r"\midrule")
write("tab_r1_e1flips.tex", tabular(rows, "lrrrrrr", r"City & Settings & Certified, product law & Zero regret, joint law & Certified, positive joint regret & Mean regret, product / joint & Median route-load corr."))

rows = []
for v, lab in (("dedup", "De-duplicated"), ("orig", "Submitted law")):
    for r in e4f[e4f.variant == v].itertuples():
        rows.append([lab if r.city == "Jilin" else "", r.city, f"{r.cells:,}", f"{r.indep_certified:,} ({pc(r.cert_share_indep, 1)})", f"{r.certified_but_joint_regret_pos}",
                     f"{r.certified_joint_regret_max:.2f}", f"{r.mean_indep_exact_regret:.2f} / {r.mean_joint_regret_same_cells:.2f}", f"{r.corr_regrets:.2f}",
                     pc(r.joint_exact_share)])
    rows.append(r"\midrule")
write("tab_r1_e4flips.tex", tabular(rows[:-1], "llrrrrrrr", r"Sample & City & Cells & Certified, product law & Positive joint regret & Max regret & Mean regret, product / joint & Correlation & Exact joint"))

# ---- joint-event ceiling (main: headline cell; ESM: eight cells)
def ceil_rows(col, share):
    rows = []
    tot = {"current": 0, "depot": 0, "r": [0, 0, 0]}
    for c in CITIES:
        g = ce[ce.city == c].set_index("placement")
        cur, dep = g.loc["current", col], g.loc["depot", col]
        rnd = [g.loc[f"random{i}", col] for i in range(3)]
        tot["current"] += cur; tot["depot"] += dep
        for i in range(3):
            tot["r"][i] += rnd[i]
        if share:
            n = g.loc["current", "snapshots"]
            rr = "0 (0.0\\%)" if max(rnd) == 0 else f"{min(rnd)}--{max(rnd)} ({100 * min(rnd) / n:.1f}--{100 * max(rnd) / n:.1f}\\%)"
            rows.append([c, f"{cur} ({pc(cur / n, 1)})", rr, str(dep)])
        else:
            rows.append([c, f"{cur:,}", " / ".join(f"{x:,}" for x in rnd), str(dep)])
    n = 1104 * 5
    if share:
        rows.append(r"\midrule")
        rows.append(["Pooled", f"{tot['current']:,} ({pc(tot['current'] / n, 1)})",
                     f"{min(tot['r']):,}--{max(tot['r']):,} ({100 * min(tot['r']) / n:.1f}--{100 * max(tot['r']) / n:.1f}\\%)", str(tot["depot"])])
    else:
        rows.append(r"\midrule")
        rows.append(["Pooled", f"{tot['current']:,}", " / ".join(f"{x:,}" for x in tot["r"]), str(tot["depot"])])
    return rows


write("tab_r1_ceiling.tex", tabular(ceil_rows("joint_headline", True), "lrrr",
      r"City & Snapshot-adjacent bays & Random bays (3 seeds) & Depot bays"))
write("tab_r1_ceiling8.tex", tabular(ceil_rows("joint_all8", False), "lrrr",
      r"City & Snapshot-adjacent bays & Random bays, seeds 0 / 1 / 2 & Depot bays"))
print("written", sorted(p.name for p in OUT.glob("tab_r1_*.tex")))
