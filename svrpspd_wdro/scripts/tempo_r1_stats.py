"""Revised inference for TEMPO (revision 1) on the existing pooling CSVs.

Usage (from svrpspd_wdro/):
    python scripts/tempo_r1_stats.py [fam=Dethloff,SalhiNagy,City] [tag=]
        [scen=city,mixed,...]

Reads results/tempo_pool/<fam><tag>.csv and writes
  * results/tempo_pool/r1_stats.md          (all numbers, all tests)
  * papers/tempo/tables/pairs_holm.tex      (EB - X, % of fixed cost, Holm)
  * papers/tempo/tables/noninf.tex          (one-sided 95% upper bounds)
  * papers/tempo/tables/share_ci.tex        (gap share of EB and route)
  * papers/tempo/tables/winrate.tex         (instance win rates)

Conventions
-----------
* Instance-clustered bootstrap with B = 2000 and the resampling of
  scripts/tempo_pool_tables.boot_ci (instances, then days within each drawn
  instance). Every test draws from a fresh generator seeded with SEED, so a
  test's draws do not depend on the other tests; the pairs intervals are
  checked against boot_ci.
* Percent values are the bootstrap statistic (mean paired difference) as a
  percentage of the fixed policy's mean cost in the same family x scenario.
* Two-sided bootstrap p-value of the mean difference M:
  p = min(1, 2 min(P*(M <= 0), P*(M >= 0))), with P* = (count + 1) / (B + 1).
  The distribution is not re-centred, as in the revision specification.
* Holm step-down over all pair tests together (3 families x 8 scenarios x
  4 contrasts = 96 by default). Non-inferiority bounds are not adjusted.
* Slope: ordinary least squares, with intercept, of per (instance, policy)
  mean excess cost over known on mean squared decision-factor error
  (sum se / sum nd), all points used. Its 95% interval resamples instances.

The functions take the CSV tag, the policy names and the scenario list as
arguments, so they run unchanged on new CSVs with other policy names.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_W = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_W))
sys.path.insert(0, str(_W / "scripts"))

from tempo_pool_tables import SEED, _matrix, boot_ci  # noqa: E402
BOOT = 20000   # enough resolution for Holm across 96 tests (min p = 1e-4)
from tempo_pool_latex import FAMS, SCN_TEX, OUT as TABLE_DIR  # noqa: E402
from ev.pooling import SCENARIOS  # noqa: E402

RES = _W / "results" / "tempo_pool"
MD_OUT = RES / "r1_stats.md"
ALPHA = 0.05
MARGIN = 1.0            # non-inferiority margin, percent of fixed cost
BASE = "fixed"
KNOWN = "known"
ALL_SCN = list(SCENARIOS)
PAIR_X = ["route", "full", "zone", "hier"]           # EB minus X, Holm family
NONINF_X = ["route", "full", "zone", "hier", "mle"]  # non-inferiority family
SLOPE_POLS = ["fixed", "route", "full", "zone", "hier", "hier_eb", "mle"]
CHECK = r"$\checkmark$"


# ============================================================
# Bootstrap and tests
# ============================================================


def boot_dist(mats, rng, B=BOOT):
    """Instance-clustered bootstrap draws of the mean of each matrix, with the
    same resample for every matrix. mats: name -> (n_inst, n_days). Returns
    name -> array of B statistics (mean over instances of day means)."""
    names = list(mats)
    n_i, n_d = next(iter(mats.values())).shape
    out = {k: np.empty(B) for k in names}
    for b in range(B):
        sel = rng.integers(0, n_i, n_i)
        days = rng.integers(0, n_d, (n_i, n_d))
        for k in names:
            out[k][b] = mats[k][sel[:, None], days].mean(axis=1).mean()
    return out


def boot_p(dist):
    B = len(dist)
    le = (np.sum(dist <= 0) + 1) / (B + 1)
    ge = (np.sum(dist >= 0) + 1) / (B + 1)
    return float(min(1.0, 2.0 * min(le, ge)))


def holm(p):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[idx]))
        adj[idx] = run
    return adj


def load(fams, tag=""):
    return {f: pd.read_csv(RES / f"{f}{tag}.csv", keep_default_na=False) for f in fams}


def contrast_tests(data, scenarios, contrasts, base=BASE):
    """One record per (family, scenario, contrast a - b)."""
    recs = []
    for fam, df in data.items():
        for s in scenarios:
            sub = df[df["scenario"] == s]
            base_mean = float(_matrix(sub, f"cost_{base}").mean())
            for a, b in contrasts:
                M = _matrix(sub, f"cost_{a}") - _matrix(sub, f"cost_{b}")
                dist = boot_dist({"d": M}, np.random.default_rng(SEED))["d"]
                pt = float(M.mean(axis=1).mean())
                lo, hi = np.percentile(dist, [2.5, 97.5])
                pct = 100.0 / base_mean
                recs.append({
                    "family": fam, "scenario": s, "a": a, "b": b,
                    "diff": pt, "lo": float(lo), "hi": float(hi),
                    "pct": pt * pct, "pct_lo": float(lo) * pct, "pct_hi": float(hi) * pct,
                    "ub95_pct": float(np.percentile(dist, 95)) * pct,
                    "p": boot_p(dist), "base_mean": base_mean})
    return recs


def check_against_boot_ci(recs):
    worst = 0.0
    for r in recs:
        pt, lo, hi = r["check_boot_ci"]
        worst = max(worst, abs(pt - r["diff"]), abs(lo - r["lo"]), abs(hi - r["hi"]))
    return worst


def share_stats(data, scenarios, policies, base=BASE, known=KNOWN):
    """Gap share closed by each policy, ratio of means recomputed per resample."""
    recs = []
    for fam, df in data.items():
        for s in scenarios:
            sub = df[df["scenario"] == s]
            mats = {"base": _matrix(sub, f"cost_{base}"),
                    "known": _matrix(sub, f"cost_{known}")}
            for p in policies:
                mats[p] = _matrix(sub, f"cost_{p}")
            d = boot_dist(mats, np.random.default_rng(SEED))
            mb = mats["base"].mean(axis=1).mean()
            mk = mats["known"].mean(axis=1).mean()
            gap_b = d["base"] - d["known"]
            for p in policies:
                pt = (mb - mats[p].mean(axis=1).mean()) / (mb - mk)
                draws = (d["base"] - d[p]) / gap_b
                lo, hi = np.percentile(draws, [2.5, 97.5])
                recs.append({"family": fam, "scenario": s, "policy": p,
                             "share": float(pt), "lo": float(lo), "hi": float(hi)})
    return recs


def winrates(data, scenarios, pairs):
    """Fraction of instances whose mean cost of a is below that of b."""
    recs = []
    for fam, df in data.items():
        for s in scenarios:
            sub = df[df["scenario"] == s]
            for a, b in pairs:
                ma = _matrix(sub, f"cost_{a}").mean(axis=1)
                mb = _matrix(sub, f"cost_{b}").mean(axis=1)
                n = ma.size
                k = int(np.sum(ma < mb))
                recs.append({"family": fam, "scenario": s, "a": a, "b": b,
                             "wins": k, "n": n, "frac": k / n})
    return recs


def _ols(x, y):
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    if sxx <= 0:
        return float("nan"), float("nan")
    b = float(((x - xm) * (y - ym)).sum()) / sxx
    a = ym - b * xm
    ss_res = float(((y - (a + b * x)) ** 2).sum())
    ss_tot = float(((y - ym) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return b, r2


def slope_points(sub, policies, known=KNOWN):
    """(X, Y) of shape (n_inst, n_policies): X = sum se / max(1, sum nd),
    Y = mean over days of cost minus cost of known."""
    insts = sorted(sub["instance"].unique())
    X = np.empty((len(insts), len(policies)))
    Y = np.empty_like(X)
    for i, inst in enumerate(insts):
        g = sub[sub["instance"] == inst]
        for j, p in enumerate(policies):
            X[i, j] = float(g[f"se_{p}"].sum()) / max(1.0, float(g[f"nd_{p}"].sum()))
            Y[i, j] = float((g[f"cost_{p}"] - g[f"cost_{known}"]).mean())
    return X, Y


def slope_stats(data, scenarios, policies=SLOPE_POLS, known=KNOWN, B=BOOT):
    recs = []
    for fam, df in data.items():
        for s in scenarios:
            sub = df[df["scenario"] == s]
            X, Y = slope_points(sub, policies, known)
            b, r2 = _ols(X.ravel(), Y.ravel())
            rng = np.random.default_rng(SEED)
            n_i = X.shape[0]
            draws = np.empty(B)
            for k in range(B):
                sel = rng.integers(0, n_i, n_i)
                draws[k] = _ols(X[sel].ravel(), Y[sel].ravel())[0]
            ok = np.isfinite(draws)
            lo, hi = (np.percentile(draws[ok], [2.5, 97.5]) if ok.any()
                      else (float("nan"), float("nan")))
            recs.append({"family": fam, "scenario": s, "slope": b,
                         "lo": float(lo), "hi": float(hi), "r2": r2,
                         "points": int(X.size), "boot_nan": int(B - ok.sum())})
    return recs


# ============================================================
# Formatting
# ============================================================


def tex_signed(x):
    return f"{x:+.2f}".replace("-", "$-$").replace("+", "$+$")


def _fam_label(fam):
    return dict(FAMS).get(fam, fam)


def _table(path, colspec, header, rows_by_fam, n_scn):
    """rows_by_fam: list of (fam, [row strings per scenario])."""
    lines = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    for gi, (fam, rows) in enumerate(rows_by_fam):
        for i, row in enumerate(rows):
            lead = (rf"\multirow{{{n_scn}}}{{*}}{{{_fam_label(fam)}}}" if i == 0 else "")
            lines.append(" & ".join([lead] + row) + r" \\")
        if gi < len(rows_by_fam) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines))


def write_pairs_tex(path, recs, scenarios, holm_p):
    fams = list(dict.fromkeys(r["family"] for r in recs))
    idx = {(r["family"], r["scenario"], r["a"], r["b"]): i for i, r in enumerate(recs)}
    header = ["Family", "Scenario"] + [f"EB $-$ {'two-level' if x == 'hier' else x}"
                                      for x in PAIR_X]
    rows_by_fam = []
    for fam in fams:
        rows = []
        for s in scenarios:
            row = [SCN_TEX[s]]
            for x in PAIR_X:
                i = idx[(fam, s, "hier_eb", x)]
                r = recs[i]
                txt = (f"{tex_signed(r['pct'])} "
                       f"[{tex_signed(r['pct_lo'])}, {tex_signed(r['pct_hi'])}]")
                if holm_p[i] < ALPHA:
                    txt = rf"\textbf{{{txt}}}"
                row.append(txt)
            rows.append(row)
        rows_by_fam.append((fam, rows))
    _table(path, "llllll", header, rows_by_fam, len(scenarios))


def write_noninf_tex(path, recs, scenarios):
    fams = list(dict.fromkeys(r["family"] for r in recs))
    idx = {(r["family"], r["scenario"], r["b"]): r for r in recs
           if r["a"] == "hier_eb"}
    header = ["Family", "Scenario"] + [
        f"EB $-$ {dict(hier='two-level', mle='ratio').get(x, x)}" for x in NONINF_X]
    rows_by_fam = []
    for fam in fams:
        rows = []
        for s in scenarios:
            row = [SCN_TEX[s]]
            for x in NONINF_X:
                r = idx[(fam, s, x)]
                txt = tex_signed(r["ub95_pct"])
                if r["ub95_pct"] < MARGIN:
                    txt += " " + CHECK
                row.append(txt)
            rows.append(row)
        rows_by_fam.append((fam, rows))
    _table(path, "llrrrrr", header, rows_by_fam, len(scenarios))


def write_share_tex(path, recs, scenarios):
    fams = list(dict.fromkeys(r["family"] for r in recs))
    idx = {(r["family"], r["scenario"], r["policy"]): r for r in recs}
    header = ["Family", "Scenario", "EB share", "Route share"]
    rows_by_fam = []
    for fam in fams:
        rows = []
        for s in scenarios:
            row = [SCN_TEX[s]]
            for p in ["hier_eb", "route"]:
                r = idx[(fam, s, p)]
                row.append(f"{r['share']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]")
            rows.append(row)
        rows_by_fam.append((fam, rows))
    _table(path, "llll", header, rows_by_fam, len(scenarios))


def write_win_tex(path, recs, scenarios):
    fams = list(dict.fromkeys(r["family"] for r in recs))
    idx = {(r["family"], r["scenario"], r["b"]): r for r in recs if r["a"] == "hier_eb"}
    header = ["Family", "Scenario", "EB $<$ route", "EB $<$ zone"]
    rows_by_fam = []
    for fam in fams:
        rows = []
        for s in scenarios:
            row = [SCN_TEX[s]]
            for b in ["route", "zone"]:
                r = idx[(fam, s, b)]
                row.append(f"{r['frac']:.2f} ({r['wins']}/{r['n']})")
            rows.append(row)
        rows_by_fam.append((fam, rows))
    _table(path, "llll", header, rows_by_fam, len(scenarios))


def write_slope_tex(path, recs, scenarios):
    fams = list(dict.fromkeys(r["family"] for r in recs))
    idx = {(r["family"], r["scenario"]): r for r in recs}
    header = ["Family", "Scenario", "Slope", "95\\% interval", "$R^2$"]
    rows_by_fam = []
    for fam in fams:
        rows = []
        for s in scenarios:
            r = idx[(fam, s)]
            rows.append([SCN_TEX[s], f"{r['slope']:.0f}",
                         f"[{r['lo']:.0f}, {r['hi']:.0f}]", f"{r['r2']:.2f}"])
        rows_by_fam.append((fam, rows))
    _table(path, "llrrr", header, rows_by_fam, len(scenarios))


# ============================================================
# Markdown
# ============================================================


def write_md(path, meta, tests, holm_adj, noninf, shares, wins, slopes, n_pair_tests):
    L = ["# TEMPO revision 1: revised statistics", ""]
    L += [f"Generated by `scripts/tempo_r1_stats.py`. {meta}", ""]
    raw_sig = sum(1 for r in tests if r["p"] < ALPHA)
    holm_sig = int(sum(1 for a in holm_adj if a < ALPHA))
    L += ["## Significance of the pair tests", "",
          f"{n_pair_tests} tests (EB minus route, full, zone, two-level in every family "
          f"and scenario). Significant at {ALPHA} before Holm: **{raw_sig}**. After Holm "
          f"across all {n_pair_tests} tests: **{holm_sig}**.", ""]
    p_min = 2.0 / (BOOT + 1)
    thr = ALPHA / n_pair_tests
    if p_min > thr:
        L += [f"Resolution: the smallest attainable bootstrap p is 2/(B+1) = {p_min:.4f}, "
              f"above the first Holm threshold alpha/{n_pair_tests} = {thr:.5f}. At B = {BOOT} "
              "no test can be significant after Holm, whatever the data; the Holm count above "
              "is therefore a resolution limit, not evidence of no effect.", ""]
    L += ["| Family | Scenario | A | B | Diff (% of fixed) | 95% CI (%) | p | Holm p | Sig. after Holm |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r, ha in zip(tests, holm_adj):
        b = "two-level" if r["b"] == "hier" else r["b"]
        L.append(f"| {_fam_label(r['family'])} | {SCN_TEX[r['scenario']]} | EB | {b} | "
                 f"{r['pct']:+.2f} | [{r['pct_lo']:+.2f}, {r['pct_hi']:+.2f}] | "
                 f"{r['p']:.4f} | {ha:.4f} | {'yes' if ha < ALPHA else 'no'} |")
    L += ["", "## Non-inferiority", "",
          f"One-sided 95% upper bound of EB minus X as % of fixed cost. Margin {MARGIN}%; "
          "non-inferior when the bound is below the margin. No multiplicity adjustment.", ""]
    n_ni = {x: 0 for x in NONINF_X}
    for r in noninf:
        if r["ub95_pct"] < MARGIN:
            n_ni[r["b"]] += 1
    L += ["| X | non-inferior cells (of " + str(len(noninf) // len(NONINF_X)) + ") |",
          "|---|---|"]
    for x in NONINF_X:
        L.append(f"| {'two-level' if x == 'hier' else x} | {n_ni[x]} |")
    L += ["", "| Family | Scenario | X | Upper bound (%) | Non-inferior |",
          "|---|---|---|---|---|"]
    for r in noninf:
        x = "two-level" if r["b"] == "hier" else r["b"]
        L.append(f"| {_fam_label(r['family'])} | {SCN_TEX[r['scenario']]} | {x} | "
                 f"{r['ub95_pct']:+.2f} | {'yes' if r['ub95_pct'] < MARGIN else 'no'} |")
    L += ["", "## Share of the fixed-to-known gap closed", "",
          "Ratio of means recomputed per bootstrap resample; 95% instance-clustered intervals.", "",
          "| Family | Scenario | EB share [95% CI] | Route share [95% CI] |", "|---|---|---|---|"]
    idx = {(r["family"], r["scenario"], r["policy"]): r for r in shares}
    for fam, s in dict.fromkeys((r["family"], r["scenario"]) for r in shares):
        e = idx[(fam, s, "hier_eb")]
        q = idx[(fam, s, "route")]
        L.append(f"| {_fam_label(fam)} | {SCN_TEX[s]} | {e['share']:.2f} [{e['lo']:.2f}, {e['hi']:.2f}] | "
                 f"{q['share']:.2f} [{q['lo']:.2f}, {q['hi']:.2f}] |")
    L += ["", "## Instance win rates", "",
          "Fraction of instances whose mean cost is strictly lower for EB.", "",
          "| Family | Scenario | EB < route | EB < zone |", "|---|---|---|---|"]
    idw = {(r["family"], r["scenario"], r["b"]): r for r in wins if r["a"] == "hier_eb"}
    for fam, s in dict.fromkeys((r["family"], r["scenario"]) for r in wins):
        a = idw[(fam, s, "route")]
        z = idw[(fam, s, "zone")]
        L.append(f"| {_fam_label(fam)} | {SCN_TEX[s]} | {a['frac']:.2f} ({a['wins']}/{a['n']}) | "
                 f"{z['frac']:.2f} ({z['wins']}/{z['n']}) |")
    L += ["", "## Slope of excess cost on mean squared factor error", "",
          "OLS with intercept of mean excess cost over known on sum(se)/sum(nd) across "
          "instance x policy points (fixed, route, full, zone, hier, hier_eb, mle), all points "
          "used. 95% interval from instance-clustered bootstrap (2000 resamples).", "",
          "| Family | Scenario | Slope | 95% CI | R^2 | Points | Bootstrap draws undefined |",
          "|---|---|---|---|---|---|---|"]
    for r in slopes:
        L.append(f"| {_fam_label(r['family'])} | {SCN_TEX[r['scenario']]} | {r['slope']:.3f} | "
                 f"[{r['lo']:.3f}, {r['hi']:.3f}] | {r['r2']:.3f} | {r['points']} | "
                 f"{r['boot_nan']} |")
    path.write_text("\n".join(L) + "\n")


# ============================================================
# Main
# ============================================================


def main(kw):
    t0 = time.time()
    fams = kw.get("fam", "Dethloff,SalhiNagy,City").split(",")
    tag = kw.get("tag", "")
    scenarios = kw["scen"].split(",") if "scen" in kw else ALL_SCN
    for s in scenarios:
        if s not in SCENARIOS:
            raise SystemExit(f"unknown scenario {s}")
    data = load(fams, tag)
    print(f"loaded {fams} tag={tag!r} in {time.time() - t0:.1f}s", flush=True)

    noninf_c = [("hier_eb", x) for x in NONINF_X]
    tests = contrast_tests(data, scenarios, noninf_c)

    # Holm family: the pair contrasts only (EB minus route, full, zone, two-level)
    pair_recs = [r for r in tests if r["a"] == "hier_eb" and r["b"] in PAIR_X]
    p_all = [r["p"] for r in pair_recs]
    holm_adj = holm(p_all)
    t_pairs = time.time() - t0

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    write_pairs_tex(TABLE_DIR / "pairs_holm.tex", pair_recs, scenarios, holm_adj)
    noninf_recs = [r for r in tests if r["b"] in NONINF_X]
    write_noninf_tex(TABLE_DIR / "noninf.tex", noninf_recs, scenarios)
    shares = share_stats(data, scenarios, ["hier_eb", "route"])
    write_share_tex(TABLE_DIR / "share_ci.tex", shares, scenarios)
    wins = winrates(data, scenarios, [("hier_eb", "route"), ("hier_eb", "zone")])
    write_win_tex(TABLE_DIR / "winrate.tex", wins, scenarios)
    slopes = slope_stats(data, scenarios)
    write_slope_tex(TABLE_DIR / "slope_reg.tex", slopes, scenarios)
    meta = (f"CSVs: {', '.join(f'{f}{tag}.csv' for f in fams)}. Scenarios: "
            f"{', '.join(scenarios)}. Base policy: {BASE}; known is the reference. "
            f"B = {BOOT}, seed {SEED}.")
    write_md(MD_OUT, meta, pair_recs, holm_adj, noninf_recs, shares, wins, slopes,
             len(pair_recs))
    print(f"pairs: {len(pair_recs)} tests, raw sig {sum(p < ALPHA for p in p_all)}, "
          f"Holm sig {int(sum(holm_adj < ALPHA))}; {t_pairs:.1f}s", flush=True)
    print(f"wrote {MD_OUT} and five tables in {TABLE_DIR} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    main(kw)
