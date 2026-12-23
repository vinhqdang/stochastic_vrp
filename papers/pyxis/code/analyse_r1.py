"""PYXIS Revision 1, section D: analysis of the independent validation.

python3 analyse_r1.py yosemite DIR [--tab DIR]
python3 analyse_r1.py synth TUNING_DIR TEST_DIR [--tab DIR]

Reads every *.jsonl in the directories. Prints the number of rows, unreadable lines, duplicate
rows, missions that lack some method (these are dropped from the comparisons, with their names
printed), the net value F - c*lw for c in {0, .005, .02, .05}, the chosen parameters, all paired
comparisons with 95% bootstrap intervals (absolute difference in percentage points and relative
difference in %), and for synth the predeclared subgroups. Writes LaTeX rows to
TAB/pool_yosemite.tex (yosemite) or TAB/synth.tex (synth); TAB defaults to ../tables.

Parameters are chosen on the tuning data only, by mean net value. Synth: one parameter for all
missions (primary) and one per class (K, T<=8 or T>=12), printed as a secondary analysis.
Yosemite: per setting (tag, K, T), on the other half of the years (year parity, as in analyse.py).
Reference: tcond@c at cost c (pool comparisons); for whole methods price at c=0 and pricec@.02 at
c=.02. Positive differences mean the reference is ahead. Bold in the tables: the interval
excludes zero in favour of the reference; underline: against it.
"""
from __future__ import annotations

import argparse
import collections as col
import glob
import json
import math
import os
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
TAB_DEFAULT = os.path.join(H, "../tables")
INC_FILE = os.path.join(H, "../data/incidents.csv")
CS = (0.0, 0.005, 0.02, 0.05)
NBOOT = 5000
POOL_ROWS = ("gain", "kn", "cap", "const", "state", "tmean", "tsamp")   # reported against tcond@c
WHOLE_ROWS = ("sres", "surv", "level", "rkopenp", "rkeyp")                      # reported against price / pricec@.02
LABEL = dict(gain="Price zero", kn="Risk level $k/n$", cap="Risk level", const="Constant price", state="State price",
             tmean="Price table", tsamp="Sampled table", sres="Reserve", surv="Survival bound",
             level="Risk level, own search", rkopenp="Random keys, open", rkeyp="Random keys, closed")
SINGLE = ("gain", "kn")


def fam(m):
    f = m.partition("@")[0]
    return "surv" if f.startswith("surv") else f        # surv0, surv5, surv, surv15: reserve 0, 5, 10, 15


def par(m):
    return float(m.partition("@")[2]) if "@" in m else None


def cls_of(meta):
    return (int(meta["K"]), "T<=8" if int(meta["T"]) <= 8 else "T>=12")


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def read_dir(d):
    files = sorted(glob.glob(os.path.join(d, "*.jsonl")))
    if not files:
        raise SystemExit(f"no *.jsonl files in {d}")
    rows, bad = [], 0
    for p in files:
        with open(p) as f:
            for ln, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    bad += 1
                    print(f"  unreadable line: {p}:{ln}")
    print(f"{d}: {len(files)} files, {len(rows)} rows, {bad} unreadable lines")
    seen, out, dup, conflict = {}, [], 0, 0
    for r in rows:
        k = (r["tag"], r["i"], r["fo"], r["K"], r["T"], r["m"])
        if k in seen:
            dup += 1
            if (seen[k]["F"], seen[k]["lw"]) != (r["F"], r["lw"]):
                conflict += 1
            continue
        seen[k] = r
        out.append(r)
    print(f"  duplicate rows dropped: {dup} (with different values: {conflict})")
    return out


class Block:
    """missions of one setting with all methods present; arrays aligned to ids"""

    def __init__(self, ids, F, LW, meta, methods):
        self.ids, self.F, self.LW, self.meta, self.methods = ids, F, LW, meta, methods
        self.pos = {i: k for k, i in enumerate(ids)}

    def net(self, m, c):
        return self.F[m] - c * self.LW[m]


def make_block(rows, label):
    acc = col.defaultdict(lambda: col.defaultdict(list))
    meta, reps = {}, []
    for r in rows:
        acc[r["i"]][r["m"]].append((r["F"], r["lw"]))
        if r["i"] not in meta:
            meta[r["i"]] = {k: r[k] for k in ("K", "T", "shape", "a", "r", "hbar") if k in r}
    methods = sorted({r["m"] for r in rows})
    ids, miss = [], []
    for i in sorted(acc):
        mm = [m for m in methods if m not in acc[i]]
        if mm:
            miss.append((i, mm))
        else:
            ids.append(i)
            reps += [len(acc[i][m]) for m in methods]
    print(f"[{label}] missions {len(acc)}, complete {len(ids)}, dropped (missing methods) {len(miss)}")
    for i, mm in miss[:30]:
        print(f"    {i}: missing {', '.join(mm)}")
    if len(miss) > 30:
        print(f"    ... {len(miss) - 30} more")
    if reps:
        print(f"    replications per mission and method: min {min(reps)}, max {max(reps)}")
    F = {m: np.array([np.mean([x[0] for x in acc[i][m]]) for i in ids]) for m in methods}
    LW = {m: np.array([np.mean([x[1] for x in acc[i][m]]) for i in ids]) for m in methods}
    return Block(ids, F, LW, {i: meta[i] for i in ids}, methods)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def compare(a, b, nboot=NBOOT, seed=1):
    """paired comparison of mean net values a (reference) and b (method), bootstrap over units.
    abs: 100*(mean a - mean b) in percentage points; rel: 100*(mean a / mean b - 1) in %."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = a.size
    out = dict(n=n)
    if n == 0:
        return out
    idx = np.random.default_rng(seed).integers(0, n, (nboot, n))
    ma, mb = a.mean(), b.mean()
    ba, bb = a[idx].mean(1), b[idx].mean(1)
    out["abs"] = 100 * (ma - mb)
    out["absci"] = np.percentile(100 * (ba - bb), [2.5, 97.5])
    if mb != 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_b = 100 * (ba / bb - 1)
        out["rel"] = 100 * (ma / mb - 1)
        finite = rel_b[np.isfinite(rel_b)]           # resamples with a zero mean have no ratio
        out["relci"] = np.percentile(finite, [2.5, 97.5]) if finite.size else (float("nan"),) * 2
        out["relna"] = int(rel_b.size - finite.size)
    else:
        out["rel"], out["relci"] = float("nan"), (float("nan"), float("nan"))
    return out


def fmt(x, d=2):
    if x != x:
        return "nan"
    return f"{x:+.{d}f}"


def line(name, res):
    if not res.get("n"):
        return f"{name}: no missions"
    extra = f" (ratio undefined in {res['relna']} resamples)" if res.get("relna") else ""
    return (f"{name}: n={res['n']} abs {fmt(res['abs'])} pp [{fmt(res['absci'][0])}, {fmt(res['absci'][1])}]"
            f"  rel {fmt(res['rel'], 1)}% [{fmt(res['relci'][0], 1)}, {fmt(res['relci'][1], 1)}]{extra}")


def cell(res, key, d):
    if not res.get("n"):
        return "--"
    est = res[key]
    lo, hi = (res[key + "ci"][0], res[key + "ci"][1])
    if est != est:
        return "--"
    txt = f"{tx(est, d)} [{tx(lo, d)}, {tx(hi, d)}]"
    if lo > 0:
        return "\\textbf{" + txt + "}"
    if hi < 0:
        return "\\underline{" + txt + "}"
    return txt


def tx(x, d=2):
    return f"{x:+.{d}f}".replace("-", "$-$").replace("+", "$+$")


def row_cells(res02):
    """columns: abs c=0, rel c=0, abs c=.02, rel c=.02"""
    out = []
    for c in (0.0, 0.02):
        r = res02.get(c)
        out += [cell(r, "abs", 2) if r else "--", cell(r, "rel", 1).split(" [")[0].replace("\\textbf{", "").replace("\\underline{", "") if r else "--"]
    return " & ".join(out)


# --------------------------------------------------------------------------- #
# Choice of parameters
# --------------------------------------------------------------------------- #
def members(methods, f, c):
    """members of a family; methods with a drone cost in their name are not tuned: only the one told the cost c in force"""
    if f in ("state", "tmean", "tsamp"):
        return [m for m in methods if m == f"{f}@{c:g}"]
    return [m for m in methods if fam(m) == f]


def best_member(cands, mean_net):
    """argmax of the mean net value; ties to the first"""
    return max(cands, key=lambda m: (mean_net[m], -cands.index(m)))


# --------------------------------------------------------------------------- #
# Synth
# --------------------------------------------------------------------------- #
def synth_mode(tune_dir, test_dir, tab):
    TU = make_block(read_dir(tune_dir), "tuning")
    TE = make_block(read_dir(test_dir), "test")
    if not TE.ids:
        raise SystemExit("no complete test missions")
    for nm, B, want in (("tuning", TU, 200), ("test", TE, 600)):
        if len(B.ids) != want:
            print(f"WARNING: {nm} set has {len(B.ids)} complete missions, the protocol has {want}")
    kl_te = [cls_of(TE.meta[i]) for i in TE.ids]
    kl_tu = [cls_of(TU.meta[i]) for i in TU.ids]
    classes = sorted(set(kl_te))
    a_med = float(np.median([TE.meta[i]["a"] for i in TE.ids]))
    print(f"\ntest missions {len(TE.ids)}, tuning missions {len(TU.ids)}; classes {classes}")

    print("\n== Mean F and mean lost weight (test set; tuning set in brackets)")
    for m in TE.methods:
        tu = f"[{TU.F[m].mean():.4f}, {TU.LW[m].mean():.3f}]" if m in TU.F else "[--]"
        print(f"  {m:14s} F {TE.F[m].mean():.4f}  lw {TE.LW[m].mean():.3f}  {tu}")

    def choose(f, c, per_class):
        """test net vector of the family member chosen on tuning data, and the choices"""
        cands = [m for m in members(TE.methods, f, c) if m in TU.F]
        if not cands:
            return None, None
        if not per_class:
            mean_net = {m: TU.net(m, c).mean() for m in cands}
            b = best_member(cands, mean_net)
            return TE.net(b, c), {"all": b}
        vec = np.zeros(len(TE.ids))
        picks = {}
        for key in classes:
            tm = np.array([k == key for k in kl_tu])
            em = np.array([k == key for k in kl_te])
            if not tm.any():
                raise SystemExit(f"no tuning missions in class {key}")
            mean_net = {m: TU.net(m, c)[tm].mean() for m in cands}
            b = best_member(cands, mean_net)
            vec[em] = TE.net(b, c)[em]
            picks[key] = b
        return vec, picks

    print("\n== Chosen parameters (tuning set, mean net value); one for all missions | one per class")
    chosen = {}
    for c in CS:
        for f in POOL_ROWS + WHOLE_ROWS:
            v1, p1 = choose(f, c, False)
            if p1 is None:
                continue
            v2, p2 = choose(f, c, True)
            chosen[(f, c)] = (v1, p1, v2, p2)
            print(f"  c={c:<5g} {f:8s} all: {p1['all']:16s} | classes: " +
                  ", ".join(f"{k[0]}{k[1]}->{v}" for k, v in p2.items()))

    print("\n== Primary comparison: tcond@c against constant price (one parameter for all missions)")
    res_primary = {}
    for c in (0.0, 0.02):
        ref = TE.net(f"tcond@{c:g}", c) if f"tcond@{c:g}" in TE.F else None
        if ref is None:
            raise SystemExit(f"tcond@{c:g} missing from the test set")
        v1, p1 = chosen[("const", c)][0], chosen[("const", c)][1]
        res = compare(ref, v1)
        res_primary[c] = res
        print(f"  c={c:g} {line('tcond vs const ' + p1['all'], res)}")
        v2 = chosen[("const", c)][2]
        print(f"  c={c:g}   secondary, one per class: {line('tcond vs const(classes)', compare(ref, v2))}")

    print("\n== Predeclared subgroups, tcond@c against constant price (one parameter for all missions)")
    groups = []
    groups += [(f"K={k}", np.array([TE.meta[i]["K"] == k for i in TE.ids])) for k in (1, 2, 3)]
    groups += [(f"T={t}", np.array([TE.meta[i]["T"] == t for i in TE.ids])) for t in (4, 8, 12, 18)]
    groups += [(f"shape={s}", np.array([TE.meta[i]["shape"] == s for i in TE.ids]))
               for s in ("ring", "sector", "clusters", "corridor")]
    groups += [(f"a>{a_med:.3f}", np.array([TE.meta[i]["a"] > a_med for i in TE.ids])),
               (f"a<={a_med:.3f}", np.array([TE.meta[i]["a"] <= a_med for i in TE.ids]))]
    groups += [(f"r={r:+.1f}", np.array([TE.meta[i]["r"] == r for i in TE.ids])) for r in (-0.6, 0.0, 0.6)]
    for c in (0.0, 0.02):
        ref = TE.net(f"tcond@{c:g}", c)
        meth = chosen[("const", c)][0]
        for name, mk in groups:
            if mk.sum() == 0:
                print(f"  c={c:g} {name}: no missions")
                continue
            print(f"  c={c:g} {name:14s} " + line("", compare(ref[mk], meth[mk])).split(": ", 1)[1])

    print("\n== All pool comparisons with tcond@c (reference fixed at the same cost c)")
    for c in CS:
        ref = TE.net(f"tcond@{c:g}", c)
        for f in POOL_ROWS:
            if (f, c) not in chosen or chosen[(f, c)][0] is None:
                continue
            print(f"  c={c:g} " + line(f"{f:8s} {chosen[(f, c)][1]['all']:14s}", compare(ref, chosen[(f, c)][0])))
        if c == 0 and "price" in TE.F:
            print(f"  c={c:g} " + line("tcond vs price (reference, not a table row)",
                                       compare(ref, TE.net("price", c))))

    print("\n== Whole methods: price at c=0, pricec@.02 at c=.02 (one parameter for all missions)")
    whole_ref = {0.0: "price", 0.02: "pricec@0.02"}
    for c, rf in whole_ref.items():
        if rf not in TE.F:
            print(f"  c={c:g}: reference {rf} missing")
            continue
        for f in WHOLE_ROWS:
            if (f, c) not in chosen or chosen[(f, c)][0] is None:
                continue
            print(f"  c={c:g} " + line(f"{f:8s} {chosen[(f, c)][1]['all']:14s}",
                                      compare(TE.net(rf, c), chosen[(f, c)][0])))
    for c in CS:
        if c not in whole_ref:
            print(f"  c={c:g}: no whole-method reference defined by the spec")

    print("\n== One-parameter-per-class variant (secondary) against the same references")
    for c in (0.0, 0.02):
        ref = TE.net(f"tcond@{c:g}", c)
        for f in POOL_ROWS:
            if (f, c) in chosen and chosen[(f, c)][2] is not None:
                print(f"  c={c:g} " + line(f"{f:8s} (classes)", compare(ref, chosen[(f, c)][2])))
        for f in WHOLE_ROWS:
            if (f, c) in chosen and chosen[(f, c)][2] is not None and whole_ref[c] in TE.F:
                print(f"  c={c:g} " + line(f"{f:8s} (classes)", compare(TE.net(whole_ref[c], c), chosen[(f, c)][2])))
    print("\n== Choices at the end of a grid")
    for (f, c), v in chosen.items():
        g = sorted(par(m) for m in members(TE.methods, f, c) if par(m) is not None)
        if len(g) > 1 and par(v[1]["all"]) in (g[0], g[-1]):
            print(f"  {f} c={c:g}: {v[1]['all']}")

    # tables
    os.makedirs(tab, exist_ok=True)
    path = os.path.join(tab, "synth.tex")
    with open(path, "w") as o:
        o.write(f"% synthetic validation: {len(TE.ids)} test missions, {len(TU.ids)} tuning missions; "
                "reference tcond@c; whole methods against price (c=0) and pricec@.02 (c=.02)\n")
        for f in POOL_ROWS:
            res = {c: compare(TE.net(f"tcond@{c:g}", c), chosen[(f, c)][0])
                   for c in (0.0, 0.02) if (f, c) in chosen and chosen[(f, c)][0] is not None}
            o.write(LABEL[f] + " & " + row_cells(res) + "\\\\\n")
        o.write("\\addlinespace\n")
        for f in WHOLE_ROWS:
            res = {}
            for c, rf in whole_ref.items():
                if (f, c) in chosen and chosen[(f, c)][0] is not None and rf in TE.F:
                    res[c] = compare(TE.net(rf, c), chosen[(f, c)][0])
            o.write(LABEL[f] + " & " + row_cells(res) + "\\\\\n")
    print(f"\nwrote {path}")


# --------------------------------------------------------------------------- #
# Yosemite
# --------------------------------------------------------------------------- #
def yosemite_mode(d, tab):
    rows = read_dir(d)
    INC = np.genfromtxt(INC_FILE, delimiter=",", skip_header=1)
    settings = sorted({(r["tag"], int(r["K"]), int(r["T"])) for r in rows})
    print(f"settings {len(settings)}: {settings}")
    S = {}
    for s in settings:
        sub = [r for r in rows if (r["tag"], int(r["K"]), int(r["T"])) == s]
        S[s] = make_block(sub, f"{s[0]} K={s[1]} T={s[2]}")
    common = None
    for s in S:
        ids = set(S[s].ids)
        common = ids if common is None else common & ids
    common = sorted(common)
    print(f"incidents complete in all settings: {len(common)}")
    if len(common) != 213 or len(settings) != 12:
        print(f"WARNING: {len(common)} incidents and {len(settings)} settings, the protocol has 213 and 12")
    if not common:
        raise SystemExit("no incident complete in all settings")
    parity = {i: int(INC[i][0]) % 2 for i in common}
    par_arr = np.array([parity[i] for i in common])

    def vec_for(s, f, c):
        """net vector over `common` of the member chosen on the other parity half, per half"""
        B = S[s]
        cands = [m for m in members(B.methods, f, c)]
        if not cands:
            return None, {}
        vec = np.zeros(len(common))
        picks = {}
        pos = [B.pos[i] for i in common]
        for h in (0, 1):
            tune = np.array([parity[i] != h for i in common])
            tgt = np.array([parity[i] == h for i in common])
            mean_net = {}
            for m in cands:
                nv = B.net(m, c)[pos]
                mean_net[m] = nv[tune].mean()
            b = best_member(cands, mean_net)
            vec[tgt] = B.net(b, c)[pos][tgt]
            picks[h] = b
        return vec, picks

    def ref_vec(s, c):
        B = S[s]
        name = f"tcond@{c:g}"
        if name not in B.F:
            return None
        return B.net(name, c)[[B.pos[i] for i in common]]

    print("\n== Mean F and mean lost weight over settings and common incidents")
    allm = sorted({m for s in S for m in S[s].methods})
    for m in allm:
        F = [S[s].F[m][[S[s].pos[i] for i in common]].mean() for s in S if m in S[s].F]
        L = [S[s].LW[m][[S[s].pos[i] for i in common]].mean() for s in S if m in S[s].F]
        print(f"  {m:14s} F {np.mean(F):.4f}  lw {np.mean(L):.3f}  (over {len(F)} settings)")

    print("\n== Chosen parameters per setting (other parity half: half 0 | half 1)")
    for s in S:
        for c in (0.0, 0.02):
            for f in ("cap", "const", "state", "tmean", "tsamp"):
                _, pk = vec_for(s, f, c)
                if pk:
                    print(f"  {s} c={c:g} {f:6s} {pk.get(0)} | {pk.get(1)}")

    results = {}
    for c in CS:
        for f in POOL_ROWS:
            a_list, b_list, used = [], [], []
            for s in S:
                ra = ref_vec(s, c)
                if ra is None:
                    continue
                vb, _ = vec_for(s, f, c)
                if vb is None:
                    continue
                a_list.append(ra)
                b_list.append(vb)
                used.append(s)
            if not a_list:
                continue
            a = np.mean(a_list, 0)
            b = np.mean(b_list, 0)
            results[(f, c)] = compare(a, b)
            results[(f, c)]["settings"] = len(used)
            print(f"  c={c:g} " + line(f"{f:8s} (pooled, {len(used)} settings)", results[(f, c)]))

    print("\n== Per-setting primary comparison, tcond@c against constant price (other parity half)")
    for s in S:
        for c in (0.0, 0.02):
            ra = ref_vec(s, c)
            vb, _ = vec_for(s, "const", c)
            if ra is None or vb is None:
                print(f"  {s} c={c:g}: missing")
                continue
            print(f"  {s} c={c:g} " + line("", compare(ra, vb)).split(": ", 1)[1])

    os.makedirs(tab, exist_ok=True)
    path = os.path.join(tab, "pool_yosemite.tex")
    with open(path, "w") as o:
        o.write(f"% Yosemite pool runs: {len(S)} settings, {len(common)} incidents (bootstrap unit); "
                "reference tcond@c; parameters chosen per setting on the other half of the years\n")
        for f in POOL_ROWS:
            o.write(LABEL[f] + " & " + row_cells({c: results[(f, c)] for c in (0.0, 0.02)
                                                  if (f, c) in results}) + "\\\\\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    y = sub.add_parser("yosemite")
    y.add_argument("dir")
    y.add_argument("--tab", default=TAB_DEFAULT)
    s = sub.add_parser("synth")
    s.add_argument("tuning")
    s.add_argument("test")
    s.add_argument("--tab", default=TAB_DEFAULT)
    args = ap.parse_args()
    if args.mode == "yosemite":
        yosemite_mode(args.dir, args.tab)
    else:
        synth_mode(args.tuning, args.test, args.tab)
