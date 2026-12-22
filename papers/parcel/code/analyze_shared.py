"""Amendments 5 and 6: second benchmark (2Wiki teams) and stronger shared contexts.

    python3 analyze_shared.py            # results/summary_shared.json (about two minutes)
    python3 analyze_shared.py --table    # jaamas/tables/{wiki,timing}.tex from the summary

2Wiki score: mean of agents 3 and 4. MuSiQue score: the last agent. Bill: prompt tokens of the agents
that receive documents, with document text already sent to an earlier agent priced at g. Tokens per
document word are fitted per model on the prompts of the same run. all_docs is billed as if its order
were fixed, which a real system would do.
"""
import collections
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from musique_benchmark import norm
from pipeline_agents import bootstrap_ci, sign_flip_p
from robustness_clusters import clusters, test
from team_benchmark import WIKI_ARMS, eval_instances, load_rows
from wiki2 import answer_correct

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "results/raw"
MODELS = ["gemma", "llama", "gemini"]
LINK = ["shared_link_g50", "shared_link_g10",                  # Amendment 7
        "shared_link2_g50", "shared_link2_g10"]                # Amendment 8, the rule reported
SHARED = {"shared_ce_k3", "shared_cov_g50", "shared_cov_g10", "all_docs", *LINK}
TEAM = ["all_docs", "oracle", "shared_ce_k3", "shared_cov_g50", "shared_cov_g10", "grow_k2", "pr_ce_k1", "pr_ce_k2", *LINK]
PAIRS = [("pr_ce_k2", "shared_cov_g50"), ("pr_ce_k2", "shared_cov_g10"), ("pr_ce_k2", "grow_k2"),
         ("grow_k2", "shared_cov_g10"), ("pr_ce_k2", "shared_ce_k3"), ("pr_ce_k2", "all_docs"),
         ("grow_k2", "all_docs"), ("pr_ce_k2", "rcr_256"), ("pr_ce_k2", "pr_ce_k1"),
         ("pr_ce_k2", "shared_link_g50"), ("pr_ce_k2", "shared_link_g10"), ("grow_k2", "shared_link_g10"),
         ("shared_link_g10", "shared_cov_g10"),
         ("pr_ce_k2", "shared_link2_g50"), ("pr_ce_k2", "shared_link2_g10"), ("grow_k2", "shared_link2_g10"),
         ("shared_link2_g10", "shared_cov_g10")]


def words(inst):
    return {p["idx"]: len((p["title"] + " " + p["text"]).split()) for p in inst["paragraphs"]}


def bill(rows, w, slope, g, arm):
    """Token equivalents for one instance and arm."""
    seen, total = set(), 0.0
    for r in rows:
        total += r["prompt_tokens"]
        if arm in SHARED or arm == "grow_k2":
            total -= (1 - g) * slope * sum(w[i] for i in r["delivered"] if i in seen)
            seen |= set(r["delivered"])
    return total


def load(setting, model):
    inst = {i["id"]: i for i in eval_instances(setting)}
    files = ["wiki"] if setting == "wiki" else ["team", "team2"]
    rows = [r for f in files for r in load_rows(RAW / f"eval_{f}_{model}.jsonl").values()]
    err = sum(bool(r.get("error")) for r in rows)
    by = collections.defaultdict(dict)
    for r in rows:
        if not r.get("error"):
            by[r["arm"], r["id"]][r["agent"]] = r
    if setting == "wiki":                  # rerun only where the set changed; elsewhere the prompts are identical
        for g in ("g50", "g10"):
            for i in inst:
                if not by[f"shared_link2_{g}", i]:
                    by[f"shared_link2_{g}", i] = by[f"shared_link_{g}", i]
    return inst, by, err


def run(setting, model):
    inst, by, err = load(setting, model)
    ids, wiki = sorted(inst), setting == "wiki"
    arms = WIKI_ARMS + LINK if wiki else TEAM
    W = {i: words(inst[i]) for i in ids}
    full = lambda a, i: len(by[a, i]) == len(inst[i]["subs"])
    X, y = [], []
    for (a, i), v in by.items():
        for r in v.values():
            X.append([sum(W[i][k] for k in r["delivered"]), 1]); y.append(r["prompt_tokens"])
    slope = float(np.linalg.lstsq(np.array(X, float), np.array(y, float), rcond=None)[0][0])
    score, exact, out = {}, {}, {"errors": err, "tokens_per_word": slope, "arms": {}, "pairs": {}}
    for a in arms:
        ok = [i for i in ids if full(a, i)]
        s = {}
        for i in ok:
            v = by[a, i]
            s[i] = (np.mean([answer_correct(inst[i], j, v[j + 1]["pred"]) for j in (2, 3)]) if wiki
                    else float(bool(v[len(v)]["correct"])))
        score[a] = s
        docs = {i: [by[a, i][j] for j in sorted(by[a, i]) if not (wiki and j == 5)] for i in ok}
        d = {"n": len(ok), "score": float(np.mean(list(s.values()))),
             "gold": float(np.mean([bool(r["gold_delivered"]) for i in ok for r in docs[i]])),
             "paragraphs": float(np.mean([len(r["delivered"]) for i in ok for r in docs[i]])),
             "bill": {g: float(np.mean([bill(docs[i], W[i], slope, g, a) for i in ok])) for g in (1, .5, .1)},
             "cached": sum(r.get("cached_tokens", 0) for i in ok for r in docs[i])}
        if wiki:
            d["decision"] = float(np.mean([answer_correct(inst[i], 4, by[a, i][5]["pred"]) for i in ok]))
        if not wiki:       # exact match instead of containment, last agent
            e = {i: float(norm(by[a, i][len(inst[i]["subs"])]["pred"]) in
                          {norm(x) for x in [inst[i]["answer"], *inst[i]["aliases"]]}) for i in ok}
            exact[a], d["exact"] = e, float(np.mean(list(e.values())))
        dep = [r for i in ok for r in docs[i] if "#" in r["q_raw"]]
        d["gold_dep"] = float(np.mean([bool(r["gold_delivered"]) for r in dep]))
        d["gold_self"] = float(np.mean([bool(r["gold_delivered"]) for i in ok for r in docs[i] if "#" not in r["q_raw"]]))
        out["arms"][a] = d
    cl = None if wiki else dict(zip(ids, clusters("team", ids)))
    for a, b in PAIRS:
        if a not in arms or b not in arms:
            continue
        both = [i for i in ids if i in score[a] and i in score[b]]
        d = [float(score[a][i] - score[b][i]) for i in both]
        out["pairs"][f"{a} - {b}"] = r = {"n": len(d), "diff": float(np.mean(d)), "ci95": list(bootstrap_ci(d)),
                                          "p": sign_flip_p(d)}
        if cl:
            r["cluster"] = test(d, [cl[i] for i in both])
            e = [exact[a][i] - exact[b][i] for i in both]
            r["exact"] = {"diff": float(np.mean(e)), "ci95": list(bootstrap_ci(e)), "p": sign_flip_p(e)}
        if wiki:
            e = [float(answer_correct(inst[i], 4, by[a, i][5]["pred"])) - answer_correct(inst[i], 4, by[b, i][5]["pred"])
                 for i in both]
            r["decision"] = {"diff": float(np.mean(e)), "ci95": list(bootstrap_ci(e)), "p": sign_flip_p(e)}
    return out


def tables(S):
    T = HERE.parent / "jaamas/tables"
    name = {"none": "Nothing", "all_docs": "Everything (10)", "oracle": "Labelled evidence",
            "shared_ce_k3": "Fixed shared, summed CE, 3", "shared_cov_g50": "Fixed shared, covering, 3",
            "shared_cov_g10": "Fixed shared, covering, 6", "grow_k2": "Growing shared, CE top 2",
            "shared_link2_g50": "Fixed shared, links, 3", "shared_link2_g10": "Fixed shared, links, 6",
            "pr_ce_k1": "Per receiver, CE top 1", "pr_ce_k2": "Per receiver, CE top 2", "rcr_256": "Router, 256 tokens"}
    L = ["% generated by code/analyze_shared.py", "\\begin{tabular}{@{}l" + "r" * 10 + "@{}}\\toprule",
         "& \\multicolumn{2}{c}{Gemma} & \\multicolumn{2}{c}{Llama} & \\multicolumn{2}{c}{Gemini} & & \\multicolumn{3}{c}{Bill at $\\gamma=$}\\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(l){9-11}",
         "Policy & Facts & Dec. & Facts & Dec. & Facts & Dec. & Del. & 1 & 0.5 & 0.1\\\\\\midrule"]
    for a in ["none", "all_docs", "shared_ce_k3", "shared_cov_g50", "shared_cov_g10", "shared_link2_g50", "shared_link2_g10", "grow_k2", "rcr_256", "pr_ce_k1", "pr_ce_k2", "oracle"]:
        d = [S["wiki"][m]["arms"][a] for m in MODELS]
        L.append(f"{name[a]} & ".replace(",", "{,}") + " & ".join(f"{100*x['score']:.1f} & {100*x['decision']:.1f}" for x in d)
                 + f" & {100*d[0]['gold']:.0f} & " + " & ".join(f"{v:,.0f}".replace(",", "{,}") for v in d[0]["bill"].values()) + "\\\\")
    (T / "wiki.tex").write_text("\n".join(L + ["\\botrule\\end{tabular}"]) + "\n")
    rows = [("pr_ce_k2 - shared_cov_g50", "Per receiver $-$ covering, bill matched at 0.5"),
            ("pr_ce_k2 - shared_cov_g10", "Per receiver $-$ covering, bill matched at 0.1"),
            ("grow_k2 - shared_cov_g10", "Growing $-$ covering, bill matched at 0.1"),
            ("pr_ce_k2 - grow_k2", "Per receiver $-$ growing"),
            ("pr_ce_k2 - shared_link2_g10", "Per receiver $-$ links, bill matched at 0.1"),
            ("grow_k2 - shared_link2_g10", "Growing $-$ links, bill matched at 0.1"),
            ("shared_link2_g10 - shared_cov_g10", "Links $-$ covering, both matched at 0.1")]
    L = ["% generated by code/analyze_shared.py", "\\begin{tabular}{@{}lrrr@{}}\\toprule", "Comparison & Gemma & Llama & Gemini\\\\\\midrule"]
    for s, t in (("wiki", "2Wiki teams, agents 3 and 4 ($200$ instances)"), ("team", "MuSiQue teams, final answer ($120$ instances)")):
        L.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{t}}}}}\\\\")
        for k, n in rows:
            c = []
            for m in MODELS:
                r = S[s][m]["pairs"][k]
                c.append(f"${100*r['diff']:+.1f}$ [${100*r['ci95'][0]:.1f}$, ${100*r['ci95'][1]:.1f}$]")
            L.append(f"{n} & " + " & ".join(c) + "\\\\")
    (T / "timing.tex").write_text("\n".join(L + ["\\botrule\\end{tabular}"]) + "\n")


if __name__ == "__main__":
    if "--table" in sys.argv:              # from the stored summary
        tables(json.load(open(HERE / "results/summary_shared.json")))
        sys.exit()
    jobs = [(s, m) for s in ("wiki", "team") for m in MODELS]
    with ProcessPoolExecutor(3) as ex:
        res = dict(zip(jobs, ex.map(run, *zip(*jobs))))
    S = {s: {m: res[s, m] for m in MODELS} for s in ("wiki", "team")}
    for m in MODELS:
        fam = {"H5": S["wiki"][m]["pairs"]["pr_ce_k2 - shared_cov_g50"],
               "H6": S["wiki"][m]["pairs"]["pr_ce_k2 - shared_cov_g10"],
               "H7": S["team"][m]["pairs"]["pr_ce_k2 - shared_cov_g10"]}
        run_max = 0
        for k, h in enumerate(sorted(fam, key=lambda h: fam[h]["p"])):
            run_max = max(run_max, min(1, (3 - k) * fam[h]["p"]))
            fam[h]["holm"] = run_max
        h8 = S["wiki"][m]["pairs"]["pr_ce_k2 - grow_k2"]
        h8["noninferior"] = h8["ci95"][0] > -.05
        S.setdefault("tests", {})[m] = {**{h: [round(v["diff"], 4), [round(c, 4) for c in v["ci95"]], v["holm"]]
                                           for h, v in fam.items()},
                                        "H8": [round(h8["diff"], 4), [round(c, 4) for c in h8["ci95"]], h8["noninferior"]]}
    json.dump(S, open(HERE / "results/summary_shared.json", "w"), indent=1)
    for s in ("wiki", "team"):
        for m in MODELS:
            print(f"== {s} {m} errors {S[s][m]['errors']} tok/word {S[s][m]['tokens_per_word']:.2f}")
            for a, d in S[s][m]["arms"].items():
                print(f"{a:15s} n={d['n']} {100*d['score']:5.1f} dec {100*d.get('decision', 0):5.1f} gold {d['gold']:.2f} "
                      f"par {d['paragraphs']:.1f} self {d['gold_self']:.2f} dep {d['gold_dep']:.2f} bill " + " ".join(f"{v:6.0f}" for v in d["bill"].values()) + f" cached {d['cached']}")
            for k, r in S[s][m]["pairs"].items():
                print(f"  {k:32s} {100*r['diff']:+5.1f} [{100*r['ci95'][0]:+.1f},{100*r['ci95'][1]:+.1f}] p={r['p']:.4f}",
                      {k2: [round(100 * r[k2]['diff'], 1), [round(100 * c, 1) for c in r[k2]['ci95']], round(r[k2]['p'], 4)]
                       for k2 in ("cluster", "exact", "decision") if k2 in r})
    print(json.dumps(S["tests"], indent=0))
