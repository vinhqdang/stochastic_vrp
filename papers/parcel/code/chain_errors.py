"""Where dependent chains fail (secondary, descriptive). Reads results/raw/eval_team_*.jsonl[.gz]."""
import collections
import glob
import gzip
import json
import pathlib
R = pathlib.Path(__file__).resolve().parent / "results"
out = {}
for m in ("gemma", "llama", "gemini"):
    p = R / "raw" / f"eval_team_{m}.jsonl"
    fh = open(p) if p.exists() else gzip.open(str(p) + ".gz", "rt")
    ch = collections.defaultdict(dict)
    for l in fh:
        r = json.loads(l)
        if not r.get("error"):
            ch[(r["arm"], r["id"])][r["agent"]] = r
    out[m] = {}
    for arm in ("all_docs", "edge_adaptive", "shared_ce_k3", "rcr_256", "rcr_512", "pr_ce_k1", "pr_ce_k2", "oracle"):
        c = [v for (a, _), v in ch.items() if a == arm and len(v) == v[1]["n_agents"]]
        full = [v for v in c if all(r["gold_delivered"] for r in v.values())]
        acc = lambda x: sum(v[v[1]["n_agents"]]["correct"] for v in x) / len(x) if x else None
        unk = sum(any("unknown" in r["pred"].lower() for a, r in v.items() if a < r["n_agents"]) for v in c)
        out[m][arm] = {"n": len(c), "all_gold": len(full) / len(c), "acc_all_gold": acc(full),
                       "acc_missing": acc([v for v in c if v not in full]), "upstream_unknown": unk / len(c)}
        print(m, arm, {k: round(v, 3) if v is not None else None for k, v in out[m][arm].items()})
(R / "summary_chain_errors.json").write_text(json.dumps(out, indent=2))
