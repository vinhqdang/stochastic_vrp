"""Input file for kv_sharing.py: prompts of the independent-receiver evaluation, with the paragraph
sets recorded in the preregistered run, plus 40 development receivers from MuSiQue train."""
import json
import pathlib
import random
import sys

from pipeline_agents import PROMPT_TAIL
from team_benchmark import dev_instances, eval_instances

RAW = pathlib.Path(__file__).resolve().parent / "results" / "raw" / "eval_indep_gemma.jsonl"
ctx = lambda ps: "\n\n".join(f"[{p['title']}] {p['text']}" for p in ps)


def rows(insts, sel):
    out = []
    for inst in insts:
        by = {p["idx"]: p for p in inst["paragraphs"]}
        for j, s in enumerate(inst["subs"]):
            order = sorted(by)
            random.Random(f"{inst['id']}|{j}").shuffle(order)
            c = {"all": ctx([by[i] for i in order]), "oracle": ctx([by[s["gold_idx"]]])}
            for arm in ("pr_ce_k1", "pr_ce_k2", "shared_ce_k3"):
                if sel:
                    c[arm] = ctx([by[i] for i in sel[inst["id"], arm, j + 1]])
            out.append({"id": inst["id"], "agent": j + 1, "answer": s["answer"], "contexts": c,
                        "question": f"Question: {s['q']}\n\n{PROMPT_TAIL}"})
    return out


sel = {(r["id"], r["arm"], r["agent"]): r["delivered"] for r in map(json.loads, open(RAW))}
json.dump({"dev": rows(dev_instances("indep")[100:120], None), "eval": rows(eval_instances("indep"), sel)},
          open(sys.argv[1], "w"))
