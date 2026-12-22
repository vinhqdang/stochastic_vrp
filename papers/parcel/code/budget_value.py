"""What personalised budgets can gain with real relevance scores (Theorem "value of budgets").

A softmax over the cross-encoder scores of a receiver's 20 paragraphs, with one temperature
fitted on MuSiQue TRAIN, gives p_i(f) = P(f is the needed paragraph | scores). The expected
recall of sending the top b paragraphs, m_i(b) = sum of the b largest p_i(f), is concave and
nondecreasing, so the theorem applies with paragraphs as the unit of cost. For teams of n
receivers and B = n*k paragraphs we compare
  bound      (1-1/n) B (G-g), slopes of m_i at k from the right
  predicted  best split under m_i, minus uniform (greedy is optimal for concave curves)
  realised   the same difference in actual recall of the needed paragraph
All per receiver. Exploratory: not part of the preregistration. No API calls.
  python3 budget_value.py          # scores are cached in results/ce_logits.json.gz
"""
import gzip
import json
import math
import multiprocessing
import pathlib
import random

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / "results" / "ce_logits.json.gz"
N_CAL = 300          # one parameter is fitted
CHUNK = 20           # receivers scored between saves, so that an interrupted run resumes
SHARDS = 3


def shard_file(i):
    return HERE / "results" / f"ce_logits.part{i}.jsonl"


def build_cache(shard):
    import torch
    from sentence_transformers import CrossEncoder
    from musique_benchmark import load_instances
    from rcr_baseline import ptext, norm_par, resolved_subqs, train_partitions
    torch.set_num_threads(1)
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
    jobs = []
    parts = train_partitions()
    for r in parts["scorer_check"][:N_CAL]:
        ps = [norm_par(p) for p in r["paragraphs"]]
        q, g = random.Random(r["id"]).choice(resolved_subqs(r))
        jobs.append(("cal", r["id"], q, ps, g))
    for r in load_instances(None):
        for a in r["agents"]:
            jobs.append(("test", r["id"], a["q"], r["paragraphs"], a["needs"]))
    jobs = jobs[shard::SHARDS]
    part_file = shard_file(shard)
    done = [json.loads(x) for x in open(part_file)] if part_file.exists() else []
    for c in range(len(done), len(jobs), CHUNK):
        block = jobs[c:c + CHUNK]
        s = ce.predict([(q, ptext(p)) for _, _, q, ps, _ in block for p in ps], batch_size=64,
                       activation_fn=torch.nn.Identity(), show_progress_bar=False)
        k = 0
        with open(part_file, "a") as fh:
            for part, iid, q, ps, g in block:
                row = {"part": part, "id": iid, "s": [round(float(x), 4) for x in s[k:k + len(ps)]],
                       "gold": [p["idx"] for p in ps].index(g)}
                k += len(ps)
                done.append(row)
                fh.write(json.dumps(row) + "\n")


def merge():
    rows = [json.loads(x) for i in range(SHARDS) for x in open(shard_file(i))]
    with gzip.open(CACHE, "wt") as fh:
        json.dump(rows, fh)


def softmax(s, t):
    m = max(s)
    e = [math.exp((x - m) / t) for x in s]
    z = sum(e)
    return [x / z for x in e]


def fit_temperature(rows):
    grid = [0.5 * 1.05 ** i for i in range(80)]
    return min(grid, key=lambda t: -sum(math.log(max(softmax(r["s"], t)[r["gold"]], 1e-12))
                                        for r in rows))


def team_stats(team, k):
    n, B = len(team), len(team) * k
    slopes = [r["p"][k] for r in team]                    # right slope of m_i at k
    bound = (1 - 1 / n) * B * (max(slopes) - min(slopes))
    flat = sorted(((p, i, b) for i, r in enumerate(team) for b, p in enumerate(r["p"])),
                  key=lambda x: (-x[0], x[2]))[:B]
    alloc = [0] * n
    for _, i, _ in flat:
        alloc[i] += 1
    pred = sum(x[0] for x in flat) - sum(sum(r["p"][:k]) for r in team)
    real = sum((r["rank"] < a) - (r["rank"] < k) for r, a in zip(team, alloc))
    return bound / n, pred / n, real / n


def main():
    if not CACHE.exists():
        with multiprocessing.get_context("spawn").Pool(SHARDS) as pool:
            pool.map(build_cache, range(SHARDS))
        merge()
    rows = json.load(gzip.open(CACHE, "rt"))
    cal, test = ([r for r in rows if r["part"] == x] for x in ("cal", "test"))
    t = fit_temperature(cal)
    for r in test:
        order = sorted(range(len(r["s"])), key=lambda i: -r["s"][i])
        p = softmax(r["s"], t)
        r["p"] = [p[i] for i in order]
        r["rank"] = order.index(r["gold"])
    res = {"temperature": t, "n_calibration": len(cal), "n_receivers": len(test), "rows": []}
    top = [(r["p"][0], r["rank"] == 0) for r in test]
    res["mean_top1_probability"] = sum(a for a, _ in top) / len(top)
    res["top1_recall"] = sum(b for _, b in top) / len(top)
    print({k: v for k, v in res.items() if k != "rows"})
    by = {}
    for r in test:
        by.setdefault(r["id"], []).append(r)
    rng = random.Random(0)
    for n in (2, 8, 16):
        # n=2: the instances themselves; larger teams: random draws of distinct receivers
        teams = [v[:2] for v in by.values()] if n == 2 else \
            [rng.sample(test, n) for _ in range(2000)]
        for k in (1, 2, 3):
            st = [team_stats(x, k) for x in teams]
            m = [sum(c) / len(st) for c in zip(*st)]
            base = sum(sum(r["rank"] < k for r in x) / n for x in teams) / len(teams)
            boots = []
            if n == 2:
                boots = sorted(sum(rng.choices([s[2] for s in st], k=len(st))) / len(st)
                               for _ in range(4000))
            else:   # resample receivers, then draw teams
                for _ in range(200):
                    pool = rng.choices(test, k=len(test))
                    boots.append(sum(team_stats(rng.sample(pool, n), k)[2]
                                     for _ in range(200)) / 200)
                boots.sort()
            lo, hi = boots[int(.025 * len(boots))], boots[int(.975 * len(boots)) - 1]
            assert all(p <= b + 1e-9 for b, p, _ in st)
            row = {"n": n, "k": k, "teams": len(teams), "uniform_recall": base, "bound": m[0],
                   "predicted": m[1], "realised": m[2], "ci95": [lo, hi]}
            res["rows"].append(row)
            print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in row.items()},
                  [round(lo, 4), round(hi, 4)])
    (HERE / "results" / "summary_budget_value.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
