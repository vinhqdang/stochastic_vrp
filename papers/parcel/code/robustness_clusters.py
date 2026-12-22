"""Clusters of instances that share a self-contained sub-question, and tests that resample them."""
import numpy as np

from musique_benchmark import norm
from team_benchmark import eval_instances

B = 10000


def test(d, cl):
    """Bootstrap interval and sign-flip p over clusters; the statistic is the mean over instances."""
    ks = sorted(set(cl))
    s = np.array([sum(x for x, c in zip(d, cl) if c == k) for k in ks])
    m = np.array([cl.count(k) for k in ks])
    rng = np.random.default_rng(0)
    i = rng.integers(0, len(ks), (B, len(ks)))
    b = s[i].sum(1) / m[i].sum(1)
    flip = (rng.choice([-1, 1], (B, len(ks))) * s).sum(1)
    return {"diff": sum(d) / len(d), "ci95": np.percentile(b, [2.5, 97.5]).tolist(),
            "p": float(((np.abs(flip) >= abs(s.sum()) - 1e-9).sum() + 1) / (B + 1))}


def clusters(setting, ids):
    parent = {i["id"]: i["id"] for i in eval_instances(setting)}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    seen = {}
    for v in eval_instances(setting):
        for s in v["subs"]:
            if "#" not in s["q"]:
                parent[find(v["id"])] = find(seen.setdefault(norm(s["q"]), v["id"]))
    return [find(i) for i in ids]
