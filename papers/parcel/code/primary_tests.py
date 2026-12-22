"""Pre-registered primary tests H1-H4 (ijcai/PREREGISTRATION.md) from the two analysis summaries.

  python3 primary_tests.py --indep results/summary_X.json --team results/summary_Y.json --out OUT.json

H1, H3, H4: sign-flip p with Holm correction over the three. H2: lower 95% limit above -0.05.
"""
import argparse
import json

MARGIN = -0.05
TESTS = {"H1": ("indep", "pr_ce_k2", "shared_ce_k3"), "H2": ("indep", "pr_ce_k2", "broadcast"),
         "H3": ("indep", "pr_ce_k2", "rcr_256"), "H4": ("team", "pr_ce_k2", "edge_adaptive")}


def holm(ps):
    """Holm-adjusted p values, keyed as the input."""
    adj, running = {}, 0.0
    for i, k in enumerate(sorted(ps, key=ps.get)):
        running = max(running, min(1.0, (len(ps) - i) * ps[k]))
        adj[k] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    for a in ("--indep", "--team", "--out"):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    s = {"indep": json.load(open(args.indep)), "team": json.load(open(args.team))}
    assert s["indep"]["model"] == s["team"]["model"]
    res = {}
    for h, (setting, a, b) in TESTS.items():
        res[h] = next(dict(r) for r in s[setting]["paired"] if (r["A"], r["B"]) == (a, b))
    adj = holm({h: res[h]["p"] for h in ("H1", "H3", "H4")})
    for h, r in res.items():
        if h == "H2":
            r["non_inferior"] = r["ci95"][0] > MARGIN
            verdict = f"non-inferior at 5 points: {r['non_inferior']}"
        else:
            r["p_holm"] = adj[h]
            verdict = f"p={r['p']:.4f} Holm={adj[h]:.4f}"
        print(f"{h} {r['A']} - {r['B']}: {100 * r['diff']:+.1f} "
              f"[{100 * r['ci95'][0]:+.1f}, {100 * r['ci95'][1]:+.1f}] n={r['n_pairs']} "
              f"dropped={r['n_dropped']} {verdict}")
    json.dump({"model": s["indep"]["model"], "tests": res}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
