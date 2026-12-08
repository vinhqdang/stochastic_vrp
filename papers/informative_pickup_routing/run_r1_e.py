"""R1-e: joint-event ceiling. Tabulates, per city, joint events under the snapshot-adjacent bays (`current`, the base rule),
random bays (3 seeds) and depot bays from the archived E2 audit sensitivity files.  No new run.
Headline cell = both ends, 8-minute response, 4 standbys (the 23-32 percent of the abstract); `all8` sums the eight design cells.
Output: manuscript_results/r1/r1e_joint_ceiling.csv and .md
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
E2 = HERE / "manuscript_results" / "phase2" / "e2"
OUT = HERE / "manuscript_results" / "r1"
NAMES = {"jl": "Jilin", "yt": "Yantai", "sh": "Shanghai", "hz": "Hangzhou", "cq": "Chongqing"}


def main():
    rows = []
    for c, name in NAMES.items():
        d = pd.read_csv(E2 / f"audit_sens_{c}.csv")
        p = d[d.axis == "placement"]
        for v in ("current", "random0", "random1", "random2", "depot"):
            q = p[p.value == v]
            head = q[(q.strict_open == 1) & (q.response == 8) & (q.standbys == 4)].iloc[0]
            rows.append({"city": name, "placement": v, "snapshots": int(head.snapshots),
                         "joint_headline": int(head.joint), "joint_headline_share": head.joint / head.snapshots,
                         "joint_all8": int(q.joint.sum()), "new_edge_all8": int(q.new_edge.sum()),
                         "joint_closing_only_8_4": int(q[(q.strict_open == 0) & (q.response == 8)
                                                         & (q.standbys == 4)].joint.iloc[0])})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "r1e_joint_ceiling.csv", index=False)
    lines = ["| city | snapshots | base (current bays) | random bays, min-max | depot | base share | random share range |",
             "|---|---|---|---|---|---|---|"]
    for name in NAMES.values():
        s = t[t.city == name].set_index("placement")
        r = s.loc[["random0", "random1", "random2"]]
        lines.append(f"| {name} | {s.loc['current','snapshots']} | {s.loc['current','joint_headline']} | "
                     f"{r.joint_headline.min()}-{r.joint_headline.max()} | {s.loc['depot','joint_headline']} | "
                     f"{100*s.loc['current','joint_headline_share']:.1f}% | "
                     f"{100*r.joint_headline_share.min():.1f}-{100*r.joint_headline_share.max():.1f}% |")
    lines += ["", "All eight design cells summed (joint events):", "",
              "| city | base | random0 | random1 | random2 | depot |", "|---|---|---|---|---|---|"]
    tot = {}
    for name in NAMES.values():
        s = t[t.city == name].set_index("placement").joint_all8
        tot[name] = s
        lines.append(f"| {name} | {s['current']} | {s['random0']} | {s['random1']} | {s['random2']} | {s['depot']} |")
    pooled = pd.DataFrame(tot).sum(axis=1)
    lines.append(f"| Pooled | {pooled['current']} | {pooled['random0']} | {pooled['random1']} | {pooled['random2']} | {pooled['depot']} |")
    (OUT / "r1e_joint_ceiling.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
