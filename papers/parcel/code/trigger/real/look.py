import json,statistics as s,collections
G=collections.defaultdict(list)
for l in open('gen.jsonl'):r=json.loads(l);G[r['m']].append(r)
for m,v in G.items():print(f"{m:10s} n={len(v)} first {s.median(r['first'] or 0 for r in v):.1f}s end {s.median(r['end'] for r in v):.1f}s max {max(r['end'] for r in v):.0f}s out {s.mean(r['pout'] for r in v):.0f} USD/1000 {1000*s.mean(r['cost'] for r in v):.2f}",dict(collections.Counter(r['fin'] for r in v)),dict(collections.Counter(r['prov'] for r in v)))
