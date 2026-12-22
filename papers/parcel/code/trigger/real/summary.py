import json,glob,numpy as np
for k,nm in((1,'refund'),(0,'no refund'),('i','refund, in-sample')):
    R={r['rep']:r['res'] for f in glob.glob(f'c{k}_*.jsonl') for r in map(json.loads,open(f))};B=[];cells=list(R[1])
    A={v:[] for v in('all','one','common')};H=[];bad=0
    for r,x in R.items():
        if r==0:continue
        row=[]
        for c in cells:
            y=x[c];b=min(y[v] for v in('all','one','common'))
            row.append(1-y['ours']/b if np.isfinite(y['ours']) and np.isfinite(b) else np.nan)
            bad+=not np.isfinite(y['ours'])
        H.append(row)
        for v in A:A[v].append([1-x[c]['ours']/x[c][v] if np.isfinite(x[c][v]) and np.isfinite(x[c]['ours']) else np.nan for c in cells])
    H=np.array(H);m=np.nanmean(H,1);print(nm,'reps',len(H),'vs best rival mean %.1f%% [%.1f, %.1f]'%tuple(100*np.r_[m.mean(),np.percentile(m,[2.5,97.5])]),'ours unreachable cells',bad)
    print('  per cell',{c:round(100*np.nanmean(H[:,i]),1) for i,c in enumerate(cells)})
    for v in A:
        a=np.array(A[v]);q=np.nanmean(a,1) if 1 else 0;print('  vs',v,'%.1f [%.1f, %.1f]'%tuple(100*np.r_[np.nanmean(q),np.nanpercentile(q,[2.5,97.5])]),{c:round(100*np.nanmean(a[:,i]),0) for i,c in enumerate(cells)},'rival cannot',np.isnan(a).mean(0).round(2))
