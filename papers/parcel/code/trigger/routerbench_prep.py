import pandas as pd,numpy as np
d=pd.read_pickle('rb/routerbench_0shot.pkl');M=[c.split('|')[0] for c in d.columns if c.endswith('|total_cost')]
S=(d[M].apply(pd.to_numeric,errors='coerce').fillna(0).values>=.5);C=d[[m+'|total_cost' for m in M]].apply(pd.to_numeric,errors='coerce').values
C=np.where(np.isnan(C),np.nanmean(C,0),C);e=d['eval_name'].astype(str).values
np.savez('rb.npz',S=S,C=C,e=e.astype('U40'),M=np.array(M))
print(S.shape);f=pd.Series(e).str.replace(r'^mmlu-.*','mmlu',regex=True).str.replace(r'^(mtbench).*',r'\1',regex=True);print(f.value_counts().head(12).to_dict())
for i in np.argsort(C.mean(0)):print(f'{M[i]:45s} solve {S[:,i].mean():.3f} USD/1000 {1000*C[:,i].mean():.3f}')
