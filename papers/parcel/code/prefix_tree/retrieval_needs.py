import json,sys,bm25s
from datasets import load_dataset
for name in('nfcorpus','scifact'):
    C=load_dataset(f'BeIR/{name}','corpus');C=C[list(C)[0]];Q=load_dataset(f'BeIR/{name}','queries');Q=Q[list(Q)[0]]
    txt=[(r['title']+' '+r['text']).strip() for r in C];r=bm25s.BM25();r.index(bm25s.tokenize(txt,stopwords='en',show_progress=False),show_progress=False)
    q=[x['text'] for x in Q];ids,sc=r.retrieve(bm25s.tokenize(q,stopwords='en',show_progress=False),k=30,show_progress=False)
    R=[[int(i) for i,s in zip(a,b) if s>0] for a,b in zip(ids,sc)]
    json.dump(dict(q=q,R=R,w=[max(1,int(len(t.split())*1.35)) for t in txt]),open(name+'.json','w'));json.dump(txt,open(name+'_txt.json','w'));print(name,len(txt),len(q),flush=True)
