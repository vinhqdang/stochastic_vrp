"""python analyse.py DIR..: tuned comparison of the main experiment, bootstrap over incidents; prints everything and writes ../tables/*.tex, ../figures/*.pdf
Each parameter is chosen per setting and per drone cost c on the incidents of the other half of the years (even / odd), by the mean net value F - c * losses."""
import sys,glob,json,os,collections as c,numpy as np
from instances import INC
H=os.path.dirname(os.path.abspath(__file__));TAB=os.path.join(H,'../tables');FIG=os.path.join(H,'../figures')
NAME=c.OrderedDict(rkopen='Random keys, open routes',rkey='Random keys, closed routes',surv='Survival bound',level='Risk level',reserve='Reserve',const='Constant price',budget='Fleet budget, $k/n$',mix='Spare drone',old='Price before gain',closed='No one-way routes',even='Fleet budget, $K/T$',state='State price')
PUB=['rkopen','rkey','surv','level','reserve'];OWN=['state','const','closed','mix','old','budget','even']
NOC=['budget','mix','old','closed','even'] # not told the drone cost, compared at c=0 only
TAG=['none','base','high','uneven'];TN=dict(none='None',base='Base',high='High',uneven='Uneven');CS=[0,.005,.02,.05]
fam=lambda m:dict(surv5='surv',surv2='surv',surv0='surv',surv15='surv',sres='reserve',rkeyp='rkey',rkopenp='rkopen',smix='mix').get(m.split('@')[0],m.split('@')[0])
def load(dirs):
    D=c.defaultdict(lambda:c.defaultdict(lambda:c.defaultdict(list)))
    for d in dirs:
        for p in sorted(glob.glob(d+'/*.jsonl')+glob.glob(d+'/*.part')):
            for l in open(p):
                try:r=json.loads(l)
                except ValueError:continue
                D[r['tag'],r['K'],r['T']][r['m']][r['i']].append((r['F'],r['hit'],r['lost'],r['lw'],r['sec']))
    out={}
    for s,d in D.items():
        ids=sorted(set.intersection(*[set(v) for v in d.values()]))
        if ids:out[s]=(ids,{m:np.array([np.mean(v[i],0) for i in ids]) for m,v in d.items()})
    return out
def net(x,co,z=0):return x[...,z]-co*x[...,3]
def ours(X,co):return X['price' if co==0 else f'pricec@{co:g}']
def tuned(ids,X,f,co):
    par=np.array([int(INC[i][0])%2 for i in ids]);ms=[m for m in X if fam(m)==f];ms=[f'state@{co:g}'] if f=='state' else ms;out=np.zeros_like(X[ms[0]]);pick=[]
    for h in(0,1):
        if (par==h).any():
            b=max(ms,key=lambda m:net(X[m][par!=h],co).mean());out[par==h]=X[b][par==h];pick.append(b)
    return out,pick
def boot(a,b,ids,n=5000):
    """relative gain (%) of mean a over mean b; incidents are drawn with replacement"""
    a,b=np.asarray(a),np.asarray(b);g=np.random.default_rng(1).integers(0,len(a),(n,len(a)));return 100*(a.mean()/b.mean()-1),*np.percentile(100*(a[g].mean(1)/b[g].mean(1)-1),[2.5,97.5])
num=lambda x:f'{x:+.1f}'.replace('-','$-$').replace('+','$+$')
n0=lambda x:f'{x:.1f}'.replace('-','$-$')
ci=lambda b:f'{num(b[0])} [{n0(b[1])}, {n0(b[2])}]'
star=lambda b:('\\textbf{%s}'%num(b[0]) if b[1]>0 else '\\underline{%s}'%num(b[0]) if b[2]<0 else num(b[0]))
def pooled(D,S,f,co,z=0,only=lambda s:True):
    """mean over settings of the outcome of each incident, ours and f"""
    T=[s for s in S if only(s)];ids=sorted(set.intersection(*[set(D[s][0]) for s in T]));a=[];b=[]
    for s in T:
        I,X=D[s];ix=[I.index(i) for i in ids];a.append(net(ours(X,co),co,z)[ix]);b.append(net(tuned(I,X,f,co)[0],co,z)[ix])
    return boot(np.mean(a,0),np.mean(b,0),ids)
if __name__=='__main__':
    D=load(sys.argv[1:]);S=[(t,K,T) for t in TAG for T in(6,12) for K in(1,2,4) if (t,K,T) in D];os.makedirs(TAB,exist_ok=True);os.makedirs(FIG,exist_ok=True)
    F=[f for f in NAME if all(any(fam(m)==f for m in D[s][1]) for s in S)];print('settings',len(S),'incidents',sorted({len(D[s][0]) for s in S}))
    L=[]
    for s in S:
        ids,X=D[s];p=X['price'];r=[boot(p[:,0],tuned(ids,X,f,0)[0][:,0],ids) for f in F];print(s,'F %.4f hit %.3f lost %.2f'%tuple(p[:,:3].mean(0)),*(f"| {f} {b[0]:+.1f} [{b[1]:.1f},{b[2]:.1f}] {'/'.join(m.partition('@')[0][4:]+'@'+m.partition('@')[2] for m in tuned(ids,X,f,0)[1])}" for f,b in zip(F,r)))
        L.append((s,p[:,0].mean(),p[:,3].mean(),r))
    with open(TAB+'/main.tex','w') as o:
        for t in TAG:
            for j,(s,m,l,r) in enumerate(x for x in L if x[0][0]==t):o.write(f"{TN[t] if j==0 else ''} & {s[2]} & {s[1]} & {m:.3f} & {l:.2f} & "+' & '.join(star(b) for f,b in zip(F,r) if f in PUB)+'\\\\\n')
            o.write('\\addlinespace\n')
    for nm,fs in(('pooled',PUB),('ablation',OWN)):
        with open(TAB+f'/{nm}.tex','w') as o:
            for f in fs:
                if f in F:
                    r=[pooled(D,S,f,co) for co in CS];print(nm,f,*(f'c={co:g} {b[0]:+.1f} [{b[1]:.1f},{b[2]:.1f}]' for co,b in zip(CS,r)));o.write(NAME[f]+' & '+' & '.join('--' if f in NOC and 0<j<len(CS) else ci(b) for j,b in enumerate(r+[pooled(D,S,f,0,1)]))+'\\\\\n')
    with open(TAB+'/losses.tex','w') as o:           # mean found mass and losses before a find of each tuned method
        for f in ['price']+[f for f in ('state','const') if f in F]+[f for f in PUB if f in F]+['mix']:
            v=[np.mean([(ours(D[s][1],co) if f=='price' else tuned(*D[s],f,co)[0]).mean(0)[[0,3]] for s in S],0) for co in CS if not(f=='mix' and co)]
            print('losses',f,*(f'{a:.4f}/{b:.3f}' for a,b in v));o.write((NAME[f] if f in NAME else 'Fleet pricing')+' & '+' & '.join(f'{a:.3f} & {b:.2f}' for a,b in v)+(' & -- & -- & -- & -- & -- & --' if f=='mix' else '')+'\\\\\n')
    n=c.Counter((f,co,m) for s in S for f in PUB+['const'] for co in CS for m in tuned(*D[s],f,co)[1]);print('choices of the tuning (48 per method and cost)');[print(' ',f,co,{m:k for (a,b,m),k in sorted(n.items()) if (a,b)==(f,co)}) for f in PUB+['const'] for co in CS]
    for f in F:print('find location, c=0',f,'%+.1f [%.1f,%.1f]'%pooled(D,S,f,0,1))
    for co in CS:
        for f in F:
            r=[boot(net(ours(D[s][1],co),co),net(tuned(*D[s],f,co)[0],co),D[s][0]) for s in S];print(f'c={co:g} {f:8s} range {min(x[0] for x in r):+.1f} .. {max(x[0] for x in r):+.1f} median {np.median([x[0] for x in r]):+.1f} ahead {sum(x[1]>0 for x in r)} behind {sum(x[2]<0 for x in r)} of {len(S)}')
    print('subsets, c=0:');[print(K,T,*(f'{f} %+.1f [%.1f,%.1f]'%pooled(D,S,f,0,0,lambda s:s[1]==K and s[2]==T) for f in F)) for K in(1,2,4) for T in(6,12)]
    print('mean F, mean losses, seconds per mission');[print(m,*np.round(np.mean([D[s][1][m].mean(0)[[0,2,3,4]] for s in S],0),3)) for m in D[S[0]][1]]
    print('one parameter for all settings, c=0 (relative to price):')
    ref=np.mean([D[s][1]['price'][:,0].mean() for s in S])
    for m in D[S[0]][1]:print(f"  {m} mean {100*(ref/np.mean([D[s][1][m][:,0].mean() for s in S])-1):+.1f} worst setting {max(100*(D[s][1]['price'][:,0].mean()/D[s][1][m][:,0].mean()-1) for s in S):+.1f}")
