import json,numpy as np,csv,glob,os,sys
D=sys.argv[1]
P={r['flight']:r for r in csv.DictReader(open(D+'/parameters.csv'))}
rows=[];V=[]
for f in glob.glob(D+'/fl/**/*.csv',recursive=True):
    k=os.path.basename(f)[:-4]
    if k not in P:continue
    a=np.genfromtxt(f,delimiter=',',skip_header=1)
    if a.ndim<2 or len(a)<300:continue
    t=a[:,0];p=np.maximum(a[:,3]*-a[:,4] if np.nanmean(a[:,4])<0 else a[:,3]*a[:,4],0)
    v=np.hypot(a[:,12],a[:,13]);c=v>.6*np.nanpercentile(v,90)
    if c.sum()<100:continue
    e=np.r_[0,np.cumsum(p[1:]*np.diff(t))]/3600
    try:sp,pl=float(P[k]['speed']),float(P[k]['payload'])
    except ValueError:continue
    if abs(np.nanmean(p[c]))<50:continue
    # 25 s windows in cruise
    q=[p[c][i:i+125].mean() for i in range(0,c.sum()-124,125)]
    rows.append((k,sp,pl,p[c].mean(),np.std(q)/np.mean(q) if len(q)>2 else np.nan,e[-1],t[-1],P[k]['route'],P[k]['date']))
    for i in range(0,len(t),50):
        if c[i]:V.append((len(rows)-1,a[i,3],p[max(0,i-10):i+10].mean(),e[i],a[0,3]))
R=np.array([(r[1],r[2],r[3],r[4],r[5],r[6]) for r in rows]);print(len(R),'flights; mean cruise W',R[:,2].mean(),'energy Wh',np.median(R[:,4]),'dur',np.median(R[:,5]))
X=np.c_[np.ones(len(R)),R[:,0],R[:,0]**2,R[:,1]];b=np.linalg.lstsq(X,np.log(R[:,2]),rcond=None)[0];print('between-flight log sd of cruise power given speed, payload',np.std(np.log(R[:,2])-X@b,ddof=4),'| within-flight cv, 25 s windows',np.nanmedian(R[:,3]))
V=np.array(V);A=np.c_[np.ones(len(V)),V[:,1],V[:,1]**2,V[:,2],V[:,4]];b=np.linalg.lstsq(A,V[:,3],rcond=None)[0];r=V[:,3]-A@b
f=V[:,0].astype(int);m=np.array([r[f==i].mean() for i in np.unique(f)]);print('energy used read from voltage: residual sd Wh',r.std(),'persistent per flight',m.std(),'pack 129.96 Wh (TB48D) ->',m.std()/129.96)
F={x['attributes']['SARNumber']:x for x in json.load(open(D+'/y0.json'))['features']};I={x['attributes']['SARNumber']:x for x in json.load(open(D+'/y1.json'))['features']}
d=[];
for k in F:
    if k in I and F[k].get('geometry') and I[k].get('geometry'):
        a,b=F[k]['geometry'],I[k]['geometry'];dx=(a['x']-b['x'])*111.32*np.cos(np.radians(37.8));dy=(a['y']-b['y'])*110.99;d.append(np.hypot(dx,dy))
d=np.array(d);print(len(d),'incidents; km quantiles',np.percentile(d,[5,25,50,75,90,95]).round(2),'share <=3,4,5,6 km',[(d<=z).mean().round(2) for z in(3,4,5,6)],'zero',(d<.05).sum())
