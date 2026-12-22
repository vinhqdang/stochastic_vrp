"""does the task text (and the first agent's failure) say which agents will succeed? groups by out-of-fold predicted hardness, own schedule per group. usage: sig.py SEED0 SEED1"""
import sys;s0,s1=int(sys.argv[1]),int(sys.argv[2]);sys.argv=['x','1','0','0','/dev/null'];exec(open('eval_corrected.py').read().split("if __name__")[0])
import warnings;warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline;from sklearn.linear_model import RidgeCV,LogisticRegression
from sklearn.model_selection import cross_val_predict,KFold;from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack,csr_matrix
Q={t['task_id']:t for t in json.load(open('tasks.json'))};txt=[Q[t]['problem_description'] for t in Tk];n=len(Tk)
F=csr_matrix(np.array([[np.log(len(x)),x.count('10^')+x.count('10**'),max([len(z) for z in __import__('re').findall(r'\d+',x)]+[0]),'modulo' in x.lower(),x.count('\n')/50] for x in txt],float))
W=hstack([TfidfVectorizer(ngram_range=(1,2),min_df=3,sublinear_tf=True).fit_transform(txt),F*.3]).tocsr();y=S.mean(1)
h=cross_val_predict(RidgeCV(np.logspace(-1,3,9)),W,y,cv=KFold(10,shuffle=True,random_state=0))
if s0==0:
    print('correlation of predicted and true share of agents that succeed %.2f'%np.corrcoef(h,y)[0,1])
    def err(t,x):
        e=K[t,x]['err'];return [('AssertionError' in e),('timeout' in e or 'Killed' in e or e==''),not('AssertionError' in e or e=='')]
    i0=M.index('gemma31');f=np.where(~S[:,i0])[0];Z=csr_matrix(np.array([err(Tk[i],'gemma31')+[G[Tk[i],'gemma31']['pout']/1000] for i in f],float))
    print('tasks where gemma31 fails',len(f))
    for j,x in enumerate(M):
        if x=='gemma31':continue
        cv=lambda A,r:roc_auc_score(S[r,j],cross_val_predict(LogisticRegression(C=1,class_weight='balanced',max_iter=2000),A,S[r,j],cv=5,method='predict_proba')[:,1])
        print(f'  {x:10s} AUC all tasks, text {cv(W,np.arange(n)):.2f} | after the failure: text {cv(W[f],f):.2f} text+error {cv(hstack([W[f],Z]).tocsr(),f):.2f}  succeeds {S[f,j].mean():.2f}')
def grp(v,k=3):return np.searchsorted(np.quantile(v,np.arange(1,k)/k),v,side='right')
dif=np.array([['Easy','Medium','Hard'].index(Q[t]['difficulty']) for t in Tk])
GR=dict(fixed=np.zeros(n,int),text=grp(h),label=dif,true=grp(y+1e-6*np.random.default_rng(0).random(n)))
for sd in range(s0,s1):
    p=np.random.default_rng(sd).permutation(n);a,b=p[::2],p[1::2];res={}
    for D in(10,20):
        g=[0,D/8,D/4,D/2,np.inf];R={k:[] for k in GR}
        for V in(.5,1.5,4,10,25):
            for k,z in GR.items():
                s=c=0
                for q in np.unique(z):
                    A,B=a[z[a]==q],b[z[b]==q]
                    if not len(B):continue
                    P=max((fit([u[A] for u in(S,T,IN,O)],D,V,[d]) for d in g),key=lambda r:r[1])[0];r=ev(P,[u[B] for u in(S,T,IN,O)],D) if P else (0,0)
                    s+=r[0]*len(B)/len(b);c+=r[1]*len(B)/len(b)
                R[k].append((s,c))
        top=(S[b]&(T[b]<=D)).any(1).mean()
        for f in(.8,.9):res[f'{D}/{f}']={k:at(v,f*top) for k,v in R.items()}
    open('sig_out.jsonl','a').write(json.dumps(dict(rep=sd,res=res))+'\n')
