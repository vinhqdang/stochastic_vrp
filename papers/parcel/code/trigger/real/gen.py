"""usage: gen.py N CAP_USD ; streams every call and stores first-token time, end time, tokens and billed cost"""
import sys,json,os,time,threading,random,urllib.request
from concurrent.futures import ThreadPoolExecutor
N,CAP=int(sys.argv[1]),float(sys.argv[2]);key=open('.or_key').read().strip()
MOD=json.load(open('models_used.json'));T=json.load(open('tasks.json'))[:N];OUT='gen.jsonl';L=threading.Lock()
D=[json.loads(l) for l in open(OUT)] if os.path.exists(OUT) else [];done={(r['t'],r['m']) for r in D};spent=[sum(r['cost'] for r in D)]
def P(t):return "Solve this problem in Python. Reply with one Python code block that holds the complete solution and nothing else.\n\n"+t['problem_description']+"\n\nStarter code:\n```python\n"+t['starter_code']+"\n```"
def call(a):
    t,m=a;x=MOD[m];b=dict(model=x['id'],messages=[dict(role='user',content=P(t))],max_tokens=x.get('max',4000),stream=True,usage=dict(include=True),temperature=0.7);b.update(x.get('extra',{}))
    for i in range(4):
        if spent[0]>=CAP:return 'cap'
        try:
            s=time.time();f=None;txt='';u=None;fin=None;pv=None
            with urllib.request.urlopen(urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',json.dumps(b).encode(),{'Authorization':'Bearer '+key,'Content-Type':'application/json'}),timeout=90) as r:
                for l in r:
                    if not l.startswith(b'data: ') or l.strip()==b'data: [DONE]':continue
                    j=json.loads(l[6:]);pv=j.get('provider',pv)
                    if 'error' in j:raise RuntimeError('stream')
                    if j.get('usage'):u=j['usage']
                    for c in j.get('choices',[]):
                        d=c.get('delta',{});y=d.get('content') or '';fin=c.get('finish_reason') or fin
                        if f is None and (y or d.get('reasoning')):f=time.time()-s
                        txt+=y
                    if time.time()-s>240:raise RuntimeError('slow')
            o=dict(t=t['task_id'],m=m,txt=txt,first=f,end=time.time()-s,pin=u['prompt_tokens'],pout=u['completion_tokens'],cost=u.get('cost') or 0,fin=fin,prov=pv,att=i)
            with L:open(OUT,'a').write(json.dumps(o)+'\n');spent[0]+=o['cost']
            return 'ok'
        except Exception as e:last=type(e).__name__+str(getattr(e,'code',''))+str(e)[:40];time.sleep(1.5**i+random.random())
    return m+' '+last
def one(m):
    with ThreadPoolExecutor(5) as ex:return list(ex.map(call,[(t,m) for t in T if (t['task_id'],m) not in done]))
import collections
with ThreadPoolExecutor(len(MOD)) as ex:print(collections.Counter(z for r in ex.map(one,MOD) for z in r),'spent',round(spent[0],3))
