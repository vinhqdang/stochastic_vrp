"""run the data set's tests on each answer in the sandbox; usage: check.py ref|gen"""
import json,re,subprocess,tempfile,os,shutil,sys,time
from concurrent.futures import ThreadPoolExecutor
H=os.path.dirname(os.path.abspath(__file__));PY=os.path.realpath(sys.executable);BASE='/var/tmp/sbx';os.makedirs(BASE,exist_ok=True);os.chmod(BASE,0o711)
T={t['task_id']:t for t in json.load(open('tasks.json'))}
def code(x):
    m=re.findall(r'```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)',x,re.S);return max(m,key=len) if m else x
def run(t,c):
    d=tempfile.mkdtemp(dir=BASE);os.chmod(d,0o777);nonce=os.urandom(8).hex();s=time.time()
    try:
        open(d+'/t.py','w').write(t['prompt']+'\n'+c+'\n'+t['test']+f"\ncheck({t['entry_point']})\nprint('{nonce}')\n");os.chmod(d+'/t.py',0o644)
        try:p=subprocess.run([H+'/sb/run_t.sh',d,PY],capture_output=True,text=True,timeout=30,errors='replace',stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:return False,time.time()-s,'timeout'
        return nonce in p.stdout,time.time()-s,p.stderr[-160:]
    finally:shutil.rmtree(d,ignore_errors=True)
if sys.argv[1]=='ref':
    R={}
    for f in('test','train'):
        for l in open(f'lc/LeetCodeDataset-{f}.jsonl'):r=json.loads(l);R[r['task_id']]=r['completion']
    K=list(T)
    with ThreadPoolExecutor(4) as ex:o=list(ex.map(lambda k:run(T[k],R[k]),K))
    json.dump({k:bool(a[0]) for k,a in zip(K,o)},open('ref_ok.json','w'));print(sum(a[0] for a in o),'of',len(K),'median time',sorted(a[1] for a in o)[len(o)//2]);print([(k,a[2][-90:]) for k,a in zip(K,o) if not a[0]][:6])
else:
    done={(r['t'],r['m']) for r in map(json.loads,open('chk.jsonl'))} if os.path.exists('chk.jsonl') else set()
    J=[r for r in map(json.loads,open('gen.jsonl')) if (r['t'],r['m']) not in done]
    def f(r):
        ok,s,e=run(T[r['t']],code(r['txt'])) if r['txt'].strip() else (False,0,'empty');return dict(t=r['t'],m=r['m'],ok=bool(ok),sec=s,err=e)
    e=time.time()
    with ThreadPoolExecutor(4) as ex,open('chk.jsonl','a') as g:
        for i in range(0,len(J),40):
            if time.time()-e>float(sys.argv[2]):break
            for o in ex.map(f,J[i:i+40]):g.write(json.dumps(o)+'\n')
    print(sum(1 for _ in open('chk.jsonl')),'checked')
