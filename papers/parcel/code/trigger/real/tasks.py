import json,random
R=[]
for f in('test','train'):
    for l in open(f'lc/LeetCodeDataset-{f}.jsonl'):r=json.loads(l);r['split']=f;R.append(r)
te=[r for r in R if r['split']=='test'];tr=sorted([r for r in R if r['split']=='train'],key=lambda r:-int(r['question_id']))
tr=[r for r in tr if r['difficulty']!='Easy'][:180]          # most recent medium and hard
T=[{k:r[k] for k in('task_id','difficulty','split','prompt','entry_point','test','problem_description','starter_code')} for r in te+tr];random.Random(1).shuffle(T)
json.dump(T,open('tasks.json','w'));print(len(T))
