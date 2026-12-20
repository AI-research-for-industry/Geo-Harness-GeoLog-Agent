from pathlib import Path
import gzip,json,hashlib
import pandas as pd,numpy as np
from collections import Counter
D=Path('api')
def sha(x):return hashlib.sha256(x.encode()).hexdigest()
classification='Classify each Norwegian North Sea well interval independently. Codes: 0 shale/claystone; 1 clean sandstone; 2 mixed sandstone-shale/siltstone; 3 carbonate/chalk/dolomite; 4 marl; 5 tuff/evaporite/coal. Output JSON only: {"p":[integer codes in input order]}.'
regression='Estimate each Norwegian North Sea interval mean bulk density in g/cm3 and acoustic slowness in us/m. Return numbers only in JSON format {"p":[[density,slowness],...]} in input order. No lithology codes in output.'
def make():
 links=pd.read_csv('links.csv.gz')
 with gzip.open('prompts.json.gz','rt') as f:prompts=json.load(f)
 tasks={};mapping=[]
 for (i,fold,mode),g in links.groupby(['id','fold','variant']):
  assert (mode=='full') or fold in [-1,i]
  for ix in range(0,len(g),16):
   b=g.iloc[ix:ix+16]
   assert np.array_equal(b.end.values[:-1],b.start.values[1:])
   texts=['MD '+prompts[h].split(' MD ',1)[1] for h in b['hash']]
   sys=regression if mode=='direct' else classification
   user=f'Exactly {len(b)} intervals. Offset lithology % if given uses codes 0 to 5.\n'+'\n'.join(f'{j+1}. {t}' for j,t in enumerate(texts))
   messages=[dict(role='system',content=sys),dict(role='user',content=user)]
   key=sha(json.dumps(messages,sort_keys=True))
   case='inner' if mode=='full' and i!=fold else mode
   if key not in tasks or case!='inner':
    tasks[key]=dict(messages=messages,n=len(b),mode=case)
   mapping.extend([dict(id=int(i),fold=int(fold),variant=mode,start=int(r.start),end=int(r.end),key=key,pos=j) for j,r in enumerate(b.itertuples())])
 pd.DataFrame(mapping).to_csv(D/'links.csv.gz',index=False)
 with gzip.open(D/'requests.json.gz','wt') as f:json.dump(tasks,f)
 print(Counter(t['mode'] for t in tasks.values()),sum(len(str(t)) for t in tasks.values()))
if __name__=='__main__':make()
