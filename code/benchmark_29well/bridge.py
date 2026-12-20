from diagnostics import *
import sys
def read(size,mode):
 path=Path(f'local_{size}_{mode}.jsonl')
 r=[json.loads(line) for line in path.read_text().splitlines()]
 assert len(set(t['hash'] for t in r))==len(r)
 return {t['hash']:t for t in r}
def build():
 links=pd.read_csv('links.csv.gz')
 df=pd.read_pickle('selected.pkl')
 q=read('4b','main')
 reps=read('4b','repeat');other=read('8b','main');other2=read('8b','repeat');direct=read('4b','direct')
 cms=[];agreement=[];times=[];wells=pd.read_csv('selection.csv')
 for i,h in df.groupby('id'):
  w=wells.well[i];g=links[links.id==i]
  a=np.full((29,len(h)),-1,dtype=int)
  for x in g[g.variant=='full'].itertuples():a[x.fold,x.start:x.end]=q[x.hash]['value']
  assert ((a>=0)&(a<6)).all()
  v=dict(full=a[i])
  for name,src in [('logs',q),('named',q),('offset',q),('repeat',reps),('other',other),('other_repeat',other2),('direct',direct)]:
   tab=g[g.variant==name] if name in ['logs','named','offset','direct'] else g[(g.variant=='full')&(g.fold==i)]
   rec=[src[key] for key in tab['hash']]
   values=[t['value'] for t in rec]
   times.append(dict(well=w,variant=name,seconds=sum(t['seconds'] for t in rec),tokens=sum(t['tokens'] for t in rec)))
   if name=='direct':
    p=np.repeat(np.array([s.split(',') for s in values],dtype=float),tab.end-tab.start,axis=0)
    assert p.shape==(len(h),2) and np.isfinite(p).all()
    save(f'pred/{i}/0_Direct.npz',raw=p,train=0.,infer=times[-1]['seconds'])
   else:v[name]=np.repeat(values,tab.end-tab.start)
  for name,c in v.items():
   assert len(c)==len(h)
   cms+=cmrows(dict(well=w,prior=name),h.label.values,c)
  idx=g[(g.variant=='full')&(g.fold==i)].start.values
  for left,right in [('full','repeat'),('full','other'),('other','other_repeat'),('full','logs'),('full','offset'),('full','named')]:
   u=v[left][idx];b=v[right][idx];cm=confusion(u,b)/len(u);pe=cm.sum(0)@cm.sum(1)
   agreement.append(dict(well=w,left=left,right=right,n=len(u),agreement=(u==b).mean(),kappa=(cm.trace()-pe)/(1-pe) if pe<1 else np.nan,sample_agreement=(v[left]==v[right]).mean()))
  save(f'labels/{i}.npz',oof=a,**v)
 for name,rows in [('stage1',cms),('agreement',agreement),('cost',times)]:pd.DataFrame(rows).to_csv('local_'+name+'.csv',index=False)
 for size,mode,src in [('4b','main',q),('4b','repeat',reps),('8b','main',other),('8b','repeat',other2),('4b','direct',direct)]:
  print(size,mode,len(src),sum(x['seconds'] for x in src.values()))
 Path('labels/done').touch()
if __name__=='__main__':build()
