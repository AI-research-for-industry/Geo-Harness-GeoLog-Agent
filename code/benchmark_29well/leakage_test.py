from protocol import *
from unittest.mock import patch
d=pd.read_pickle('selected.pkl')
def verify(k,i):
 def make(change):
  q=d.copy()
  if change:q.loc[q.id.isin({i,k}),targets+['label']]=np.nan
  # do not overwrite donor audits
  with patch.object(pd,'read_pickle',return_value=q),patch.object(Path,'write_text'):
   tr,te,_,_=fold(k)
  return {key:(te['base'][key] if i==k else tr[key][tr['id']==i]) for key in ['x','c','f','g','mu']}
 a=make(False);b=make(True)
 return {j:float(np.max(abs(a[j]-b[j]))) for j in a}
# Test deletion of labels from outer test; for inner checks replace labels rather than deleting donor stats used by other recipients
def inner(k,i):
 def make(change):
  q=d.copy()
  if change:
   q.loc[q.id.isin({i,k}),targets]=-999
   q.loc[q.id.isin({i,k}),'label']=(q.loc[q.id.isin({i,k}),'label']+2)%6
  with patch.object(pd,'read_pickle',return_value=q),patch.object(Path,'write_text'):
   tr,te,_,_=fold(k)
  return {key:tr[key][tr['id']==i] for key in ['x','c','f','g','mu']}
 a=make(False);b=make(True)
 return {j:float(np.max(abs(a[j]-b[j]))) for j in a}
out={}
for k in [0,14,28]:
 out[k]={'outer':verify(k,k),'inner':inner(k,(k+1)%29)}
 assert not any(v for row in out[k].values() for v in row.values())
Path('perturbation.json').write_text(json.dumps(out,indent=2))
