from diagnostics import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import sys
def run(k):
 w=pd.read_csv('selection.csv').well[k]
 tr,te,F,G=fold(k);b=te['base']
 df=pd.read_pickle('selected.pkl')
 y=df[df.id!=k].label.to_numpy(int)
 assert np.array_equal(tr['id'],df[df.id!=k].id)
 def meta(b):
  return array(np.c_[b['x'],np.eye(F,dtype='f')[b['f']],np.eye(G,dtype='f')[b['g']]])
 dest=Path('rf');dest.mkdir(exist_ok=True)
 for seed in seeds:
  for name,features in [('logs',lambda d:d['x'][:,:6]),('metadata',meta)]:
   path=dest/f'{k}_{seed}_{name}.npz'
   if path.exists():continue
   X=features(tr);xt=features(b);t=time.monotonic()
   rf=RandomForestClassifier(n_estimators=100,max_depth=14,min_samples_leaf=5,n_jobs=1,random_state=seed,max_samples=.5).fit(X,y)
   mid=time.monotonic();p=rf.predict(xt);end=time.monotonic()
   save(path,p=p,train=mid-t,infer=end-mid)
   print(w,path,flush=True)
def summary():
 df=pd.read_pickle('selected.pkl');wells=pd.read_csv('selection.csv')
 scores=[];cms=[]
 for i,h in df.groupby('id'):
  for seed in seeds:
   for method in ['logs','metadata']:
    a=np.load(f'rf/{i}_{seed}_{method}.npz');p=a['p'];y=h.label.values
    info=dict(well=wells.well[i],seed=seed,method=method)
    cms+=cmrows(info,y,p)
    scores.append(dict(info,accuracy=np.mean(y==p),macro6=f1_score(y,p,average='macro',labels=np.arange(6),zero_division=0),train=a['train'].item(),infer=a['infer'].item()))
 pd.DataFrame(scores).to_csv('rf_stage1_metrics.csv',index=False)
 pd.DataFrame(cms).to_csv('rf_stage1_confusion.csv',index=False)
if __name__=='__main__':
 if sys.argv[1]=='summary':summary()
 else:
  for i in range(int(sys.argv[1]),29,3):run(i)
