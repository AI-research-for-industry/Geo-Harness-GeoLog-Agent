from protocol import *
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
import sys
def run(k):
 t=time.monotonic()
 tr,te,F,G=fold(k)
 def design(b):
  return array(np.c_[b['x'],np.eye(F,dtype='f')[b['f']],np.eye(G,dtype='f')[b['g']]])
 X=design(tr);xt=design(te['base'])
 setup=time.monotonic()-t
 for seed in seeds:
  for kind,M,extra in [('LightGBM',LGBMRegressor,dict(verbosity=-1,subsample_freq=1)),('XGBoost',XGBRegressor,dict(tree_method='hist'))]:
   path=Path(f'pred/{k}/{seed}_{kind}.npz')
   if path.exists():continue
   start=time.monotonic()
   models=[M(n_jobs=1,n_estimators=160,max_depth=6,learning_rate=.06,subsample=.85,colsample_bytree=.8,random_state=seed,**extra).fit(X,y) for y in tr['y'].T]
   mid=time.monotonic()
   p=array([m.predict(xt) for m in models]).T
   end=time.monotonic()
   assert np.isfinite(p).all()
   save(path,raw=p,setup=setup,train=mid-start,infer=end-mid)
   print(path,mid-start,flush=True)
if __name__=='__main__':
 for k in range(int(sys.argv[1]),29,int(sys.argv[2])):run(k)
