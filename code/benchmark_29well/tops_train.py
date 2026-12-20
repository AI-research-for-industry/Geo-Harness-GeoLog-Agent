import tops_neural as nn
from protocol import *
import sys
def shifted(k):
 tr,te,F,G=fold(k)
 for i in range(29):
  with np.load(f'labels/{i}.npz') as a:
   if i!=k:tr['c'][tr['id']==i]=a['oof'][k]
   else:te['base']['c']=a['full']
 del te['wrong']
 with np.load(f'tops/{k}.npz') as v:
  assert set(v.files)==set(te)-{'base'}
  for name in v.files:
   assert v[name].shape==te[name]['c'].shape
   te[name]['c']=v[name]
 return tr,te,F,G
if __name__=='__main__':
 nn.fold=shifted;nn.torch.set_num_threads(1)
 assert nn.device=='cuda'
 for k in range(int(sys.argv[1]),29,2):nn.batch(k,models=['LLM'])
