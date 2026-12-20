import neural as nn
from protocol import *
import sys
def add_llm(k):
 tr,te,F,G=fold(k)
 for i in range(29):
  with np.load(f'labels/{i}.npz') as rec:
   if i!=k:
    tr['c'][tr['id']==i]=rec['oof'][k]
    continue
   v=te['base']
   te={key:dict(v,c=rec[key]) for key in ['logs','named','offset','repeat1','repeat2']}
   te['base']=dict(v,c=rec['oof'][k])
   te['wrong']=dict(v,c=(rec['oof'][k]+1)%6)
 return tr,te,F,G
if __name__=='__main__':
 assert Path('labels/done').exists()
 nn.fold=add_llm;nn.torch.set_num_threads(1)
 assert nn.device=='cuda'
 for k in range(int(sys.argv[1]),29,int(sys.argv[2])):nn.batch(k,models=['LLM','LLM_noFiLM','LLM_noAnchor','LLM_noRoll','LLM_noAttention'])
