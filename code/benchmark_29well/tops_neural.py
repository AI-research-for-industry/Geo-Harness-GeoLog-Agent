from protocol import *
import torch,sys
from torch import nn
import torch.nn.functional as fn
sys.path[:0]=['../..','../../src/models']
from configs.recon.fac_gan_base import build_config
from north_sea_models import FacGanGeneratorAligned,FacGanDiscriminatorAligned
cfg=build_config()
W=cfg.data.seq_len;stride=cfg.data.stride
B=64;epochs=12
kinds=['TCN','UNet','Embedding','Domain','noFiLM','noAnchor','noRoll','noAttention']
device='cuda' if torch.cuda.is_available() else 'cpu'
def tensor(x):return torch.as_tensor(x,device=device)
def now():
 if device=='cuda':torch.cuda.synchronize()
 return time.monotonic()
def block(a,b,d=1):
 return nn.Sequential(nn.Conv1d(a,b,3,padding=d,dilation=d),nn.GroupNorm(8,b),nn.GELU(),nn.Conv1d(b,b,3,padding=d,dilation=d),nn.GELU())
class Baseline(nn.Module):
 def __init__(self,n,kind):
  super().__init__();self.kind=kind
  if kind=='UNet':
   self.e=block(n+4,32);self.e2=block(32,64);self.b=block(64,128)
   self.d2=block(192,64);self.d=block(96,32)
  else:
   self.e=nn.Conv1d(n+4,32,1);self.layers=nn.ModuleList([block(32,32,d) for d in (1,2,4,8,16,32)])
  self.out=nn.Conv1d(32,2,1)
 def forward(self,x,o,m,c):
  a=self.e(torch.cat((x,o,m),-1).transpose(1,2))
  if self.kind=='UNet':
   b=self.e2(fn.max_pool1d(a,2));h=self.b(fn.max_pool1d(b,2))
   h=self.d2(torch.cat((b,fn.interpolate(h,scale_factor=2)),1))
   h=self.d(torch.cat((a,fn.interpolate(h,scale_factor=2)),1))
  else:
   h=a
   for l in self.layers:h=h+l(h)
  return None,self.out(h).transpose(1,2)
class ZeroAttention(nn.Module):
 def forward(self,q,*args,**kwargs):return torch.zeros_like(q),None
def indices(ids):
 starts=[]
 for i in np.unique(ids):
  j=np.flatnonzero(ids==i);stop=j[-1]+1-W
  starts.extend(sorted(set(range(j[0],stop+1,stride))|{stop}))
 ix=np.array(starts)[:,None]+np.arange(W)
 assert np.all(ids[ix]==ids[ix[:,:1]])
 return tensor(ix)
def arrays(tr,te,F,G):
 xm=tr['x'].mean(0,dtype=float);xs=tr['x'].std(0,dtype=float).clip(1e-5)
 ym=tr['y'].mean(0,dtype=float);ys=tr['y'].std(0,dtype=float)
 def encode(b):
  x=array(((b['x']-xm)/xs).clip(-8,8))
  x=np.c_[x,np.eye(F,dtype='f')[b['f']],np.eye(G,dtype='f')[b['g']]]
  # unseen categories represented by zero, never a random embedding
  x[:,[52,52+F]]=0
  mu=array((b['mu'][np.arange(len(x)),b['c']]-ym)/ys)
  return tuple(map(tensor,(x,b['f'],b['c'],mu)))
 return encode(tr),{k:encode(v) for k,v in te.items()},tensor(array((tr['y']-ym)/ys)),ym,ys
def run(k,seed,kind,*args):
 import fcntl
 Path('tops/locks').mkdir(exist_ok=True)
 with open(f'tops/locks/{k}_{seed}_{kind}', 'a') as fp:
  fcntl.flock(fp,fcntl.LOCK_EX)
  return fit(k,seed,kind,*args)
def fit(k,seed,kind,data,nfm,ti,vi,test,setup,smoke=False):
 path=Path(f'tops/pred/{k}/{seed}_{kind}.npz')
 if path.exists() and not smoke:return
 train,variants,y,ym,ys=data
 start=now();torch.manual_seed(seed)
 baseline=kind in ('UNet','TCN');embedded=kind=='Embedding'
 classes=nfm if embedded else 6
 n=train[0].shape[1]
 def select(b):
  x,f,c,mu=b
  if kind.endswith('noRoll'):
   x=x.clone();x[:,7:42]=0
  if embedded:
   mu=tensor(array((b_moments[id(b)]-ym)/ys))
  return x,f if embedded else c,mu if not baseline and not kind.endswith('noAnchor') else torch.zeros_like(mu)
 if baseline:gen=Baseline(n,kind)
 else:
  gen=FacGanGeneratorAligned(x_dim=n,num_regimes=classes,d_h=cfg.model.d_model,d_e=cfg.model.facgan_cond_embed_dim,dropout=cfg.model.dropout)
  if embedded:
   gen.regime_embed.padding_idx=0
   with torch.no_grad():gen.regime_embed.weight[0].zero_()
  if kind.endswith('noFiLM'):
   for layer in gen.blocks:layer.use_cond=False
  if kind.endswith('noAttention'):gen.self_attn=ZeroAttention()
  disc=FacGanDiscriminatorAligned(x_dim=n,num_regimes=classes).to(device)
  od=torch.optim.Adam(disc.parameters(),lr=cfg.train.lr_d)
 gen=gen.to(device);opt=torch.optim.Adam(gen.parameters(),lr=cfg.train.lr)
 x,c,anchor=select(train)
 total=0.;ep0=0
 ck=Path(f'tops/ckpt/{k}_{seed}_{kind}.pt');ck.parent.mkdir(exist_ok=True)
 if ck.exists() and not smoke:
  state=torch.load(ck,map_location=device,weights_only=True)
  gen.load_state_dict(state['gen']);opt.load_state_dict(state['opt'])
  if not baseline:disc.load_state_dict(state['disc']);od.load_state_dict(state['od'])
  ep0=state['epoch'];total=state['time']
 for ep in range(ep0,1 if smoke else epochs):
  torch.manual_seed(seed+ep*10000)
  rng=np.random.default_rng(seed+ep*10000)
  for j in tensor(rng.permutation(len(ti))).split(B):
   ix=ti[j];a=x[ix];b=y[ix];cc=c[ix]
   # half full removal, half random 128-point gaps
   left=tensor(rng.integers(0,129,size=(len(j),1)))
   u=torch.arange(W,device=device)[None,:]-left
   m=(((u>=0)&(u<128))|tensor(rng.random((len(j),1))<.5)).float().unsqueeze(2).expand_as(b)
   obs=(1-m)*b
   pred=gen(a,obs,m,cc)[1]+anchor[ix]
   loss=((pred-b).abs()*m).sum()/m.sum()
   if not baseline:
    fake=pred*m+obs
    od.zero_grad(set_to_none=True)
    dl=fn.relu(1-disc(b,a,cc)).mean()+fn.relu(1+disc(fake.detach(),a,cc)).mean()
    dl.backward();od.step()
    disc.requires_grad_(False)
    loss=loss-cfg.model.facgan_lambda_adv*disc(fake,a,cc).mean()
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
   if not baseline:disc.requires_grad_(True)
   if smoke:break
  assert torch.isfinite(loss)
  if not smoke:
   state=dict(epoch=ep+1,gen=gen.state_dict(),opt=opt.state_dict(),time=total+now()-start)
   if not baseline:state.update(disc=disc.state_dict(),od=od.state_dict())
   torch.save(state,ck.with_suffix('.tmp'));ck.with_suffix('.tmp').replace(ck)
   if time.time()>float(os.getenv('DEADLINE','inf')):sys.exit(75)
 duration=total+now()-start;gen.eval();out={}
 with torch.no_grad():
  for variant,blockdata in variants.items():
   if variant!='base' and kind not in ['Domain','LLM']:continue
   xx,cc,an=select(blockdata);length=len(xx)
   t=now()
   for scenario in ['M100','M50']:
    m=torch.ones((length,2),device=device)
    if scenario=='M50':
     s=int(length*.3);m[:s]=0;m[s+length//2:]=0
    obs=torch.where(m.bool(),0.,tensor(array((test-ym)/ys))) if scenario=='M50' else torch.zeros_like(m)
    r=torch.zeros_like(m)
    for ix in vi.split(B):
     pred=gen(xx[ix],obs[ix],m[ix],cc[ix])[1]+an[ix]
     r.index_add_(0,ix.flatten(),pred.reshape(-1,2))
    r=r/torch.bincount(vi.flatten(),minlength=length)[:,None]
    assert torch.isfinite(r).all()
    out[variant+'_'+scenario]=array(r.cpu().numpy()*ys+ym)
   if variant=='base':infer=now()-t
 print(path,device,duration,infer,flush=True)
 if not smoke:
  save(path,**out,train=duration,infer=infer,setup=setup,hardware=torch.cuda.get_device_name() if device=='cuda' else device,torch_version=str(torch.__version__))
  ck.unlink(missing_ok=True)
def batch(k,smoke=False,models=kinds):
 global b_moments
 start=now()
 tr,te,F,G=fold(k)
 data=arrays(tr,te,F,G)
 b_moments={id(data[0]):tr['x'][:,48:50],**{id(v):te[name]['x'][:,48:50] for name,v in data[1].items()}}
 ti=indices(tr['id']);vi=indices(te['base']['id']);setup=now()-start
 for seed in seeds[:1] if smoke else seeds:
  for kind in models:run(k,seed,kind,data,F,ti,vi,te['base']['y'],setup,smoke)
if __name__=='__main__':
 torch.set_num_threads(1)
 if sys.argv[1]=='smoke':batch(0,True)
 else:
  assert device=='cuda'
  for k in range(int(sys.argv[1]),29,int(sys.argv[2])):batch(k)
