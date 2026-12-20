"""Paired, full-resolution multi-scale temporal convolution with pooled attention."""
import os,sys,time,fcntl,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as fn
from neural import W,B,epochs,device,indices,tensor,arrays,cfg,now
from protocol import array,fold,seeds,save

R=Path("results/route_a")
names=("MSATCN","GeoDirect","GeoGate")
shifts=("-30","-10","10","30","missing")
variants=("base","wrong","domain","logs","named","offset","repeat1","repeat2",*shifts)

class ScaleBlock(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm=nn.GroupNorm(8,64)
        self.local=nn.Conv1d(64,32,5,padding=2)
        self.wide=nn.Conv1d(64,32,5,padding=2*d,dilation=d)
        self.mix=nn.Sequential(nn.GELU(),nn.Conv1d(64,128,1),nn.GLU(1),nn.Dropout(.1))
    def forward(self,h):
        z=self.norm(h)
        return h+self.mix(torch.cat([self.local(z),self.wide(z)],1))

class Reconstruction(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.stem=nn.Conv1d(42+4,64,1)
        self.meta=nn.Sequential(nn.Dropout1d(.2),nn.Conv1d(n-42,64,1))
        self.early=nn.Sequential(ScaleBlock(2),ScaleBlock(4))
        self.norm=nn.LayerNorm(64)
        self.attn=nn.MultiheadAttention(64,4,batch_first=True)
        self.late=nn.Sequential(ScaleBlock(8),ScaleBlock(16))
        self.head=nn.Sequential(nn.Conv1d(128,64,1),nn.GELU(),nn.Conv1d(64,2,1))
    def forward(self,x,obs,m):
        z=self.stem(torch.cat([x[:,:,:42],obs,m],-1).transpose(1,2))
        h=self.early(z+self.meta(x[:,:,42:].transpose(1,2)))
        q=self.norm(fn.avg_pool1d(h,8).transpose(1,2))
        att=self.attn(q,q,q,need_weights=False)[0].transpose(1,2)
        h=self.late(h+fn.interpolate(att,size=W,mode='linear',align_corners=False))
        return self.head(torch.cat([z,h],1)).transpose(1,2),h.transpose(1,2)

class Harness(nn.Module):
    """One conditional residual shared by direct and confidence-weighted readouts."""
    def __init__(self):
        super().__init__()
        self.film=nn.Sequential(nn.Linear(14,64),nn.GELU(),nn.Linear(64,128))
        self.out=nn.Sequential(nn.Linear(64+14,32),nn.GELU(),nn.Linear(32,4))
        self.norm=nn.LayerNorm(64)
        self.register_buffer('eye',torch.eye(6))
    def forward(self,y,h,c,mu,p):
        y,h=y.detach(),h.detach()
        one=self.eye[c.long()]
        diff=mu-y
        cond=torch.cat([one,p,diff],-1)
        scale,shift=self.film(cond).chunk(2,-1)
        u=self.norm(h)*scale.tanh()+shift
        residual,anchor=self.out(torch.cat([u,cond],-1)).chunk(2,-1)
        correction=.5*residual.tanh()+torch.sigmoid(anchor-2.)*diff
        support=(one*p).sum(-1,keepdim=True)
        gate=support.sqrt()/(1.+diff.abs())
        return y+correction,y+gate*correction,gate

def design(k):
    tr,te,F,G=fold(k)
    for i in range(29):
        with np.load(f'labels/{i}.npz') as rec:
            if i!=k:
                tr['c'][tr['id']==i]=rec['oof'][k]
                continue
            base=te['base']
            te['domain']=dict(base)
            assert np.array_equal(rec['oof'][k],rec['full'])
            te['base']=dict(base,c=rec['oof'][k])
            for key in ('logs','named','offset','repeat1','repeat2'):
                te[key]=dict(base,c=rec[key])
            te['wrong']=dict(base,c=(rec['oof'][k]+1)%6)
    with np.load(f'tops/{k}.npz') as a:
        for key in shifts:
            te[key]['c']=a[key]
    assert set(te)==set(variants)
    assert k not in tr['id'] and (te['base']['id']==k).all()
    for b in (tr,*te.values()):
        assert b['c'].min()>=0 and b['c'].max()<6
        assert np.allclose(b['x'][:,42:48].sum(1),1.)
    train,eva,y,ym,ys=arrays(tr,te,F,G)
    def pack(t,b):
        x,_,c,mu=t
        return x,c,mu,tensor(b['x'][:,42:48])
    return (pack(train,tr),{v:pack(eva[v],te[v]) for v in variants},y,ym,ys,
            indices(tr['id']),indices(te['base']['id']),te['base']['y'])

def observed(test,ym,ys,sc):
    m=np.ones(test.shape,'f')
    obs=np.zeros_like(m)
    if sc=='M50':
        n=len(m);s=int(n*.3)
        m[:s]=0;m[s+n//2:]=0
        keep=m[:,0]==0
        obs[keep]=(test[keep]-ym)/ys
    return tensor(obs),tensor(m)

@torch.no_grad()
def predict(net,geo,eva,ym,ys,vi,test):
    net.eval();geo.eval()
    result={};length=len(test)
    counts=torch.bincount(vi.flatten(),minlength=length)[:,None]
    assert counts.min()>0
    t=now()
    for v,(x,c,mu,p) in eva.items():
        for sc in ('M100','M50'):
            obs,m=observed(test,ym,ys,sc)
            sums=torch.zeros((length,8),device=device)
            for ix in vi.split(B):
                y,h=net(x[ix],obs[ix],m[ix])
                direct,gated,gate=geo(y,h,c[ix],mu[ix],p[ix])
                vals=torch.cat([y,direct,gated,gate],-1)
                sums.index_add_(0,ix.flatten(),vals.reshape(-1,8))
            vals=(sums/counts).cpu().numpy()
            assert np.isfinite(vals).all()
            for j,name in enumerate(names):
                a=array(vals[:,2*j:2*j+2]*ys+ym)
                if j==0 and v not in ('base',*shifts):
                    assert np.allclose(a,result[name+'_base_'+sc],atol=1e-4)
                    continue
                result[f'{name}_{v}_{sc}']=a
            result[f'weight_{v}_{sc}']=vals[:,6:]
        if v=='base':infer=now()-t
    return result,infer

def fit(k,seed,data,setup,smoke=False):
    train,eva,y,ym,ys,ti,vi,test=data
    x,c,mu,p=train
    path=R/'pred'/f'{k}_{seed}.npz'
    ck=R/'ckpt'/f'{k}_{seed}.pt'
    start=now()
    torch.manual_seed(seed)
    net=Reconstruction(x.shape[-1]).to(device)
    geo=Harness().to(device)
    opt=torch.optim.Adam([*net.parameters(),*geo.parameters()],lr=cfg.train.lr)
    total=0.;first=0
    if ck.exists() and not smoke:
        state=torch.load(ck,weights_only=True,map_location=device)
        net.load_state_dict(state['net']);geo.load_state_dict(state['geo'])
        opt.load_state_dict(state['opt']);first=state['epoch'];total=state['time']
    for ep in range(first,1 if smoke else epochs):
        torch.manual_seed(seed+ep*10000)
        rng=np.random.default_rng(seed+ep*10000)
        for j in tensor(rng.permutation(len(ti))).split(B):
            ix=ti[j];b=y[ix]
            left=tensor(rng.integers(0,129,size=(len(j),1)))
            u=torch.arange(W,device=device)[None,:]-left
            m=(((u>=0)&(u<128))|tensor(rng.random((len(j),1))<.5)).float().unsqueeze(2).expand_as(b)
            base,h=net(x[ix],(1-m)*b,m)
            direct,gated,_=geo(base,h,c[ix],mu[ix],p[ix])
            loss=sum(((pred-b).abs()*m).sum()/m.sum() for pred in (base,direct,gated))
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if smoke:break
        assert torch.isfinite(loss)
        if not smoke:
            state=dict(epoch=ep+1,net=net.state_dict(),geo=geo.state_dict(),opt=opt.state_dict(),time=total+now()-start)
            torch.save(state,ck.with_suffix('.tmp'));ck.with_suffix('.tmp').replace(ck)
            if time.time()>float(os.getenv('DEADLINE','inf')):sys.exit(75)
    duration=total+now()-start
    out,infer=predict(net,geo,eva,ym,ys,vi,test)
    print(path,device,duration,infer,flush=True)
    if not smoke:
        save(path,**out,train=duration,infer=infer,setup=setup,hardware=torch.cuda.get_device_name() if device=='cuda' else device,
             torch_version=str(torch.__version__),params=sum(t.numel() for t in net.parameters()),
             extra=sum(t.numel() for t in geo.parameters()),source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        ck.unlink(missing_ok=True)

def batch(k,smoke=False):
    with (R/'ckpt'/f'{k}.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        data=None
        for seed in seeds[:1] if smoke else seeds:
            if not smoke and (R/'pred'/f'{k}_{seed}.npz').exists():continue
            if data is None:
                t=now();data=design(k);setup=now()-t
            fit(k,seed,data,setup,smoke)

if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='smoke':batch(0,True)
    else:
        assert device=='cuda'
        for k in range(int(sys.argv[1]),29,int(sys.argv[2])):batch(k)
