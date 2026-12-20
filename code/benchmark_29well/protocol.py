from inventory import *
import time, os
seeds=[42,123,2026]
def prepare():
 t=pd.read_csv('inventory.csv')
 t=t[t.continuous>=2048].sort_values(['block','continuous','well'],ascending=[True,False,True]).drop_duplicates('block').reset_index(drop=True)
 assert len(t)==29
 d=load(); ds=[]
 for i,w in enumerate(t.well):
  h=clean(d[d.WELL==w]).copy()
  s=segments(h); h=h[s==s.value_counts().sort_index().idxmax()].copy()
  assert len(h)==t.continuous[i]
  t.loc[i,['start','end']]=h.DEPTH_MD.iloc[[0,-1]].values
  h.SP-=h.SP.median()
  for c in ['RMED','RDEP']:h[c]=np.log10(h[c].clip(.01,1e4))
  h.DTC/=.3048; h['id']=i
  ds.append(h[['id','DEPTH_MD','FORMATION','GROUP','label']+aux+targets])
 t.to_csv('selection.csv',index=False)
 pd.concat(ds,ignore_index=True).to_pickle('selected.pkl')
 print(t.continuous.sum(),t.quad.nunique())
def array(x):return np.asarray(x,dtype=np.float32)
def stats(df,F):
 # Sufficient statistics indexed by formation and facies. Last row is pooled.
 out=np.zeros((F+1,6,5))
 y=array(df[targets]).astype(float)
 np.add.at(out,(df.f,df.label.astype(int)),np.c_[np.ones(len(df)),y,y*y])
 out[-1]=out[:-1].sum(0)
 return out
def common(d):
 x=d[aux+['DEPTH_MD']]
 r=x.rolling(15,center=True,min_periods=1)
 return array(pd.concat([x,x.rolling(5,center=True,min_periods=1).mean(),x.diff().fillna(0).rolling(3,center=True,min_periods=1).mean(),r.mean(),x.rolling(31,center=True,min_periods=1).mean(),r.std()],axis=1))
def features(x,f,g,S):
 n=S[:,:,0]; total=n.sum(1)
 p=(n+.5)/(total[:,None]+3)
 p[total==0]=p[-1]
 pooled=S.sum(1); pooled[total==0]=pooled[-1]
 m=pooled[:,1:3]/pooled[:,:1]
 sd=np.sqrt(np.maximum(0,pooled[:,3:]/pooled[:,:1]-m*m))
 # fixed domain rules on GR (API), NPHI, log10 RDEP and offset lithology
 gr,nphi,rt=x[:,0],x[:,3],x[:,5]
 c=p[f].argmax(1)
 c=np.select([gr>=100,(gr<45)&(nphi<.13)&(rt>.3),(gr<60)&(nphi>=.18),(gr>=60)&(gr<85)&(nphi<.22)],[0,3,1,2],default=c)
 mu=S[:,:,1:3]/np.maximum(1,n[:,:,None])
 mu=np.where(n[:,:,None]>=20,mu,m[:,None,:])
 meta=array(np.c_[p[f],m[f],sd[f]])
 return dict(x=array(np.c_[x,meta]),f=f,g=g,c=c,mu=array(mu[f]))
def fold(k):
 df=pd.read_pickle('selected.pkl');train=df[df.id!=k]
 vocab={}
 for col,key in [('FORMATION','f'),('GROUP','g')]:
  vocab[key]={s:i+1 for i,s in enumerate(sorted(train[col].unique()))}
  df[key]=df[col].map(vocab[key]).fillna(0).astype(int)
 F=len(vocab['f'])+1;G=len(vocab['g'])+1
 ds=dict(list((i,h) for i,h in df.groupby('id')))
 bank={i:stats(h,F) for i,h in ds.items() if i!=k}
 assert k not in bank
 tr=[];te={}; audit={}
 for i,h in ds.items():
  donors=sorted(set(bank)-{i});assert i not in donors and k not in donors
  audit[i]=donors
  S=sum(bank[j] for j in donors)
  x=common(h);f=h.f.values;g=h.g.values;z=h.DEPTH_MD.values
  v=features(x,f,g,S)
  v.update(y=array(h[targets]),z=z,id=np.full(len(h),i))
  if i!=k:tr.append(v);continue
  te['base']=v
  for a in [-30,-10,10,30,'missing']:
   idx=np.searchsorted(z,z-a,side='right')-1 if a!='missing' else np.full(len(h),-1)
   ok=(idx>=0)&(z-(a if a!='missing' else 0)<=z[-1])
   te[str(a)]=features(x,np.where(ok,f[idx],0),np.where(ok,g[idx],0),S)
  te['wrong']=dict(v,c=(v['c']+1)%6)
  te['base']['label']=h.label.values.astype(int)
 Path('audit').mkdir(exist_ok=True)
 Path(f'audit/{k}.json').write_text(json.dumps(dict(donors=audit,vocab=vocab),indent=1))
 return {key:np.concatenate([b[key] for b in tr]) for key in tr[0]},te,F,G
def save(path,**kw):
 path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
 with path.with_suffix('.tmp').open('wb') as fp:np.savez(fp,**kw)
 path.with_suffix('.tmp').replace(path)
if __name__=='__main__':prepare()
