from protocol import *
import itertools
def confusion(y,p):
 return np.bincount(6*y.astype(int)+p.astype(int),minlength=36).reshape(6,6)
def cmrows(info,y,p):
 return [dict(info,true=i,**{f'pred{j}':v for j,v in enumerate(row)}) for i,row in enumerate(confusion(y,p))]
def score(info,z,y,p):
 assert np.isfinite(p).all()
 e=p-y;dz=np.diff(z);ok=(dz>.149)&(dz<.155)
 de=np.diff(e,axis=0)[ok]/dz[ok,None]
 # high frequency relative amplitude error above 1/4 Nyquist, Hann windows, no gap bridging
 ix=np.arange(len(z)//128)*128
 ix=ix[np.r_[0,np.cumsum(~ok)][ix+127]==np.r_[0,np.cumsum(~ok)][ix]]
 def spectrum(a):
  v=a[ix[:,None]+np.arange(128)]
  return np.abs(np.fft.rfft((v-v.mean(1,keepdims=True))*np.hanning(128)[None,:,None],axis=1))[:,16:]
 sy=spectrum(y);sp=spectrum(p)
 spec=np.sqrt(((sy-sp)**2).sum((0,1))/(sy**2).sum((0,1)))
 return [dict(info,target=t,n=len(y),r2=1-np.mean(e[:,i]**2)/np.var(y[:,i]),mae=np.mean(abs(e[:,i])),rmse=np.sqrt(np.mean(e[:,i]**2)),grad_mae_per_m=np.mean(abs(de[:,i])),hf_error=spec[i],n_spectra=len(ix)) for i,t in enumerate(['DEN','AC'])]
def downstream(info,y,p):
 rows=[]
 for m,f in itertools.product([2.65,2.71,2.87],[.9,1.03,1.1]):
  def phi(d):return np.clip((m-d[:,0])/(m-f),.01,.45)*100
  rows.append(dict(info,matrix=m,fluid=f,phi_rmse_pp=np.mean((phi(y)-phi(p))**2)**.5))
 for den,ac in itertools.product([2.27,2.32,2.37],[350,370,390]):
  def pay(d):return (d[:,0]<den)&(d[:,1]<=ac)
  a,b=pay(y),pay(p);n=a.sum()+b.sum()
  def zones(d):
   return np.select([(d[:,1]<=275)&(d[:,0]>=2.38),pay(d),d[:,1]<=ac],[3,1,2],default=0)
  cm=confusion(zones(y),zones(p))[:4,:4]
  counts=cm.sum(0)+cm.sum(1)
  macro=(2*cm.diagonal()[counts>0]/counts[counts>0]).mean()
  rows.append(dict(info,zone_macro_f1=macro,zone_accuracy=cm.trace()/cm.sum(),n_active_classes=int((counts>0).sum()),den_cut=den,ac_cut=ac,positive=a.sum(),predicted=b.sum(),tp=(a&b).sum(),zone1_f1=2*(a&b).sum()/n if n else np.nan))
 return rows
def archive():
 root=Path('../../FAC-GAN论文-最新版/elsevier_submission/benchmark_summary')
 hashes={};metrics=[];cms=[];down=[];tokens=[];integrity=[]
 raw=load()
 for file in sorted(root.glob('preds*.csv')):
  hashes[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
  d=pd.read_csv(file);scenario=file.name.split('_')[1];w=file.stem.split('_',2)[2].replace('_','/')
  z=d.DEPTH.values;y=d[['DEN_TRUE','AC_TRUE']].values
  h=raw[raw.WELL==w].set_index('DEPTH_MD').loc[z]
  assert np.allclose(h.RHOB,y[:,0],atol=.0001) and np.allclose(h.DTC/.3048,y[:,1],atol=.001)
  assert np.array_equal(h[lith].map(codes).fillna(5),d.TRUE_CLASS)
  mask=d.MASK.values==1;assert mask.sum()==(len(d)//2 if scenario=='M50' else len(d))
  if scenario=='M100':
   for name in ['RF_CLASS','LLM_ANON_CLASS','LLM_FULL_CLASS']:
    cms+=cmrows(dict(well=w,prior=name),d.TRUE_CLASS.values,d[name].values)
  for col in d:
   if not col.endswith('_DEN'):continue
   model=col[:-4];p=d[[col,model+'_AC']].values
   info=dict(well=w,scenario=scenario,model=model)
   if scenario=='M50':
    integrity.append(dict(info,observed_max_abs=float(abs(p[~mask]-y[~mask]).max()),start=int(np.flatnonzero(mask)[0]),stop=int(np.flatnonzero(mask)[-1]+1)))
    metrics+=score(dict(info,scope='full_secondary'),z,y,p)
   metrics+=score(dict(info,scope='masked'),z[mask],y[mask],p[mask])
   down+=downstream(info,y[mask],p[mask])
 for file in Path('../../_outputs').glob('pre*/formal*/clean*/clean*raw_audit.jsonl'):
  for line in file.read_text().splitlines():
   a=json.loads(line);assert not a['is_fixture']
   tokens.append(dict(source=file.parent.name,well=a['target_well'],batch=a['batch_idx'],model=a['model_name'],**{k:v for k,v in a['usage'].items() if isinstance(v,int)}))
 for name,rows in [('metrics',metrics),('stage1',cms),('sensitivity',down),('fusion',integrity),('separate_sixwell_api_usage',tokens)]:
  pd.DataFrame(rows).to_csv('archive_audit/archive_'+name+'.csv',index=False)
 Path('archive_audit/archive_hashes.json').write_text(json.dumps(hashes,indent=2))
if __name__=='__main__':archive()
