from diagnostics import *
import sys
def evaluate(name):
 d=pd.read_pickle('selected.pkl');wells=pd.read_csv('selection.csv')
 metrics=[];sens=[];block=[];cost=[];cms=[];fusion=[]
 for i,h in d.groupby('id'):
  well=wells.well[i];z=h.DEPTH_MD.values;y=h[targets].values;n=len(y)
  if name=='Domain':
   tr,te,_,_=fold(i)
   for key,b in te.items():cms.extend(cmrows(dict(well=well,variant=key),h.label.values,b['c']))
  for seed in seeds if name!='Direct' else [0]:
   path=Path(f'pred/{i}/{seed}_{name}.npz')
   if not path.exists():raise FileNotFoundError(path)
   with np.load(path) as data:
    meta=dict(well=well,model=name,seed=seed)
    cost.append(dict(meta,**{k:data[k].item() for k in ['setup','train','infer','hardware','torch_version'] if k in data}))
    for scenario in ('M50','M100'):
     mask=np.ones(n,bool)
     if scenario=='M50':
      mask[:int(.3*n)]=False;mask[int(.3*n)+n//2:]=False
     for key in data.files:
      if key!='raw' and not key.endswith('_'+scenario):continue
      variant='base' if key=='raw' else key.split('_')[0]
      info=dict(meta,scenario=scenario,variant=variant)
      p=data[key].astype(float);assert p.shape==y.shape
      metrics.extend(score(info,z[mask],y[mask],p[mask]))
      if variant!='base':continue
      if scenario=='M50':
       gate=np.where(mask[:,None],p,y)
       assert np.array_equal(p[mask],gate[mask])
       for gate_name,yp in [('on',gate),('off',p)]:
        fusion.extend(score(dict(info,gate=gate_name,scope='full_secondary'),z,y,yp))
      sens.extend(downstream(info,y[mask],p[mask]))
      for L in [10,20,50]:
       zz=z[mask];ix=((zz-zz[0])/L).astype(int)
       count=int(np.floor((zz[-1]-zz[0]+.152)/L))
       for j,target in enumerate(['DEN','AC']):
        e=(p-y)[mask,j]
        # equal weights for complete physical blocks, partial tail excluded
        mae=np.bincount(ix,weights=abs(e))[:count]/np.bincount(ix)[:count]
        block.append(dict(info,L=L,target=target,n=count,block_mae=mae.mean(),block_median_mae=np.median(mae),block_sd=mae.std(ddof=1)))
 out=Path('tables')/name;out.mkdir(exist_ok=True,parents=True)
 for key,rows in [('metrics',metrics),('sensitivity',sens),('blocks',block),('time',cost),('stage1',cms),('fusion',fusion)]:
  if rows:pd.DataFrame(rows).to_csv(out/(key+'.csv'),index=False)
 (out/'done').touch()
def aggregate():
 parts=[pd.read_csv(f.parent/'metrics.csv') for f in sorted(Path('tables').glob('*/done'))]
 if not parts:return
 a=pd.concat(parts)
 cols=['r2','rmse','mae','grad_mae_per_m','hf_error']
 b=a.groupby(['model','variant','scenario','target','well'])[cols].mean().reset_index()
 b.to_csv('well_means.csv',index=False)
 rows=[];pairs=[];rng=np.random.default_rng(24452)
 boots=rng.integers(0,29,(10000,29))
 def summary(q,meta):
  assert len(q)==29
  for col in cols:
   v=q[col].values;low,high=np.quantile(v[boots].mean(1),[.025,.975])
   yield dict(meta,metric=col,mean=v.mean(),sd_wells=v.std(ddof=1),ci025=low,ci975=high,n_wells=29)
 for (model,var,scenario,target),q in b.groupby(['model','variant','scenario','target']):
  meta=dict(model=model,variant=var,scenario=scenario,target=target)
  rows.extend(summary(q,meta))
  for ref in ['LLM','Domain','LightGBM']:
   u=b[(b.model==ref)&(b.variant=='base')&(b.scenario==scenario)&(b.target==target)]
   if u.empty or (ref==model and var=='base'):continue
   diff=q.set_index('well')[cols]-u.set_index('well')[cols]
   pairs.extend(summary(diff,dict(meta,subtract=ref)))
 pd.DataFrame(rows).to_csv('summary.csv',index=False)
 if pairs:pd.DataFrame(pairs).to_csv('paired.csv',index=False)
if __name__=='__main__':
 args=sys.argv[1:]
 if "LLM" in args:args.extend(["LLM_noFiLM","LLM_noAnchor","LLM_noRoll","LLM_noAttention"])
 for model in args:
  evaluate(model)
 aggregate()
 from consolidate import block_summary,costs,outliers
 block_summary();costs();outliers()
