from diagnostics import *
base=next(Path('../../_outputs').glob('pre*/formal_eval*/eval_suite*'))
hashes={p:d for d,p in [line.split('  ',1) for line in (base.parent/'SHA256SUMS.txt').read_text().splitlines()]}
for p,digest in hashes.items():assert hashlib.sha256((Path('../..')/p).read_bytes()).hexdigest()==digest
ref=pd.read_csv(base/'per_seed_metrics_all.csv')
ms=[];cs=[];ds=[];dg=[]
raw=load()
for (seed,cohort,w,sc),group in ref.groupby(['Seed','Cohort','Well','Scenario']):
 if cohort=='val_select':continue
 file=base/f"seed_{seed}/predictions/preds_{sc}_{w.replace('/','_')}.csv"
 d=pd.read_csv(file)
 h=clean(raw[raw.WELL==w])
 assert np.allclose(h.DEPTH_MD,d.DEPTH_MD,atol=.001,rtol=0)
 assert np.array_equal(h.label,d.TRUE_CLASS)
 assert np.allclose(h.RHOB,d.DEN_TRUE) and np.allclose(h.DTC/.3048,d.AC_TRUE)
 info=dict(seed=seed,cohort=cohort,well=w)
 if sc=='M100':
  for prior in ['RF_CLASS','FM_BAYES_CLASS','CLEAN_DEEPSEEK_6WELL_CLASS']:
   cs+=cmrows(dict(info,prior=prior),d.TRUE_CLASS.values,d[prior].values)
 mask=d.MASK.values==1
 assert mask.sum()==(len(d)//2 if sc=='M50' else len(d))
 z=d.DEPTH_MD.values;y=d[['DEN_TRUE','AC_TRUE']].values
 for model,g in group.groupby('Model'):
  if g.Is_Oracle_Upper_Bound.any():continue
  p=d[[model+'_'+t+'_GEN_RAW' for t in ['DEN','AC']]].values
  fused=d[[model+'_'+t+'_FUSED' for t in ['DEN','AC']]].values
  assert np.allclose(p[mask],fused[mask]) and np.allclose(y[~mask],fused[~mask],atol=1e-4)
  meta=dict(info,scenario=sc,model=model)
  rows=score(meta,z[mask],y[mask],p[mask])
  for row in rows:
   val=g[g.Target==row['target']].iloc[0]
   assert val.n_eval==row['n']
   for m in ['r2','mae','rmse']:
    dg.append(abs(val[m.upper()+'_mask1']-row[m]))
  ms.extend(rows);ds.extend(downstream(meta,y[mask],p[mask]))
print(len(ms),max(dg))
assert max(dg)<.001
for name,rows in [('metrics',ms),('stage1',cs),('sensitivity',ds)]:
 pd.DataFrame(rows).to_csv('formal_'+name+'.csv',index=False)
pd.DataFrame(ms).groupby(['cohort','well','scenario','target','model'])[['r2','mae','rmse','grad_mae_per_m','hf_error']].agg(['mean','std']).to_csv('formal_by_well.csv')
Path('formal_check.json').write_text(json.dumps(dict(n_files=len(hashes),n_checks=len(dg),max_abs_delta=max(dg),training='six wells, training uses true labels; separate from R1 OOF'),indent=2))
