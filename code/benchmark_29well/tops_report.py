from diagnostics import *
from pathlib import Path
D=Path('tops')
def check_and_export():
 assert (D/'train.exit').read_text().strip()=='0'
 df=pd.read_pickle('selected.pkl');wells=pd.read_csv('selection.csv')
 matches=[];all_rows=[];hashes={}
 cols=['r2','mae','rmse','grad_mae_per_m','hf_error']
 for i,h in df.groupby('id'):
  w=wells.well[i];y=h[targets].values;z=h.DEPTH_MD.values;n=len(y)
  for seed in seeds:
   f=Path(f'{i}/{seed}_LLM.npz')
   novel=D/'pred'/f
   hashes[str(novel)]=hashlib.sha256(novel.read_bytes()).hexdigest()
   with np.load(novel) as cur,np.load(Path('pred')/f) as original:
    for sc in ['M50','M100']:
     sl=slice(int(.30*n),int(.30*n)+n//2) if sc=='M50' else slice(None)
     for v in ['base','-10','10','-30','30','missing','previous']:
      raw=original['base_'+sc] if v=='previous' else cur[v+'_'+sc]
      assert raw.shape==y.shape and np.isfinite(raw).all()
      info=dict(well=w,seed=seed,scenario=sc,variant=v)
      all_rows.extend(score(info,z[sl],y[sl],raw[sl].astype(float)))
     diff=abs(cur['base_'+sc][sl]-original['base_'+sc][sl])
     matches.append(dict(well=w,seed=seed,scenario=sc,previous_hardware=str(original['hardware']),current_hardware=str(cur['hardware']),max_abs_den=diff[:,0].max(),max_abs_ac=diff[:,1].max()))
 assert len(hashes)==87 and len(all_rows)==2436
 rows=pd.DataFrame(all_rows);rows.to_csv(D/'metrics.csv',index=False)
 pd.DataFrame(matches).to_csv(D/'replay_audit.csv',index=False)
 b=rows.groupby(['scenario','target','variant','well'])[cols].mean().reset_index()
 boot=np.random.default_rng(24452).integers(0,29,(10000,29));summary=[]
 for (sc,t),g in b.groupby(['scenario','target']):
  ref=g[g.variant=='base'].set_index('well')[cols].sort_index()
  for v,z in g.groupby('variant'):
   cur=z.set_index('well')[cols].sort_index();assert cur.index.equals(ref.index) and len(cur)==29
   for col in cols:
    d=(cur[col]-ref[col]).values;lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
    summary.append(dict(scenario=sc,target=t,variant=v,metric=col,mean=cur[col].mean(),paired_minus_rerun=d.mean(),ci025=lo,ci975=hi))
 out=pd.DataFrame(summary)
 out.to_csv('results/llm_top_shifts.csv',index=False)
 (D/'predictions_sha.json').write_text(json.dumps(hashes,indent=2))
 print(out[out.metric=='r2'].round(5).to_string(index=False))
if __name__=='__main__':check_and_export()
