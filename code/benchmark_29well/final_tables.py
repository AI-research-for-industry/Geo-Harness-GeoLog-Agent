from diagnostics import *
R=Path('results')
def readtable(name):
 return pd.concat([pd.read_csv(p.parent/(name+'.csv')) for p in sorted(Path('tables').glob('*/done'))],ignore_index=True)
def write(d,name):
 d.to_csv(R/(name+'.csv'),index=False)
def s1():
 wells=pd.read_csv('selection.csv')
 d=pd.read_pickle('selected.pkl');a=pd.read_csv('api/segments.csv')
 rows=[];cms=[]
 def vote(x):return np.bincount(x.astype(int),minlength=6).argmax()
 for i,h in d.groupby('id'):
  w=wells.well[i];g=a[a.well==w]
  y=h.label.values.astype(int)
  def pool(x):return np.array([vote(x[s:e]) for s,e in zip(g.start,g.end)])
  true=pool(y)
  for name in ['logs','metadata','full','names_only','offset_only','aux_only','Domain']:
   for j in range(1 if name=='Domain' else 3):
    if name in ('logs','metadata'):
     p=np.load(f'rf/{i}_{seeds[j]}_{name}.npz')['p'];pred=pool(p);model='RF_'+name
    elif name=='Domain':
     _,te,_,_=fold(i);p=te['base']['c'];pred=pool(p);model=name
    else:
     model='DeepSeek_'+name
     base={'full':'full','names_only':'named','offset_only':'offset','aux_only':'logs'}[name]
     col=base if j==0 else ('' if base=='full' else base+'_')+'repeat'+str(j)
     pred=g[col].to_numpy();p=np.repeat(pred,(g.end-g.start).values)
    for scope,yt,yp in [('sample',y,p),('interval_majority',true,pred),('interval_label_broadcast',y,np.repeat(pred,(g.end-g.start).values))]:
     cm=confusion(yt,yp)
     info=dict(well=w,method=model,replicate=j+1,scope=scope)
     rows.append(dict(info,n=len(yt),accuracy=cm.trace()/cm.sum(),macro_f1_six=np.mean(2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1)))))
     cms.extend(cmrows(info,yt,yp))
 q=pd.DataFrame(rows)
 write(q,'stage1_by_well');write(pd.DataFrame(cms),'stage1_confusions')
 s=q.groupby(['method','scope','well'])[['accuracy','macro_f1_six']].mean().groupby(['method','scope']).mean().reset_index()
 write(s,'stage1')
def s2():
 a=readtable('metrics')
 a=a[a.variant=='base']
 stats=['r2','mae','rmse','grad_mae_per_m','hf_error']
 g=['model','scenario','target']
 b=a.groupby(g+['well'])[stats].mean().reset_index()
 table=b.groupby(g)[stats].mean().reset_index()
 sd=a.groupby(g+['seed'])[stats].mean().groupby(g).std().add_suffix('_sd_of_seed_means')
 table=table.join(sd,on=g)
 ci=pd.read_csv('summary.csv').query("variant=='base' and metric=='r2'").set_index(g)[['ci025','ci975']].add_prefix('r2_')
 table=table.join(ci,on=g)
 write(table,'main')
 p=pd.read_csv('paired.csv')
 write(p[(p['subtract']=='LLM')&(p.variant=='base')],'paired_vs_llm')
 write(p[(p['subtract']==p.model)&(p.variant!='base')],'perturbations_vs_base')
 fg=readtable('fusion')
 t=fg.groupby(['model','gate','target','well'])[stats].mean().groupby(['model','gate','target']).mean().reset_index()
 t=t.merge(table[table.scenario=='M50'][['model','target','r2','rmse','mae']],on=['model','target'],suffixes=('_full','_masked'))
 write(t,'fusion')
 x=readtable('sensitivity')
 for keys,vals,tag in [(['matrix','fluid'],['phi_rmse_pp'],'porosity'),(['den_cut','ac_cut'],['zone_macro_f1','zone_accuracy','zone1_f1'],'zones')]:
  group=['model','scenario']+keys
  z=x.groupby(group+['well'])[vals].mean()
  y=z.groupby(group).mean().join(z.groupby(group).count().add_suffix('_valid_wells')).reset_index()
  write(y,tag)
  write(y.groupby(['model','scenario'])[vals].agg(['min','max']).pipe(lambda g:g.set_axis(['_'.join(c) for c in g.columns],axis=1)).reset_index(),tag+'_range')
 blocks=readtable('blocks')
 gr=['scenario','target','L'];v=blocks.groupby(gr+['model','well']).block_mae.mean()
 out=[];boot=np.random.default_rng(24452).integers(0,29,(10000,29))
 for key,sub in v.groupby(level=gr):
  m=sub.droplevel(gr).unstack('model')
  assert m.shape==(29,16)
  for name in m.columns:
   r=(m[name]-m.LLM).values
   lo,hi=np.quantile(r[boot].mean(1),[.025,.975])
   out.append(dict(zip(gr,key),model=name,block_mae=m[name].mean(),delta_vs_LLM=r.mean(),ci025=lo,ci975=hi))
 write(pd.DataFrame(out),'blocks')
def fees():
 a=pd.read_csv('api/calls.csv');b=pd.read_csv('tops/calls.csv')
 assert set(a.model)==set(b.model)=={'deepseek-flash'}
 assert len(a)==2690 and len(b)==553 and a.ok.all() and b.ok.all()
 rows=[]
 for (run,mode),g in pd.concat([a,b]).groupby(['run','mode']):
  rows.append(dict(run=run,mode=mode,n=len(g),median_s=g.elapsed.median(),sum_request_seconds=g.elapsed.sum(),cost_cny=g.cost.sum(),input_tokens=int(g.prompt_tokens.sum()),output_tokens=int(g.completion_tokens.sum())))
 write(pd.DataFrame(rows),'api_cost')
if __name__=='__main__':s2();fees();s1()
