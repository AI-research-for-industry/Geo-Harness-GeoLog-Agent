from protocol import *
m=pd.read_csv('formal_metrics.csv');q=pd.read_csv('formal_stage1.csv')
rows=[]
for (w,method),v in q.groupby(['well','prior']):
 for seed,c in v.groupby('seed'):
  cm=c.filter(regex='^pred').to_numpy()
  counts=cm.sum(0)+cm.sum(1)
  rows.append(dict(well=w,prior=method,seed=seed,n=int(cm.sum()),accuracy=cm.trace()/cm.sum(),macroF1_six=np.mean(2*cm.diagonal()/np.maximum(1,counts))))
pd.DataFrame(rows).to_csv('formal_classification.csv',index=False)
prior=q[q.prior=='CLEAN_DEEPSEEK_6WELL_CLASS']
assert prior.groupby(['well','true']).nunique().filter(regex='^pred').eq(1).all().all()
prior[prior.seed==42].drop(columns=['seed']).to_csv('formal_deepseek_confusion.csv',index=False)
s=pd.read_csv('formal_sensitivity.csv')
for name,keys,metric in [('zone',['den_cut','ac_cut'],'zone_macro_f1'),('porosity',['matrix','fluid'],'phi_rmse_pp')]:
 a=s.groupby(['cohort','scenario','model','well']+keys)[metric].mean().groupby(['cohort','scenario','model']+keys).mean().reset_index()
 a.to_csv('formal_'+name+'.csv',index=False)
a=pd.DataFrame([dict(well=v['target_well'],requested=v['requested_model'],returned=v['http_response_envelope']['model'],timestamp=v['captured_at_utc'],temperature=v['temperature'],batch=v['batch_idx'],**v['http_response_envelope']['usage']) for f in Path('../../_outputs').glob('pre*/formal_eval*/clean*/*http*jsonl') for v in map(json.loads,f.read_text().splitlines()) if not v['is_fixture'] and v['http_status']==200])
a.groupby(['well','requested','returned','temperature']).agg(batches=('batch','size'),prompt=('prompt_tokens','sum'),completion=('completion_tokens','sum'),cached=('prompt_cache_hit_tokens','sum'),uncached=('prompt_cache_miss_tokens','sum'),first_response=('timestamp','min'),last_response=('timestamp','max')).reset_index().to_csv('formal_usage.csv',index=False)
