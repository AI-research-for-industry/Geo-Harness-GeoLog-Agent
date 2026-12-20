from pathlib import Path
import gzip,json,sqlite3,numpy as np,pandas as pd,sys,itertools,hashlib
from datetime import datetime,timezone
sys.path.insert(0,'.')
from diagnostics import cmrows,confusion,save
from run import jobs,sha,parse,price
D=Path('api')
def export():
 c=sqlite3.connect(D/'calls.sqlite');c.row_factory=sqlite3.Row
 tasks={(r,k):v for r,k,v in jobs()}
 records=[];results={};ids=set()
 with gzip.open(D/'audit.jsonl.gz','wt') as f:
  for r in c.execute("select * from calls where provider='ds' order by id"):
   x=dict(r);task=tasks[x['run'],x['key']];req=json.loads(x.pop('request_json'));resp=json.loads(x.pop('response_json') or '{}');out=json.loads(x.pop('result_json') or 'null')
   assert req['messages']==task['messages'] and sha(json.dumps(req['messages'],sort_keys=True))==x['key']
   assert req['temperature']==0 and req['thinking']=={'type':'disabled'}
   u=resp.get('usage',{})
   if x['ok']:
    assert resp['id'] not in ids and resp['model']=='deepseek-flash'
    assert price(resp['created'],u)[0]==x['cost']
    assert parse(resp['choices'][0]['message']['content'],task)==out
    ids.add(resp['id']);results[x['run'],x['key']]=out
   x.update(requested_model=req['model'],documented_version='DeepSeek-V4.1-Flash-1214',response_id=resp.get('id'),response_version=resp.get('version'),fingerprint=resp.get('system_fingerprint'),created=resp.get('created'),**{k:v for k,v in u.items() if isinstance(v,int)})
   f.write(json.dumps(dict(**x,request=req,response=resp),ensure_ascii=False)+'\n');records.append(x)
 a=pd.DataFrame(records)
 a.to_csv(D/'calls.csv',index=False)
 group=a.groupby(['mode','run']).agg(requests=('id','size'),valid=('ok','sum'),time_s=('elapsed','sum'),median_s=('elapsed','median'),p95_s=('elapsed',lambda s:s.quantile(.95)),cache_hit=('prompt_cache_hit_tokens','sum'),cache_miss=('prompt_cache_miss_tokens','sum'),output=('completion_tokens','sum'),tokens=('total_tokens','sum'),cost_cny=('cost','sum'))
 group.to_csv(D/'cost.csv')
 bill=dict(confirmed_usage_estimate_cny=a.cost.sum(),conservative_upper_cny=a.upper.fillna(a.reserve).sum(),invoice_cny=None,pricing='https://api-docs.deepseek.com/zh-cn/quick_start/pricing',peak_cny_per_million=dict(hit=.04,miss=2,output=8),offpeak_multiplier=.5,batches_expected=len(tasks),valid=len(results),unique_responses=len(ids),missing=len(set(tasks)-set(results)),wall_s=(pd.to_datetime(a.started,utc=True)+pd.to_timedelta(a.elapsed,unit='s')).max().timestamp()-pd.to_datetime(a.started,utc=True).min().timestamp())
 (D/'billing.json').write_text(json.dumps(bill,indent=2));print(bill)
 if set(tasks)!=set(results):
  print('missing',list(set(tasks)-set(results))[:3]);return
 d=pd.read_pickle('selected.pkl');wells=pd.read_csv('selection.csv')
 links=pd.read_csv(D/'links.csv.gz')
 confusion_rows=[];all_scores=[];agree=[];segments=[];direct_stats=[]
 for i,h in d.groupby('id'):
  w=wells.well[i];n=len(h);sel=links[links.id==i]
  loc=sel[(sel.variant=='full')&(sel.fold==i)].sort_values('start')
  assert loc.start.iloc[0]==0 and loc.end.iloc[-1]==n and np.array_equal(loc.end.values[:-1],loc.start.values[1:])
  idx=loc.start.values;spans=loc.end.values-idx
  def values(rows,run='main'):
   r=rows.sort_values('start')
   assert np.array_equal(r.start,idx) and np.array_equal(r.end,loc.end)
   return np.array([results[run,t.key][t.pos] for t in r.itertuples()])
  oof=np.stack([np.repeat(values(sel[(sel.variant=='full')&(sel.fold==k)]),spans) for k in range(29)])
  pred={name:values(sel[sel.variant==name]) for name in ['logs','named','offset']}
  pred.update(full=values(loc),repeat1=values(loc,'repeat1'),repeat2=values(loc,'repeat2'))
  for mode in ('logs','named','offset'):
   for run in ('repeat1','repeat2'):
    pred[mode+'_'+run]=values(sel[sel.variant==mode],run)
  assert np.array_equal(oof[i],np.repeat(pred['full'],spans))
  if (D/'tx_outputs.json').exists():
   tx=json.loads((D/'tx_outputs.json').read_text())
   pred['tencent']=np.array([tx[r.key][r.pos] for r in loc.itertuples()])
  y=h.label.values.astype(int)
  for name,v in pred.items():
   p=np.repeat(v,spans);cm=confusion(y,p)
   confusion_rows+=cmrows(dict(well=w,prior=name),y,p)
   all_scores.append(dict(well=w,prior=name,n=n,accuracy=cm.trace()/n,macro_f1_6=(2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1))).mean()))
  for l,r in [pair for prefix in ['', 'logs_', 'named_', 'offset_'] for pair in itertools.combinations([prefix[:-1] or 'full',prefix+'repeat1',prefix+'repeat2'],2)]+[('full',k) for k in ['logs','offset','named','tencent'] if k in pred]:
   u,v=pred[l],pred[r];cm=confusion(u,v)/len(u);pe=cm.sum(0)@cm.sum(1)
   agree.append(dict(well=w,left=l,right=r,segments=len(u),matched=int((u==v).sum()),agreement=(u==v).mean(),kappa=(cm.trace()-pe)/(1-pe) if pe<1 else np.nan,depth_weighted_agreement=np.average(u==v,weights=spans)))
  p=values(sel[sel.variant=='direct'])
  assert p.shape==(len(idx),2)
  for j,s in enumerate(idx):
   segments.append(dict(well=w,segment=j,start=s,end=s+spans[j],md_top=h.DEPTH_MD.iloc[s],md_base=h.DEPTH_MD.iloc[s+spans[j]-1],DEN=p[j,0],AC=p[j,1],**{k:v[j] for k,v in pred.items()}))
  sec=a[(a.ok==1)&(a.key.isin(sel[sel.variant=='direct'].key))].elapsed.sum()
  save(f'pred/{i}/0_Direct.npz',raw=np.repeat(p,spans,axis=0),train=0.,infer=sec,hardware='DeepSeek API')
  save(f'labels/{i}.npz',oof=oof,**{k:np.repeat(v,spans) for k,v in pred.items()})
 for name,rows in [('stage1',all_scores),('confusion',confusion_rows),('agreement',agree),('segments',segments)]:
  pd.DataFrame(rows).to_csv(D/(name+'.csv'),index=False)
 pd.DataFrame(all_scores).groupby('prior')[['accuracy','macro_f1_6']].mean().to_csv(D/'classification_summary.csv')
 q=pd.DataFrame(agree).groupby(['left','right']).agg(matched=('matched','sum'),segments=('segments','sum'),well_mean_agreement=('agreement','mean'),well_mean_kappa=('kappa','mean'),well_mean_depth_agreement=('depth_weighted_agreement','mean'))
 q['pooled_segment_agreement']=q.matched/q.segments
 q.to_csv(D/'agreement_summary.csv')
 Path('labels/done').write_text('deepseek-flash, nested OOF\n')
if __name__=='__main__':export()
