from prepare import *
import sqlite3
q=pd.read_csv(D/'segments.csv')
a=pd.read_csv(D/'calls.csv');b=pd.read_csv(D/'links.csv.gz')
assert len(a)==a.response_id.nunique()==2690
assert a.ok.eq(1).all() and a.status.eq(200).all()
assert len(q)==1625 and len(q.well.unique())==29
assert len(b[b.variant=='full'])==29*1625
assert a[a['mode']=='full'].groupby('key').size().eq(3).all()
assert a.fingerprint.nunique()==1
assert len(set(a.key))==len(set(b.key))
d=pd.read_pickle('selected.pkl')
w=pd.read_csv('selection.csv')
for i,h in d.groupby('id'):
 p=q[q.well==w.well[i]]
 assert p.start.iloc[0]==0 and p.end.iloc[-1]==len(h)
 labels=np.load(f'labels/{i}.npz')
 assert labels['oof'].shape==(29,len(h))
 assert np.array_equal(labels['oof'][i],np.repeat(p.full.to_numpy(),(p.end-p.start).values))
 for k in range(29):
  donors=json.loads(Path(f'audit/{k}.json').read_text())['donors'][str(i)]
  assert set(donors)==set(range(29))-{k,i}
vals=q[['full','repeat1','repeat2']]
summary=dict(valid=int(a.ok.sum()),tokens=int(a.total_tokens.sum()),input_tokens=int(a.prompt_tokens.sum()),output_tokens=int(a.completion_tokens.sum()),estimated_cost_cny=a.cost.sum(),fingerprint=a.fingerprint.iloc[0],returned_model=a.model.unique().tolist(),all_three_equal=int((vals.nunique(axis=1)==1).sum()),n_intervals=len(vals),n_wells=len(w),outer_inner_exclusions=29*29)
print(summary)
(D/'checks.json').write_text(json.dumps(summary,indent=2))
# Paired bootstrap across wells after averaging three full repeats; three runs for ablations.
sc=pd.read_csv(D/'stage1.csv');rng=np.random.default_rng(24452);ix=rng.integers(0,29,(10000,29))
rows=[]
for metric in ['accuracy','macro_f1_6']:
 v=sc.pivot(index='well',columns='prior',values=metric)
 avg=v[['full','repeat1','repeat2']].mean(axis=1)
 for ref in ['logs','named','offset']:
  refavg=v[[ref,ref+"_repeat1",ref+"_repeat2"]].mean(axis=1)
  diff=(avg-refavg).values
  low,high=np.quantile(diff[ix].mean(1),[.025,.975])
  rows.append(dict(metric=metric,full_three_run_mean=avg.mean(),subtract=ref,reference=refavg.mean(),mean_delta=diff.mean(),ci025=low,ci975=high))
pd.DataFrame(rows).to_csv(D/'metadata_contrasts.csv',index=False)
a1=[]
for mode in ['full','logs','named','offset']:
 prefix=mode+'_' if mode!='full' else ''
 cols=[mode,prefix+'repeat1',prefix+'repeat2']
 metrics=sc[sc.prior.isin(cols)].groupby('well')[['accuracy','macro_f1_6']].mean()
 equal=q[cols].nunique(axis=1).eq(1)
 a1.append(dict(variant=mode,n_all_equal=int(equal.sum()),n=len(equal),three_way_agreement=equal.mean(),**metrics.mean().to_dict()))
pd.DataFrame(a1).to_csv(D/'balanced.csv',index=False)
files=[p for p in D.iterdir() if p.suffix in {'.gz','.py','.csv','.sqlite','.json'}]
(D/'SHA256SUMS.txt').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n' for p in sorted(files)))
