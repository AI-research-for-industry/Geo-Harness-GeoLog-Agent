"""Post-hoc distribution and influence audit, no training, no fold removal in main scores."""
from protocol import *
from zipfile import ZipFile,ZIP_DEFLATED
R=Path('results/route_a')
d=pd.read_pickle('selected.pkl')
wells=pd.read_csv('selection.csv')
m=pd.read_csv(R/'well_means.csv')
scores=m[m.variant=='base']
rows=[];contrast=[];weight=[]
for i,h in d.groupby('id'):
    w=wells.well[i]
    bank=d[d.id!=i]
    for key in aux+['DEPTH_MD']:
        v=h[key];u=bank[key];a,b=u.quantile([.01,.99])
        rows.append(dict(well=w,channel=key,n=len(h),donor_min=u.min(),donor_max=u.max(),donor_mean=u.mean(),
                         donor_q01=a,donor_q99=b,test_mean=v.mean(),test_sd=v.std(),test_median=v.median(),
                         outside_donor_range=((v<u.min())|(v>u.max())).mean(),outside_donor_98=((v<a)|(v>b)).mean()))
    for sc in ('M100','M50'):
        n=len(h);sl=slice(None) if sc=='M100' else slice(int(.3*n),int(.3*n)+n//2)
        for target,col in [('DEN','RHOB'),('AC','DTC')]:
            f=scores[(scores.target==target)&(scores.scenario==sc)]
            v=f.pivot(index='well',columns='model',values='r2')
            j=0 if target=='DEN' else 1
            y=h[col].values[sl]
            for seed in seeds:
                with np.load(R/'pred'/f'{i}_{seed}.npz') as a:
                    p=a['GeoGate_base_'+sc][sl,j]
                weight.append(dict(well=w,scenario=sc,target=target,seed=seed,n=len(y),true_mean=y.mean(),true_sd=y.std(),
                                   prediction_mean=p.mean(),bias=np.mean(p-y),rmse=np.sqrt(np.mean((p-y)**2)),r2=1-np.mean((p-y)**2)/y.var()))
            for ref in ('MSATCN','GeoDirect','UNet','LightGBM','XGBoost','TCN'):
                diff=v.GeoGate-v[ref]
                contrast.append(dict(well=w,scenario=sc,target=target,reference=ref,macro_delta=diff.mean(),
                                     fold_delta=diff.loc[w],contribution_to_macro=diff.loc[w]/len(diff),
                                     jackknife_delta=diff.drop(index=w).mean()))
for name,table in [('input_shift',rows),('influence',contrast),('bias',weight)]:
    pd.DataFrame(table).to_csv(R/(name+'.csv'),index=False)
a=pd.DataFrame(weight).groupby(['well','scenario','target']).r2.mean().sort_index()
b=scores[scores.model=='GeoGate'].set_index(['well','scenario','target']).r2.sort_index()
assert np.allclose(a,b)
with ZipFile(R.parent/'route_a.zip') as z:
    files=z.read('SHA256SUMS.txt').decode().splitlines()
    for record in files:
        sha,name=record.split('  ',1)
        assert hashlib.sha256(z.read(name)).hexdigest()==sha,name
    assert len(files)+1==len(z.namelist())
    checks=dict(files=len(files),validated=True,sha256=hashlib.sha256((R.parent/'route_a.zip').read_bytes()).hexdigest(),
                audit_scope='Post-hoc diagnostic only. No well excluded from reported means. All donor distribution statistics use the 28 training wells in the corresponding fold. RMED and RDEP are log10 and SP is median centered. Jackknife diagnostic removes one well from scoring only. No refits or new training.')
    (R/'bundle_check.json').write_text(json.dumps(checks,indent=2))
print(checks)
with ZipFile(R.parent/'route_a_tables.zip','w',ZIP_DEFLATED) as z:
    for p in [*R.glob('*.json'),*R.glob('*.csv'),Path('route_diagnostics.py'),Path('route_eval.py'),Path('route_a.py')]:
        z.write(p)
    assert z.testzip() is None
