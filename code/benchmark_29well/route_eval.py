"""Recompute masked-only Route A scores and comparator scores from saved depth arrays."""
from diagnostics import score,downstream
from protocol import seeds,targets
from route_a import names,variants,shifts,R
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import pandas as pd
import hashlib,json,numpy as np,sys
from sklearn.metrics import r2_score,mean_absolute_error,root_mean_squared_error
controls=['UNet','TCN','LightGBM','XGBoost','LLM']
cols=['r2','rmse','mae','grad_mae_per_m','hf_error']
boots=np.random.default_rng(24452).integers(0,29,(10000,29))
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ci(v):
    a,b=np.quantile(np.asarray(v)[boots].mean(1),[.025,.975])
    return dict(mean=np.mean(v),ci025=a,ci975=b)
def calculate():
    hashes=json.loads((R/'protocol.json').read_text())['sha256']
    assert all(digest(f)==h for f,h in hashes.items())
    wells=pd.read_csv('selection.csv')
    assert wells.block.nunique()==wells.well.nunique()==29
    df=pd.read_pickle('selected.pkl')
    old=pd.concat([pd.read_csv(f'tables/{name}/metrics.csv') for name in controls])
    old=old[old.variant=='base'].set_index(['well','seed','model','scenario','target'])
    rows=[];usage=[];weights=[];diagnosis=[];physics=[];blocks=[];errors=[];artifacts={}
    for i,h in df.groupby('id'):
        well=wells.well[i]
        y=h[targets].to_numpy();n=len(y);z=h.DEPTH_MD.to_numpy()
        with np.load(f'labels/{i}.npz') as classes:
            stage1=classes['oof'][i]
        for seed in seeds:
            path=R/'pred'/f'{i}_{seed}.npz'
            artifacts[str(path)]=digest(path)
            with np.load(path) as a:
                assert a['source'].item()==hashes['route_a.py']
                usage.append(dict(well=well,seed=seed,**{j:a[j].item() for j in ('train','setup','infer','params','extra','hardware','torch_version')}))
                for sc in ('M100','M50'):
                    mask=slice(None) if sc=='M100' else slice(int(.3*n),int(.3*n)+n//2)
                    yy=y[mask];zz=z[mask]
                    def assess(name,var,raw):
                        assert raw.shape==y.shape and np.isfinite(raw).all()
                        p=raw[mask].astype(float)
                        info=dict(well=well,model=name,seed=seed,scenario=sc,variant=var)
                        scores=score(info,zz,yy,p)
                        rows.extend(scores)
                        if name in controls:
                            for row in scores:
                                ref=old.loc[(well,seed,name,sc,row['target'])]
                                errors.extend(abs(row[j]-ref[j]) for j in cols)
                        if var!='base':return
                        for j,fn in [('r2',r2_score),('mae',mean_absolute_error),('rmse',root_mean_squared_error)]:
                            errors.extend(abs(fn(yy,p,multioutput='raw_values')-[v[j] for v in scores]))
                        physics.extend(downstream(info,yy,p))
                        for L in (10,20,50):
                            ix=((zz-zz[0])/L).astype(int)
                            num=int(np.floor((zz[-1]-zz[0]+.152)/L))
                            for j,target in enumerate(('DEN','AC')):
                                e=abs(p-yy)[:,j]
                                mae=np.bincount(ix,weights=e)[:num]/np.bincount(ix)[:num]
                                blocks.append(dict(info,target=target,metres=L,n=num,mae=mae.mean()))
                    for name in controls:
                        f=Path(f'pred/{i}/{seed}_{name}.npz')
                        with np.load(f) as b:
                            assess(name,'base',b['raw' if 'raw' in b else 'base_'+sc])
                        if sc=='M100':artifacts[str(f)]=digest(f)
                    for v in variants:
                        basekey=v if v in shifts else 'base'
                        base=a[f'MSATCN_{basekey}_{sc}']
                        if v==basekey:assess('MSATCN',v,base)
                        direct=a[f'GeoDirect_{v}_{sc}'];gated=a[f'GeoGate_{v}_{sc}']
                        assess('GeoDirect',v,direct);assess('GeoGate',v,gated)
                        weight=a[f'weight_{v}_{sc}'][mask]
                        assert weight.shape==yy.shape and np.all((weight>=0)&(weight<=1))
                        for j,target in enumerate(('DEN','AC')):
                            w=weight[:,j]
                            if v in ('base','wrong'):
                                c=stage1 if v=='base' else (stage1+1)%6
                                correct=c[mask]==h.label.to_numpy()[mask]
                                for match in (True,False):
                                    subset=correct==match
                                    if not subset.any():continue
                                    err={}
                                    for method,prediction in [('base',base),('direct',direct),('gate',gated)]:
                                        err[method+'_mae']=abs(prediction[mask][subset,j]-yy[subset,j]).mean()
                                    diagnosis.append(dict(well=well,seed=seed,scenario=sc,target=target,variant=v,correct=match,
                                                          n=subset.sum(),weight=w[subset].mean(),**err))
                            weights.append(dict(well=well,seed=seed,scenario=sc,target=target,variant=v,
                                mean_gate=w.mean(),low_gate_fraction=(w<.25).mean(),direct_abs_change=abs(direct-base)[mask,j].mean(),
                                gated_abs_change=abs(gated-base)[mask,j].mean()))
        print('verified',i,flush=True)
    assert max(errors)<1.e-8
    assert len(rows)==29*3*4*(len(controls)+1+len(shifts)+2*len(variants))
    assert len(artifacts)==87*(1+len(controls))
    for key,table in [('metrics',rows),('prior_accuracy_strata',diagnosis),('usage',usage),('weights',weights),('downstream',physics),('block_metrics',blocks)]:
        pd.DataFrame(table).to_csv(R/(key+'.csv'),index=False)
    (R/'prediction_sha256.json').write_text(json.dumps(artifacts,indent=2))
    return dict(checks=len(errors),max_error=float(max(errors)),metric_rows=len(rows),artifacts=len(artifacts))
def summarize():
    raw=pd.read_csv(R/'metrics.csv')
    keys=['model','scenario','target','variant']
    b=raw.groupby(keys+['well'])[cols].mean().reset_index()
    assert len(b)*3==len(raw)
    b.to_csv(R/'well_means.csv',index=False)
    main=[];pairs=[];stab=[];robust=[]
    seedmeans=raw.groupby(keys+['seed'])[cols].mean().reset_index()
    seedmeans.to_csv(R/'seed_means.csv',index=False)
    sd=seedmeans.groupby(keys)[cols].std()
    for (sc,t),g in b.groupby(['scenario','target']):
        def values(model,v='base'):
            a=g[(g.model==model)&(g.variant==v)].set_index('well').sort_index()
            assert len(a)==a.index.nunique()==29
            return a[cols]
        for name in [*names,*controls]:
            y=values(name)
            meta=dict(scenario=sc,target=t,model=name)
            main.append(dict(meta,**y.mean().to_dict(),negative_r2_wells=int((y.r2<0).sum()),median_r2=y.r2.median(),
                             r2_seed_sd=sd.loc[(name,sc,t,'base'),'r2'],**{'r2_'+k:v for k,v in ci(y.r2).items() if k!='mean'}))
            if name not in names:continue
            for ref in [*controls,*names]:
                if name==ref:continue
                d=y-values(ref)
                for j in cols:
                    pairs.append(dict(meta,subtract=ref,metric=j,**ci(d[j]),wins=int((d[j]>0 if j=='r2' else d[j]<0).sum())))
            for v in (shifts if name=='MSATCN' else variants[1:]):
                q=values(name,v)
                for j in cols:
                    stab.append(dict(meta,variant=v,metric=j,score=q[j].mean(),**ci(q[j]-y[j])))
        for v in variants[1:]:
            gd=values('GeoGate',v)-values('GeoGate')
            dd=values('GeoDirect',v)-values('GeoDirect')
            for j in cols:
                robust.append(dict(scenario=sc,target=t,variant=v,metric=j,gate_delta=gd[j].mean(),direct_delta=dd[j].mean(),
                                   **ci(gd[j]-dd[j])))
    for key,data in [('main',main),('paired',pairs),('perturbations',stab),('interaction',robust)]:
        pd.DataFrame(data).to_csv(R/(key+'.csv'),index=False)
    strat=pd.read_csv(R/'prior_accuracy_strata.csv')
    grouped=strat.groupby(['scenario','target','variant','correct','well'])[['weight','base_mae','direct_mae','gate_mae']].mean()
    grouped.groupby(level=[0,1,2,3]).agg(['mean','count']).to_csv(R/'gate_by_correctness.csv')
    w=pd.read_csv(R/'weights.csv')
    w.groupby(['scenario','target','variant'])[['mean_gate','low_gate_fraction','direct_abs_change','gated_abs_change']].mean().to_csv(R/'gate.csv')
    block=pd.read_csv(R/'block_metrics.csv')
    block.groupby(['model','scenario','target','metres']).mae.mean().to_csv(R/'blocks.csv')
    down=pd.read_csv(R/'downstream.csv')
    for group,metric in [(['matrix','fluid'],['phi_rmse_pp']),(['den_cut','ac_cut'],['zone_macro_f1','zone_accuracy','zone1_f1'])]:
        ix=['model','scenario']+group
        u=down.groupby(ix+['well'])[metric].mean()
        u.groupby(level=ix).agg(['mean','count']).to_csv(R/(metric[0]+'.csv'))
    return main
def package():
    files=[*R.glob('*.csv'),*R.glob('*.json'),*R.glob('pred/*.npz'),*Path('.').glob('route_*.py'),*Path('.').glob('route*.sh')]
    files.extend([Path(f) for f in ('protocol.py','inventory.py','neural.py','diagnostics.py','selection.csv','manifest.json','api/donor_audit.json','results/definitions.json')])
    files.extend(Path(f'tables/{model}/metrics.csv') for model in controls)
    files.extend(Path(f) for f in ('api/links.csv.gz','api/audit.jsonl.gz','api/verify_prompts.py','selected.pkl','tops/input_checks.csv'))
    files.extend(Path('audit').glob('*.json'))
    files.extend(Path('labels').glob('*.npz'));files.extend(Path('tops').glob('*.npz'))
    files.extend([Path(f) for f in json.loads((R/'prediction_sha256.json').read_text()) if f.startswith('pred/')])
    archive=R.parent/'route_a.zip'
    with ZipFile(archive.with_suffix('.tmp'),'w',ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(set(files)):z.write(f)
        z.writestr('SHA256SUMS.txt',''.join(digest(f)+'  '+str(f)+'\n' for f in sorted(set(files))))
    with ZipFile(archive.with_suffix('.tmp')) as z:assert z.testzip() is None
    archive.with_suffix('.tmp').replace(archive)
    print(archive,digest(archive),flush=True)
if __name__=='__main__':
    assert len(json.loads((R/'isolation.json').read_text()))==29
    checks=calculate();main=summarize()
    report=dict(checks=checks,results=main,scope='Exploratory 29-block LOWO. Same inputs for comparison backbones. DeepSeek and its selected class mean are additional inputs to the two Geo readouts. Inference-only class swaps and joint top perturbations. Gate is a heuristic reliability weight. GeoDirect and GeoGate share a jointly trained correction, not independent fits. Training and inference seconds in usage are shared by all three outputs.',pairing='Mean of three scores per well, then equal well mean. Paired bootstrap resamples 29 wells 10000 times. Delta is first minus reference. Perturbation subtracts clean. Interaction is change in gated minus change in direct. No multiplicity correction. Overlapping LOWO training sets. M50 masked-only. Error metrics lower is better.',recompute='Inside runs/revision_r1 with original project config and environment, run .venv/bin/python route_eval.py. Prepare selected.pkl and original comparator tables with protocol.py and summarize.py if absent. route_check.py audits masks and gradient isolation. route_a.py GPU workers take start and stride arguments.')
    (R/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(pd.DataFrame(main).round(5).to_string(index=False),flush=True)
    package()
