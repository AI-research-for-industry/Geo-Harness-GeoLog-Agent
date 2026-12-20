from prepare import *
import zipfile
a=pd.read_csv(D/'calls.csv')
assert len(a)==2690 and a.ok.all() and not a.response_id.duplicated().any()
m=pd.read_csv('summary.csv')
m=m[m.model=='Direct']
assert len(m)==20
m.to_csv(D/'direct_summary.csv',index=False)
out=json.loads((D/'checks.json').read_text())
out.update(billing=json.loads((D/'billing.json').read_text()),classification=pd.read_csv(D/'balanced.csv').to_dict('records'),direct_r2=m[m.metric=='r2'][['scenario','target','mean','ci025','ci975']].to_dict('records'),tx_status='blocked_personal_plan_only',source_data_sha256=json.loads(Path('inventory.json').read_text())['sha256'],precision='Single-model repetitions at temperature 0. Depth intervals share a partition based on formation and group. No claim of knowledge isolation or independent cross-family replication.')
(D/'results.json').write_text(json.dumps(out,indent=2))
